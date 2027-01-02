'''These are the key functions for handling immersed boundary interactions.
They were formally static methods of the Swarm class.

Created: Thurs July 16 2025

Author: Christopher Strickland

Email: cstric12@utk.edu
'''

import functools
import itertools
import numpy as np
from scipy import integrate, optimize
from . import _geom


def _slide_too_deep(startpt, endpt, mesh):
    '''Explain a RecursionError raised out of the sliding routines.

    A sliding agent recurses once per mesh element it crosses, so the depth is
    set by how far the step carries it along the boundary relative to the mesh
    spacing. Exhausting the stack therefore says something specific -- the step
    is long compared to the mesh -- which a bare RecursionError raised from
    somewhere in the geometry code does not convey.
    '''

    dist = np.linalg.norm(np.asarray(endpt, dtype=float)
                          - np.asarray(startpt, dtype=float))
    mesh = np.asarray(mesh, dtype=float)
    elem = np.linalg.norm(mesh[..., 1, :] - mesh[..., 0, :], axis=-1)
    typical = float(np.median(elem)) if elem.size else float('nan')
    crossed = dist/typical if typical > 0 else float('nan')
    return RuntimeError(
        'Ran out of stack while sliding an agent along an immersed boundary. '
        'Sliding recurses once per mesh element crossed, and this step moves '
        '{:.4g} against a typical element of {:.4g} -- on the order of {:.0f} '
        'elements in one step. Reduce dt, coarsen the mesh, or raise '
        'sys.setrecursionlimit if the run genuinely needs a slide this deep. '
        'Agent moved from {} to {}.'.format(
            dist, typical, crossed, np.asarray(startpt), np.asarray(endpt)))


def _boundary_eps(*coord_arrays):
    '''Distance to perturb an agent off a boundary it has just been placed on.

    This exists only to keep floating-point round-off from leaving an agent a
    hair on the *solid* side of the boundary it just struck. It must therefore
    be large enough to dominate round-off and small enough to be physically
    negligible -- which makes it a fixed fraction of the problem's coordinate
    magnitude, not a fixed distance.

    Scaled to about 1e-7 of the largest coordinate involved. Double precision
    carries ~1e-16 relative, so this clears round-off by nine orders while
    staying far below any meaningful length.
    '''

    scale = np.max(np.abs(np.concatenate(coord_arrays, axis=None)))
    if not scale > 0:
        # Everything sits at the origin: no coordinate magnitude to scale to.
        scale = 1.0
    return 10.0**(np.ceil(np.log10(scale)) - 7)


def _element_normal(elem, toward):
    '''Unit normal of a mesh element, on the side that vector toward points to.

    elem is a 2D segment (2, 2) or a 3D triangle (3, 3). The normal n is
    perpendicular to the segment, or to the triangle's plane, with the sign
    that makes n.toward >= 0.
    '''
    if elem.shape[-1] == 2:
        d = elem[1] - elem[0]
        n = np.array([d[1], -d[0]])
    else:
        n = np.cross(elem[1] - elem[0], elem[2] - elem[1])
    n = n/np.linalg.norm(n)
    return n if np.dot(n, toward) >= 0 else -n


def _wall_directions(V, norm_u, walls):
    '''The noflux domain walls an element ends on at a 2D mesh vertex, as
    directions an agent leaving the element there could continue along.

    Each wall in walls is a tuple (dim, coord, inward): the wall is the line
    x[dim] = coord, and inward, +1 or -1, is the sign along dim of its inward
    normal. V holds one or more positions of the vertex, one per row: for a
    moving mesh, the sliders give its positions at the start and the end of
    the time interval they check. The element ends on a wall when every
    position has V[dim] == coord exactly;
    Environment._check_ibmesh_in_domain puts a vertex meant to touch a wall
    exactly on it. For each such wall the result holds t, the unit vector
    along the wall into the agent's half-plane (t.norm_u > 0, with norm_u the
    unit normal of the element pointing toward the agent), and n, the wall's
    inward unit normal. A wall with t.norm_u = 0 contains the element and is
    left out.

    Returns
    -------
    list of (t, n) pairs of length-2 ndarrays
    '''
    out = []
    for dim, coord, inward in walls:
        if np.all(np.asarray(V)[..., dim] == coord):
            t = np.zeros(2)
            t[1-dim] = 1.0 if norm_u[1-dim] >= 0 else -1.0
            if np.dot(t, norm_u) > 0:
                n = np.zeros(2)
                n[dim] = inward
                out.append((t, n))
    return out


def _side_came_from(startpt, vec, t_I, s_I, Q_tI, elem_start, elem_end):
    '''Which side of a moving 2D element an agent struck it from: +1 or -1,
    relative to the normal (Q_tI[1], -Q_tI[0]).

    The agent travels startpt + vec*t over the step, t in [0,1]. Q_tI is the
    element vector at the contact time t_I, s_I the contact's barycentric
    coordinate on it, and elem_start and elem_end the element's two vertices
    at t = 0 and t = 1.
    '''
    # Compare the agent with the same point of the element a short time before
    #   contact. The element there is interpolated across the whole step, from
    #   elem_start to elem_end, which stays accurate for any t_I. (An
    #   interpolation from t_I to 1 divides by 1 - t_I, and for a contact at
    #   the very end of the step it extrapolates back by a huge factor.)
    tm = t_I - 0.00001
    elem = elem_start*(1-tm) + elem_end*tm
    dir_vec = startpt + vec*tm - (elem[0] + s_I*(elem[1] - elem[0]))
    side = np.dot(dir_vec, np.array([Q_tI[1], -Q_tI[0]]))
    return side/abs(side)


def _joint_normal(c_u, adj_u):
    '''Unit normal of the adjacent element at a concave 2D joint, pointing
    into the wedge where the agent is, or None when the two elements are
    collinear.

    c_u is the unit vector from the joint's vertex along the current element,
    and adj_u the unit vector from the vertex along the adjacent element. The
    normal is c_u less its component along adj_u (one Gram-Schmidt step),
    normalized. It points into the wedge because c_u runs along the current
    element, the wedge's other side. Its length before normalizing is
    sin(theta), theta the angle between the elements; below 1e-9 they count as
    collinear.
    '''
    n_adj = c_u - np.dot(c_u, adj_u)*adj_u
    n_adj_len = np.linalg.norm(n_adj)
    if n_adj_len < 1e-9:
        return None
    return n_adj/n_adj_len


def _clear_of_joint(pt, n_cur, V, c_u, adj_u, EPS):
    '''Back a point on a 2D mesh element off by EPS, clear of a joint.

    pt lies on the element (or on its extension) near its vertex V. n_cur is
    the element's unit normal toward the agent, c_u the unit vector from V along
    the element, and adj_u the unit vector from V along an adjacent element.
    Returns pt + EPS*n_cur when that point is at least EPS from the adjacent
    element's line on the agent's side; otherwise the point on the joint's
    bisector that is EPS from both lines.
    '''

    # Two elements leave the vertex V: the current one along c_u and the
    #   adjacent one along adj_u. The agent is near V, on the n_cur side of the
    #   current element. theta is the angle at V between the two elements,
    #   measured through the agent's side. Every distance check below uses the
    #   same tool: if n is the unit normal of a line through V, pointing toward
    #   the agent, then n.(y - V) is the distance of a point y from that line,
    #   positive on the agent's side and negative on the solid side.

    # Start with the usual back-off, EPS straight off the current element.
    p = pt + EPS*n_cur
    # The worry is that the adjacent element comes within EPS of p. It cannot
    #   if it heads away from the agent, onto the solid side of the current
    #   element's line. The sign of adj_u.n_cur says which side it heads to.
    if np.dot(adj_u, n_cur) < 0:
        # Convex joint (theta > pi). The adjacent element lies entirely on the
        #   solid side of the current element's line. p is EPS from that line
        #   on the agent's side, so it is at least EPS from the adjacent
        #   element too.
        return p
    # Concave joint (theta <= pi). The adjacent element heads toward the
    #   agent, so the agent is in a wedge between the two elements, and p may
    #   be too close to the adjacent element. Checking that needs the adjacent
    #   element's unit normal pointing toward the agent, n_adj.
    # When the two elements are collinear (theta = pi), there is none: they
    #   lie on one line, and p is EPS from it.
    n_adj = _joint_normal(c_u, adj_u)
    if n_adj is None:
        return p
    # Now measure p's distance from the adjacent element's line. It is usually
    #   at least EPS, because pt is usually far enough from V, and then p is
    #   the answer.
    if np.dot(n_adj, p - V) >= EPS:
        return p
    # Otherwise p is within EPS of the adjacent element, or on its solid side
    #   (when pt overshot V). Use instead the point q on the bisector of the
    #   wedge that is EPS from both elements.
    # To find q: the two unit normals both point into the wedge and have the
    #   same length, so their sum d points along the bisector. A point at
    #   distance r from V along the bisector is r*sin(theta/2) from each
    #   element, so q is at r = EPS/sin(theta/2). The angle between the two
    #   normals is pi - theta, so |d| = 2*cos((pi - theta)/2) = 2*sin(theta/2).
    #   Putting these together,
    #       q = V + r*d/|d| = V + 2*EPS*d/|d|**2.
    # For a near-fold (theta near 0), r grows without bound. The floor on
    #   |d|**2 (sin(theta/2) >= 1e-3) keeps q near V. q is then still inside
    #   the wedge, but less than EPS from both elements.
    d = n_cur + n_adj
    q = V + 2*EPS*d/max(np.dot(d, d), 4e-6)
    # Return whichever of q and p is farther from the nearer of the two lines.
    #   That is q, except under the floor, where p can be farther.
    clearance = lambda y: min(np.dot(n_cur, y - V), np.dot(n_adj, y - V))
    return q if clearance(q) > clearance(p) else p


def _clear_of_mesh(pt, n_cur, mesh, idx, EPS, walls=()):
    '''Back a point on 2D mesh element idx off by EPS, clear of the joint at
    its nearer vertex, and name the elements the result rests against.

    pt lies on mesh[idx], and n_cur is the element's unit normal toward the
    agent. walls holds the domain's noflux walls as (dim, coord, inward)
    tuples: each is the line x[dim] = coord, and inward, +1 or -1, is the sign
    along dim of its inward normal. Finds the adjacent element, or wall in
    walls, at pt's nearer vertex that closes off the agent's side of the
    joint, and returns _clear_of_joint's point for that joint. When none
    there heads toward the agent, returns pt + EPS*n_cur.

    Returns
    -------
    point : length-2 ndarray
    contacts : list of (int or None, length-2 ndarray)
        (index into mesh, unit normal toward the agent) for mesh[idx], and for
        the closing adjacent element, index None for a wall, when the point is
        within 2*EPS of its line
    '''

    # _clear_of_joint needs to know which joint the agent is near: its vertex
    #   V, the direction c_u of this element away from V, and the direction
    #   adj_u of the adjacent element that closes off the agent's side at V.
    #   This function finds those three things.

    # The joint is at whichever vertex pt is nearer. s is pt's fractional
    #   position along the element, 0 at Q0 and 1 at Q1.
    Q0, Q1 = mesh[idx]
    Qvec = Q1 - Q0
    s = np.dot(pt - Q0, Qvec)/np.dot(Qvec, Qvec)
    V, c_u = (Q0, Qvec) if s < 0.5 else (Q1, -Qvec)
    c_u = c_u/np.linalg.norm(c_u)
    # Find the other elements joined to this one at V. pt_bool[i, j] is True
    #   when vertex j of element i is at V. This element is excluded.
    pt_bool = np.isclose(np.linalg.norm(mesh - V, axis=-1), 0)
    pt_bool[idx] = False
    has_V = np.any(pt_bool, axis=1)
    # For each joined element, get the vector along it pointing away from V.
    #   That is its second vertex minus its first when the first is at V, and
    #   the reverse otherwise. (The :1 slice keeps that choice as a column, so
    #   np.where applies it to both coordinates of each row.)
    adj = mesh[has_V]
    adj_vec = np.where(pt_bool[has_V, :1], adj[:, 1] - adj[:, 0],
                       adj[:, 0] - adj[:, 1])
    adj_len = np.linalg.norm(adj_vec, axis=-1)
    # Only an element heading toward the agent (adj_vec.n_cur >= 0) can come
    #   within EPS of pt + EPS*n_cur, as the convex case in _clear_of_joint
    #   explains, so keep only those. Also drop any shorter than EPS, which
    #   have no usable direction.
    keep = np.logical_and(adj_len > EPS, adj_vec @ n_cur >= 0)
    contacts = [(idx, n_cur)]
    adj_u = adj_vec[keep]/adj_len[keep, None]
    adj_idx = [int(i) for i in np.nonzero(has_V)[0][keep]]
    # A noflux wall the element ends on at V closes off the agent's side as
    #   an adjacent element does. adj_normal holds each wall's inward normal,
    #   and None for an element, whose normal _joint_normal gives below.
    adj_normal = [None]*len(adj_idx)
    for t, n in (_wall_directions(V, n_cur, walls) if walls else []):
        adj_u = np.vstack((adj_u, t))
        adj_idx.append(None)
        adj_normal.append(n)
    if len(adj_idx) == 0:
        return pt + EPS*n_cur, contacts
    # If more than one remains, the one that closes off the agent's side is
    #   the one at the smallest angle to this element. Turning from c_u toward
    #   the agent, it is the first one met, and the others lie behind it, in
    #   the solid. All the kept elements head into the agent's half-plane,
    #   where the angle from c_u runs from 0 to pi, so the smallest angle is
    #   the largest cosine, adj_u.c_u.
    closing = np.argmax(adj_u @ c_u)
    point = _clear_of_joint(pt, n_cur, V, c_u, adj_u[closing], EPS)
    # The agent rests against the closing element too when the point lies
    #   within 2*EPS of that element's line, as it does after being backed
    #   off it.
    n_adj = adj_normal[closing]
    if n_adj is None:
        n_adj = _joint_normal(c_u, adj_u[closing])
    if n_adj is not None and np.dot(n_adj, point - V) <= 2*EPS:
        contacts.append((adj_idx[closing], n_adj))
    return point, contacts


def _clear_of_mesh_3D(pt, n_cur, mesh, idx, EPS):
    '''Back a point on 3D mesh triangle idx off by EPS, clear of the faces
    that meet it at its nearest vertex or edge.

    pt lies on mesh[idx], and n_cur is the triangle's unit normal toward the
    agent. Returns the point nearest pt + EPS*n_cur that is at least EPS from
    the plane of mesh[idx] and from the plane of every triangle that closes off
    the agent's side at that vertex or edge. Where the joint is so sharp that
    this point is more than 1000*EPS from it, returns the point 1000*EPS from
    the joint in the same direction, which is on the agent's side of every one
    of those planes but nearer than EPS to them.

    Returns
    -------
    point : length-3 ndarray
    contacts : list of (int, length-3 ndarray)
        (index into mesh, unit normal toward the agent) for mesh[idx], and for
        each closing triangle whose plane the point is within 2*EPS of
    '''

    # Every distance below is measured from a plane through one common point V
    #   on the joint, as n.(y - V) with n the plane's unit normal pointing
    #   toward the agent. A common V is what lets the sharp-joint cap scale the
    #   answer toward V without carrying it across any of the planes.
    reach = 1000*EPS
    Q = mesh[idx]

    # The joint is a vertex of this triangle when pt is within reach of one.
    #   Every triangle meeting there can then come within EPS of the agent,
    #   including those that share only the vertex with this one.
    vdist = np.linalg.norm(Q - pt, axis=1)
    j = np.argmin(vdist)
    if vdist[j] <= reach:
        V = Q[j]
        at_V = np.isclose(np.linalg.norm(mesh - V, axis=-1), 0)
        joined = np.any(at_V, axis=1)
    # Otherwise it is the nearest edge, and V is the point of the edge nearest
    #   pt. Only the triangles across that edge are candidates.
    else:
        A, AB = Q, Q[[1, 2, 0]] - Q
        s = np.clip(np.einsum('ij,ij->i', pt - A, AB)
                    /np.einsum('ij,ij->i', AB, AB), 0, 1)
        near = A + s[:, None]*AB
        k = np.argmin(np.linalg.norm(near - pt, axis=1))
        V = near[k]
        on_A = np.isclose(np.linalg.norm(mesh - A[k], axis=-1), 0)
        on_B = np.isclose(np.linalg.norm(mesh - (A[k] + AB[k]), axis=-1), 0)
        joined = np.any(on_A, axis=1) & np.any(on_B, axis=1)
    joined[idx] = False

    # Unit directions from V to a triangle's vertices, leaving out a vertex at
    #   V itself, which has no direction.
    def directions(tri):
        d = tri - V
        d_len = np.linalg.norm(d, axis=1)
        return d[d_len > EPS]/d_len[d_len > EPS, None]

    # Keep each candidate that closes off the agent's side, with its normal
    #   pointing toward the agent. Two tests decide it, both with a tolerance
    #   on unit vectors, so that a triangle meeting this one at a vanishing
    #   angle counts as coplanar.
    tol = 1e-9
    d_cur = directions(Q)
    normals = [n_cur]
    # The mesh index of the triangle each normal belongs to
    owners = [idx]
    for tri_idx in np.nonzero(joined)[0]:
        tri = mesh[tri_idx]
        n = np.cross(tri[1] - tri[0], tri[2] - tri[1])
        n_len = np.linalg.norm(n)
        if not n_len > 0:
            continue
        n /= n_len
        # 1. This triangle must lie on one side of the candidate's plane, and
        #   that side is the agent's. A candidate whose plane cuts through this
        #   triangle has no single side facing the agent. A coplanar one adds
        #   nothing to this triangle's own plane.
        side = d_cur @ n
        if np.all(np.abs(side) <= tol) or (side.max() > tol
                                           and side.min() < -tol):
            continue
        if side[np.argmax(np.abs(side))] < 0:
            n = -n
        # 2. The candidate must rise onto the agent's side of this triangle's
        #   plane. One lying wholly behind it is a convex joint: it falls away
        #   from the agent, which pt + EPS*n_cur already clears by EPS. In 2D
        #   this is the test adj_u.n_cur >= 0 in _clear_of_mesh.
        if not np.max(directions(tri) @ n_cur) > tol:
            continue
        normals.append(n)
        owners.append(int(tri_idx))

    point = _nearest_clear_point(pt + EPS*n_cur, V, np.array(normals), EPS,
                                 reach)
    # The agent rests against each closing triangle the point was backed off,
    #   which leaves it EPS from that triangle's plane.
    contacts = [(idx, n_cur)]
    for owner, n in zip(owners[1:], normals[1:]):
        if np.dot(n, point - V) <= 2*EPS:
            contacts.append((owner, n))
    return point, contacts


def _nearest_clear_point(p, V, normals, EPS, reach):
    '''The point nearest p that is at least EPS from each plane through V, on
    the side its unit normal (a row of normals) points to.

    Where that point is farther from V than both reach and p are, it is moved
    toward V along the line through V, to the larger of those two distances.
    When no point is EPS from all of the planes, returns p.
    '''

    gap = EPS - normals @ (p - V)
    if np.all(gap <= 0):
        return p
    # The nearest point lies on some of the planes offset by EPS and beyond the
    #   rest. In 3D at most three planes fix it, so project p onto every set of
    #   up to three offset planes and keep the nearest projection that clears
    #   all of them. There are only as many planes as triangles meeting at the
    #   joint, so the sets are few.
    best, best_dist = None, np.inf
    for size in range(1, min(3, len(normals)) + 1):
        for S in itertools.combinations(range(len(normals)), size):
            N = normals[list(S)]
            G = N @ N.T
            # Planes too near parallel to meet at a well-defined point.
            if np.linalg.det(G) < 1e-12:
                continue
            y = p + N.T @ np.linalg.solve(G, gap[list(S)])
            dist = np.linalg.norm(y - p)
            if dist < best_dist and np.all(normals @ (y - V)
                                           >= EPS*(1 - 1e-9)):
                best, best_dist = y, dist
    if best is None:
        return p
    # For a nearly folded joint the point runs far out along it, as EPS over
    #   the sine of half the fold angle. Every plane passes through V, so
    #   scaling toward V keeps it on the agent's side of each. The limit is
    #   never below p's own distance from V, so a point already that far out
    #   is not pulled back toward the joint.
    r = np.linalg.norm(best - V)
    r_max = max(reach, np.linalg.norm(p - V))
    if r > r_max:
        best = V + (best - V)*r_max/r
    return best


def _admissible_velocity(v, normals, velocities):
    '''The admissible velocity nearest v, for an agent in contact with k
    boundaries.

    Contact c has unit normal n_c, pointing from the boundary toward the
    agent, and boundary velocity u_c at the contact point. A velocity x is
    admissible when (x - u_c).n_c >= 0 for every c, so that no contact is
    penetrated. Returns the admissible x nearest v: the projection of v onto
    that convex set, which keeps v's tangential part and removes the part
    pressing into a boundary. With one contact it is
    v - min(0, (v - u).n)*n. At a 2D corner of two static boundaries it is 0
    when -v lies between n_1 and n_2, so that v presses into the corner.

    Admissibility is judged to a tolerance of 1e-9 times the largest speed
    involved. When no velocity is admissible, as when two boundaries close on
    the agent from opposite sides faster than it can pass between them, the
    result is the velocity, among those the method below considers, whose
    smallest (x - u_c).n_c is largest.

    Parameters
    ----------
    v : length-D array
        the velocity to project
    normals : (k, D) array
        unit normals n_c
    velocities : (k, D) array
        boundary velocities u_c

    Returns
    -------
    length-D ndarray
    '''

    # The projection x satisfies (x - u_c).n_c = 0 for its active contacts
    #   and is the point of that affine set nearest v. At most D of the active
    #   normals are linearly independent (D the dimension), and they fix the
    #   same set, so x is among the candidates: for each subset S of at most D
    #   contacts (S empty gives v), the point nearest v with
    #   (x - u_c).n_c = 0 for c in S. The result is the nearest admissible
    #   candidate.
    v = np.asarray(v, dtype=float)
    N = np.atleast_2d(np.asarray(normals, dtype=float))
    U = np.atleast_2d(np.asarray(velocities, dtype=float))
    k, D = N.shape
    if k == 1:
        return v - min(0.0, np.dot(v - U[0], N[0]))*N[0]
    # (x - u_c).n_c >= 0 is N x >= b, with b_c = u_c.n_c
    b = np.einsum('ij,ij->i', U, N)
    tol = 1e-9*max(np.abs(v).max(), np.abs(U).max(), np.finfo(float).tiny)

    best, best_dist = None, np.inf
    least_bad, least_bad_slack = v, -np.inf
    for size in range(min(k, D) + 1):
        for S in itertools.combinations(range(k), size):
            S = list(S)
            if S:
                # x = v - N_S^T lam, the nearest point to v with N_S x = b_S.
                #   lstsq gives the minimum-norm lam when N_S's rows are
                #   dependent; a subset whose equalities contradict each other
                #   (parallel normals, different boundary speeds) has no such
                #   point and is skipped.
                NS = N[S]
                if size == D and np.linalg.matrix_rank(NS) == D:
                    # D independent normals fix x alone; solving for it
                    #   directly gives exactly 0 at a corner of static
                    #   boundaries.
                    x = np.linalg.solve(NS, b[S])
                else:
                    lam = np.linalg.lstsq(NS @ NS.T, NS @ v - b[S],
                                          rcond=None)[0]
                    x = v - NS.T @ lam
                if np.abs(NS @ x - b[S]).max() > tol:
                    continue
            else:
                x = v
            slack = (N @ x - b).min()
            if slack >= -tol:
                dist = np.linalg.norm(x - v)
                if dist < best_dist:
                    best, best_dist = x, dist
            elif slack > least_bad_slack:
                least_bad, least_bad_slack = x, slack
    return best if best is not None else least_bad


def apply_internal_static_BC(startpt, endpt, mesh, max_meshpt_dist,
                             ib_collisions='sliding', walls=()):
    '''Apply internal boundaries to a trajectory starting and ending at
    startpt and endpt, returning a new endpt (or the original one) as
    appropriate.

    Parameters
    ----------
    startpt : length 2 or 3 array
        start location for agent trajectory
    endpt : length 2 or 3 array
        end location for agent trajectory
    mesh : Nx2x2 or Nx3x3 array 
        eligible mesh elements to check for intersection
    max_meshpt_dist : float
        max distance between two points on a mesh element
        (used to determine how far away from startpt to search for
        mesh elements)
    ib_collisions : {'sliding' (default), 'sticky'}
        Type of interaction with immersed boundaries. In sliding
        collisions, conduct recursive vector projection until the length of
        the original vector is exhausted. In sticky collisions, return the
        point of intersection backed off a small distance EPS along the path,
        toward startpt.
    walls : tuple of (dim, coord, inward) tuples, optional
        the domain's noflux walls: each is the plane x[dim] = coord, and
        inward, +1 or -1, is the sign along dim of its inward normal. In 2D, a
        slide reaching an element's end that lies on one treats the wall as an
        element joined to it there.

    Returns
    -------
    newendpt : length 2 or 3 array
        new end location for agent trajectory
    contact : tuple (contacts, stuck), or None
        None if there was no IB collision. Otherwise contacts lists the mesh
        elements the agent rests against at newendpt, as (index into mesh,
        unit normal pointing toward the agent) pairs, with index None for a
        noflux wall, empty when the agent left the boundary; stuck is True
        for a sticky collision, where contacts is the one element struck.
    idx : int or None
        index into mesh that yielded the first intersection. If no IB
        collision, None.

    Acknowledgements
    ---------------
    Appreciation goes to Anne Ho, for pointing out that the centroid of an
    equalateral triangle is further away from any of its vertices than I had 
    originally assumed it was.
    '''

    if len(startpt) == 2:
        DIM = 2
    else:
        DIM = 3

    # We only want to check mesh elements that could feasibly intersect 
    #   the line segment startpt endpt. Mesh elements are identified by 
    #   their vertices; the question is: how far away from the line segment 
    #   do we need to look for mesh vertices? Part of the answer to this 
    #   question depends on how big mesh elements can be, since the longer 
    #   they are, the further away their vertices could be.

    # In barycentric coordinates, the centoid is always (1/3,1/3,1/3), and
    #   the entries of the coordinates must add to 1. This suggests that the
    #   furthest away you can be from every vertex simultaneously is 2/3 
    #   down the medians (an increase in one barycentric coordinate results 
    #   in a decrease in the others). Since the median length is bounded 
    #   above by the length of the longest side of the triangle, circles 
    #   centered at each vertex that are 2/3 times the length of the longest 
    #   triangle side should be sufficient to cover any triangle.
    # More precisely: equalateral triangles are probably the worst case. If 
    #   so, all medians have length l*sqrt(3/4), where l is the length of a 
    #   side of the triangle. This implies circles of radius l*sqrt(3/4)*2/3
    #   are a strict lower bound on covering any circle.

    # The result of this argument, from the worst-case scenario equalateral 
    #   triangle in our collection, forms the radius we need to search from 
    #   the line segment of travel in order to find vertices of mesh elements
    #   that we potentially intersected.
    search_rad = max_meshpt_dist*2/3

    # Find all mesh elements that have vertex points within search_rad of 
    #   the trajectory segment.
    close_mesh, mesh_idx = _get_eligible_static_mesh_elements(startpt, endpt, mesh, 
                                                              search_rad)

    # Get intersections
    if DIM == 2:
        intersection = _geom.seg_intersect_2D(startpt, endpt,
            close_mesh[:,0,:], close_mesh[:,1,:])
    else:
        intersection = _geom.seg_intersect_3D_triangles(startpt, endpt,
            close_mesh[:,0,:], close_mesh[:,1,:], close_mesh[:,2,:])

    # Return endpt we already have if None.
    if intersection is None:
        return endpt, None, None
    else:
        idx = intersection[-1]
    
    # If we do have an intersection:
    if ib_collisions == 'sliding':
        # Get eligible mesh elements for full range of projective travel

        # Get elements out of close_mesh into list for concatenation
        elems = [elem for elem in close_mesh]
        # Get new elements
        search_rad = np.linalg.norm(endpt-intersection[0])/2 + max_meshpt_dist
        # pull all mesh elements with either vertex within a radius of
        #   search_rad of the halfway point between intersection and endpt
        midpt = intersection[0] + (endpt-intersection[0])/2
        close_bool = np.linalg.norm(mesh-midpt, axis=2).min(axis=1)<search_rad
        # take only the elements that are not already in close_mesh and add
        #   them to close_mesh, keeping their indices into mesh
        new_idx = [i for i in np.nonzero(close_bool)[0]
                   if not np.any((mesh[i] == close_mesh).all(axis=(1,2)))]
        new_elems = [mesh[i] for i in new_idx]
        # concatenate. THIS MAINTAINS IDX FROM INTERSECTION OBJECT.
        close_mesh = np.stack(elems+new_elems)
        # close_idx[i] is the index into mesh of close_mesh[i]
        close_idx = np.concatenate((mesh_idx, np.array(new_idx, dtype=int)))

        # Project remaining piece of vector onto mesh and repeat processes
        #   as necessary until we have a final result.
        try:
            new_pos, contacts = _project_and_slide_static(
                startpt, endpt, intersection, close_mesh, max_meshpt_dist,
                walls=walls)
        except RecursionError as err:
            raise _slide_too_deep(startpt, endpt, close_mesh) from err
        contacts = [(None if i is None else int(close_idx[i]), n)
                    for i, n in contacts]
        return new_pos, (contacts, False), mesh_idx[idx]

    elif ib_collisions == 'sticky':
        # Return the point of intersection

        # small number to perturb off of the actual boundary in order to avoid
        #   roundoff errors that would allow penetration
        # base its magnitude off of the given coordinate points
        EPS = _boundary_eps(startpt, endpt, close_mesh)

        back_vec = (startpt-endpt)/np.linalg.norm(endpt-startpt)
        # The agent struck the element moving along endpt - startpt, so it came
        #   from the side that back_vec points to.
        n = _element_normal(close_mesh[idx], back_vec)
        return (intersection[0] + back_vec*EPS,
                ([(int(mesh_idx[idx]), n)], True), mesh_idx[idx])


def _get_eligible_static_mesh_elements(startpt, endpt, mesh, search_rad):
    '''
    From a list of mesh elements (mesh), find all elements that have vertex 
    points within search_rad of the trajectory segment startpt,endpt.

    Return both the eligible mesh elements and a list of their indices.
    '''
    
    pt_bool = _geom.closest_dist_btwn_line_and_pts(startpt, endpt, 
        mesh.reshape((mesh.shape[0]*mesh.shape[1],mesh.shape[2])))<=search_rad
    pt_bool = pt_bool.reshape((mesh.shape[0],mesh.shape[1]))
    mesh_bool = np.any(pt_bool,axis=1)
    return mesh[mesh_bool], mesh_bool.nonzero()[0]
    

def apply_internal_moving_BC(startpt, endpt, start_mesh, end_mesh, 
                             max_meshpt_dist, max_mov, 
                             ib_collisions='sliding', walls=()):
    '''Apply internal boundaries to a trajectory starting and ending at
    startpt and endpt, returning a new endpt (or the original one) as
    appropriate.

    Parameters
    ----------
    startpt : length 2 or 3 array
        start location for agent trajectory
    endpt : length 2 or 3 array
        end location for agent trajectory
    start_mesh : Nx2x2 or Nx3x3 array
        starting position for the mesh
    end_mesh : Nx2x2 or Nx3x3 array
        ending position for the mesh
    max_meshpt_dist : float
        maximum distance between two mesh vertices at either time
    max_mov : float
        maximum distance any mesh vertex moved
    ib_collisions : {'sliding' (default), 'sticky'}
        Type of interaction with immersed boundaries. In sliding
        collisions, conduct recursive vector projection until the length of
        the original vector is exhausted. In sticky collisions, return where
        the material point of the element struck is in end_mesh, backed off a
        small distance EPS on the side the agent came from, and also clear of
        an adjacent element or noflux wall closing that side of the joint at
        the nearer vertex.
    walls : tuple of (dim, coord, inward) tuples, optional
        the domain's noflux walls: each is the plane x[dim] = coord, and
        inward, +1 or -1, is the sign along dim of its inward normal. A slide
        reaching an element's end that lies on one treats the wall as an
        element joined to it there.

    Returns
    -------
    newendpt : length 2 or 3 array
        new end location for agent trajectory
    contact : tuple (contacts, stuck), or None
        None if there was no IB collision. Otherwise contacts lists the mesh
        elements the agent rests against at newendpt, as (index into the
        meshes, unit normal of the element in end_mesh pointing toward the
        agent) pairs, with index None for a noflux wall, empty when the agent
        left the boundary; stuck is True for a sticky collision, where
        contacts is the one element struck.
    idx : int or None
        index into mesh that yielded the first intersection. If no IB
        collision, None.
    '''

    if len(startpt) == 2:
        DIM = 2
    else:
        DIM = 3

    # See static case for derivation of the 2/3 argument
    search_rad = max_meshpt_dist*2/3

    close_mesh_start, close_mesh_end, mesh_idx = \
        _get_eligible_moving_mesh_elements(startpt, endpt, start_mesh, 
                                                    end_mesh, max_mov, search_rad)
    
    # Get intersections
    if DIM == 2:
        # find intersections between line segment of motion and 
        #   quadrilateral in 3D (t,x,y) space
        intersection = _geom.seg_intersect_2D_multilinear_poly(startpt, endpt,
                            close_mesh_start[:,0,:], close_mesh_start[:,1,:],
                            close_mesh_end[:,0,:], close_mesh_end[:,1,:])
    else:
        # find intersections between line segment of motion and 
        #   hyper-quadrilateral (hyper-plane) in 4D (t,x,y,z) space
        raise NotImplementedError("3D moving meshes not currently supported.")
    

    # Return endpt we already have if None.
    if intersection is None:
        return endpt, None, None
    else:
        idx = intersection[-1]
    
    # If we have an intersection with this agent, apply boundary condition
    if ib_collisions == 'sticky':
        # Return the point of intersection

        # small number to perturb off of the actual boundary in order to avoid
        #   roundoff errors that would allow boundary penetration
        # base its magnitude off of the given coordinate points
        EPS = _boundary_eps(startpt, endpt, close_mesh_start, close_mesh_end)

        if DIM == 2:
            x = intersection[0]    # (x,y) coordinates of intersection
            t_I = intersection[1]
            Q0 = intersection[2]   # edge of mesh element at time of intersection
            Q1 = intersection[3]   # edge of mesh element at time of intersection

            # Vector for agent travel
            vec = endpt - startpt

            # Get the relative position of intersection within the mesh element:
            #   the signed projection of x-Q0 onto the element, defined for any
            #   nonzero element whatever its orientation.
            dQ = Q1 - Q0
            s_I = np.dot(x-Q0, dQ)/np.dot(dQ, dQ)
            # idx is always a real index here. _geom reports a None index only
            #   for the single-element form of its input, where the element
            #   arrives as bare 1D arrays and there is nothing to index; the
            #   arrays assembled above are (N,2) whatever N is, including 1.
            dt_elem = close_mesh_end[idx]
            # Translate to final position of mesh element in this time step
            new_pos = dt_elem[0,:]*(1-s_I)+ dt_elem[1,:]*s_I
            
            # Perturb a small bit off of the boundary, on the side of the
            #   element the agent came from.
            side_signum = _side_came_from(startpt, vec, t_I, s_I, dQ,
                                          close_mesh_start[idx], dt_elem)

            # Now, perturb perpendicular from the end position of the element
            perp_vec = np.array([dt_elem[1,1]-dt_elem[0,1],dt_elem[0,0]-dt_elem[1,0]])
            perp_vec *= side_signum/np.linalg.norm(perp_vec)
            point, _ = _clear_of_mesh(new_pos, perp_vec, close_mesh_end, idx, EPS,
                                      walls)
            return (point, ([(int(mesh_idx[idx]), perp_vec)], True),
                    mesh_idx[idx])
        else:
            raise NotImplementedError("3D moving meshes not currently supported.")
    else:
        # Get eligible mesh elements for full range of projective travel
        #   This is going to be really coarse.

        # Get elements out of close_mesh into list for concatenation
        elems_start = [elem for elem in close_mesh_start]
        elems_end = [elem for elem in close_mesh_end]
        # Get new elements
        search_rad = np.linalg.norm(endpt-intersection[0])/2 + max_meshpt_dist + max_mov
        # pull all mesh elements with either vertex within a radius of
        #   search_rad of the halfway point between intersection and endpt
        midpt = intersection[0] + (endpt-intersection[0])/2
        # base selection off of end_mesh positions
        mesh_bool = np.linalg.norm(end_mesh-midpt, axis=2).min(axis=1)<search_rad
        # take only the elements that are not already in close_mesh and add
        #   them to close_mesh, keeping their indices into the meshes. An
        #   element is new when it is new at the start of the step, so the
        #   start and end lists stay aligned.
        new_idx = [i for i in np.nonzero(mesh_bool)[0]
                   if not np.any((start_mesh[i] == close_mesh_start).all(axis=(1,2)))]
        new_elems_start = [start_mesh[i] for i in new_idx]
        new_elems_end = [end_mesh[i] for i in new_idx]
        # concatenate. THIS MAINTAINS IDX FROM INTERSECTION OBJECT.
        close_mesh_start = np.stack(elems_start+new_elems_start)
        close_mesh_end = np.stack(elems_end+new_elems_end)
        # close_idx[i] is the index into the meshes of close_mesh_start[i]
        close_idx = np.concatenate((mesh_idx, np.array(new_idx, dtype=int)))

        if DIM == 2:
            # Project remaining piece of vector onto mesh and repeat processes
            #   as necessary until we have a final result.
            try:
                new_pos, contacts = _project_and_slide_moving(
                    startpt, endpt, intersection, close_mesh_start,
                    close_mesh_end, max_meshpt_dist, max_mov, walls=walls)
            except RecursionError as err:
                raise _slide_too_deep(startpt, endpt, close_mesh_start) from err
            contacts = [(None if i is None else int(close_idx[i]), n)
                        for i, n in contacts]
            return new_pos, (contacts, False), mesh_idx[idx]

        else:
            raise NotImplementedError("3D moving meshes not currently supported.")


def _get_eligible_moving_mesh_elements(startpt, endpt, start_mesh, end_mesh,
                                       max_mov, search_rad):
    '''
    From starting and ending points for the mesh, find all elements that 
    have vertex points which passed within search_rad of the trajectory 
    segment startpt,endpt. Return a tuple of the start and end eligible meshes.

    Return both the eligible mesh elements and a list of their indices.
    '''

    #Unfortunately, finding the closest distance between two lines is likely 
    #   slower than just finding the distance between a line and a point as 
    #   in the static case. Instead, do a coarse rule-out and then refine 
    #   with closest distance between two lines.

    # 1/2 a distance between two points is the furthest away you can be and 
    #   still intersect the line segment between them
    outer_rad = search_rad + 0.5*np.linalg.norm(endpt-startpt) + 0.5*max_mov
    start_mesh_r = start_mesh.reshape((start_mesh.shape[0]*start_mesh.shape[1],
                                        start_mesh.shape[2]))
    end_mesh_r = end_mesh.reshape((end_mesh.shape[0]*end_mesh.shape[1],
                                    end_mesh.shape[2]))
    dist_array = np.empty((4, start_mesh_r.shape[0]))
    dist_array[0,:] = np.linalg.norm(startpt - start_mesh_r, axis=1) < outer_rad
    dist_array[1,:] = np.linalg.norm(startpt - end_mesh_r, axis=1) < outer_rad
    dist_array[2,:] = np.linalg.norm(endpt - start_mesh_r, axis=1) < outer_rad
    dist_array[3,:] = np.linalg.norm(endpt - end_mesh_r, axis=1) < outer_rad
    outer_bool = np.any(dist_array, axis=0)

    # anything within the outer radius gets a better check
    dist_list = _geom.closest_dist_btwn_two_lines(startpt, endpt,
        start_mesh_r[outer_bool,:], end_mesh_r[outer_bool,:])
    inner_bool = dist_list < search_rad

    # refine outer_bool with inner_bool
    outer_bool[outer_bool] = inner_bool

    pt_bool = outer_bool.reshape((start_mesh.shape[0], start_mesh.shape[1]))
    mesh_bool = np.any(pt_bool,axis=1)
    return (start_mesh[mesh_bool], end_mesh[mesh_bool], mesh_bool.nonzero()[0])


def _point_in_triangle(P, Q0, Q1, Q2, tol=1e-9):
    '''Whether point P (assumed coplanar with the triangle) lies inside triangle
    Q0,Q1,Q2, using normalized barycentric coordinates. A point on an edge counts
    as inside (within tol). Returns False for a degenerate (zero-area) triangle.'''
    n = np.cross(Q1 - Q0, Q2 - Q0)
    nn = np.dot(n, n)
    if nn == 0:
        return False
    a = np.dot(np.cross(Q1 - P, Q2 - P), n) / nn
    b = np.dot(np.cross(Q2 - P, Q0 - P), n) / nn
    c = np.dot(np.cross(Q0 - P, Q1 - P), n) / nn
    return a >= -tol and b >= -tol and c >= -tol


def _project_and_slide_static(startpt, endpt, intersection, mesh,
                              max_meshpt_dist, prev_idx=None, walls=()):
    '''Once we have an intersection point with an immersed mesh, slide the 
    agent along the mesh for its remaining movement (frictionless 
    boundary interaction), and then determine what happens if we fall off 
    the edge of the element or if the element rotates away.
    
    NOTE: Because we do not know the mass of the agents or the properties
    of the fluid, we neglect inertial and drag forces in this computation.

    Parameters
    ----------
    startpt : length 2 or 3 array
        original start point of movement, before intersection
    endpt : length 2 or 3 array
        original end point of movement, w/o intersection
    intersection : list-like of data
        result of seg_intersect_2D or seg_intersect_3D_triangles. various 
        information about the intersection with the immersed mesh element
    mesh : Nx2x2 or Nx3x3 array
        eligible (nearby) mesh elements for interaction
    max_meshpt_dist : float
        max distance between two points on a mesh element (used to determine 
        how far away from startpt to search for mesh elements). 
        Passed-through here solely in case of recursion with 
        apply_internal_moving_BC.
    prev_idx : int, optional
        in recursion with adjoining mesh elements, this prevents an infinite
        recursion with, e.g., mesh elements in an acute angle.
    walls : tuple of (dim, coord, inward) tuples, optional
        the domain's noflux walls: each is the plane x[dim] = coord, and
        inward, +1 or -1, is the sign along dim of its inward normal. In 2D, an
        element's end lying on one is a joint between the element and the wall.

    Returns
    -------
    newendpt : length 2 or 3 array
        new endpoint for movement after projection
    contacts : list of (int or None, ndarray)
        the elements the agent rests against at newendpt, as (index into mesh,
        unit normal pointing toward the agent) pairs: the element it ends on,
        any adjacent element or noflux wall (index None) it was backed off at
        a joint, and none when it leaves the mesh
    '''

    # small number to perturb off of the actual boundary in order to avoid
    #   roundoff errors that would allow penetration
    # base its magnitude off of the given coordinate points
    EPS = _boundary_eps(startpt, endpt, mesh)

    # Get full travel vector
    vec = endpt-startpt

    DIM = len(startpt)

    if DIM == 2:
        # intersection comes from _geom.seg_intersect_2D
        x = intersection[0]    # (x,y) coordinates of intersection
        t_I = intersection[1]  # btwn 0 & 1, fraction of movement traveled so far
        Q0 = intersection[2]   # edge of mesh element intersected
        Q1 = intersection[3]   # edge of mesh element intersected
        idx = intersection[4]  # index into mesh that will yield Q0 and Q1

        # Get mesh element vector
        Qvec = Q1-Q0
        Qvec_u = Qvec/np.linalg.norm(Qvec)

        # Find direction indicator for which side of the mesh element the 
        #   agent hit the element.
        agent_prev_loc = startpt + vec*(t_I-0.00001)
        dir_vec = agent_prev_loc-x
        Q_orth_u = np.array([Qvec_u[1],-Qvec_u[0]])
        # side_signum will orient back in the direction the agent came from
        side_signum = np.dot(dir_vec,Q_orth_u)\
            /np.linalg.norm(np.dot(dir_vec,Q_orth_u))
        # Get a normal to the mesh element that points back toward where the 
        #   agent came from.
        Q_norm_u = side_signum*Q_orth_u
        
        # get a perpendicular INTO the element
        # Qperp_in = lambda t: -side_signum*np.array([Qvec(t)[1],-Qvec(t)[0]])

        # Vector projection of vec onto direction Q is obtained via 
        #   Q/||Q||*dot(vec,Q/||Q||) = Q*dot(vec,Q)/||Q||**2.
        proj_vec = Qvec*np.dot(vec,Qvec)/np.dot(Qvec,Qvec)
        # A head-on hit has no tangential component, so there is no sliding
        #   direction. The agent stays where it struck (slide_pt == x below, so
        #   it never runs off the element), but leave this a real vector rather
        #   than a NaN waiting for a future reader.
        proj_vec_norm = np.linalg.norm(proj_vec)
        if proj_vec_norm > 0:
            proj_vec_u = proj_vec/proj_vec_norm
        else:
            proj_vec_u = np.zeros(DIM)

    elif DIM == 3:
        # intersection comes from _geom.seg_intersect_3D_triangles
        x = intersection[0]     # (x,y,z) coordinates of intersection
        t_I = intersection[1]   # btwn 0 & 1, fraction of movement traveled so far
        Q0 = intersection[2]    # first vertex of mesh element intersected
        Q1 = intersection[3]    # second vertex of mesh element intersected
        Q2 = intersection[4]    # third vertex of mesh element intersected
        idx = intersection[5]   # index into mesh that will yield Q0,Q1,Q2

        # Get mesh element vectors
        Qvec10 = Q1-Q0
        Qvec21 = Q2-Q1

        # Find direction indicator for which side of the mesh element the 
        #   agent hit the element.
        agent_prev_loc = startpt + vec*(t_I-0.00001)
        dir_vec = agent_prev_loc-x
        Q_norm = np.cross(Qvec10, Qvec21)
        # side_signum will orient back in the direction the agent came from
        side_signum = np.dot(dir_vec,Q_norm)\
            /np.linalg.norm(np.dot(dir_vec,Q_norm))
        # Make the normal to the mesh element point back toward where the 
        #   agent came from.
        Q_norm = side_signum*Q_norm
        Q_norm_u = Q_norm/np.linalg.norm(Q_norm)

        # Vector projection onto mesh element is obtained by subtracting the
        #   projection onto Q_norm.
        # Vector projection onto Q_norm is 
        #   Qn/||Qn||*dot(vec,Qn/||Qn||) = Qn*dot(vec,Qn)/||Qn||**2
        proj_vec = (vec - Q_norm*np.dot(vec,Q_norm)/np.dot(Q_norm,Q_norm))
        # A head-on hit has no tangential component, so there is no sliding
        #   direction. The agent stays where it struck (slide_pt == x below, so
        #   it never runs off the element), but leave this a real vector rather
        #   than a NaN waiting for a future reader.
        proj_vec_norm = np.linalg.norm(proj_vec)
        if proj_vec_norm > 0:
            proj_vec_u = proj_vec/proj_vec_norm
        else:
            proj_vec_u = np.zeros(DIM)

    # Position of agent at time t
    proj_to_pt = lambda t: (t-t_I)*proj_vec + x
    
    # Projected position at end of time period
    slide_pt = proj_to_pt(1)

    if 1-t_I < 10e-7:
        # Special case where we are practically finished with this time step.
        # Perturb away from the mesh element and return.
        if DIM == 2:
            return _clear_of_mesh(x, Q_norm_u, mesh, idx, EPS, walls)
        return _clear_of_mesh_3D(x, Q_norm_u, mesh, idx, EPS)
        
    ##########                                             ##########
    #####             Test for sliding off the end              #####
    ##########                                             ##########

    if DIM == 2:
        mesh_el_end_len = np.linalg.norm(Qvec)
        Q0_crit_dist = np.linalg.norm(slide_pt - Q0)
        Q1_crit_dist = np.linalg.norm(slide_pt - Q1)
        # Since we are sliding on the mesh element, if the distance from
        #   our new location to either of the mesh endpoints is greater
        #   than the length of the mesh element, we must have gone beyond
        #   the segment somewhere in the past.

        # Check to see if and when we went past the end of the mesh element.
        # Solve (t_edge-t_I)*Qvec*np.dot(vec,Qvec)/np.dot(Qvec,Qvec)+x=Q0 or Q1
        if Q1_crit_dist > mesh_el_end_len+EPS and Q1_crit_dist > Q0_crit_dist:
            # went past Q0
            t_edge = np.linalg.norm((Q0-x)*np.dot(Qvec,Qvec)/np.dot(vec,Qvec)+t_I*Qvec)\
                        /np.linalg.norm(Qvec)
            Q_edge = Q0
        elif Q0_crit_dist > mesh_el_end_len+EPS and Q0_crit_dist > Q1_crit_dist:
            t_edge = np.linalg.norm((Q1-x)*np.dot(Qvec,Qvec)/np.dot(vec,Qvec)+t_I*Qvec)\
                        /np.linalg.norm(Qvec)
            Q_edge = Q1
        else:
            t_edge = None
    elif DIM == 3:
        # Decide whether the agent slid off the triangle, mirroring the 2D branch
        # above (which keys on whether slide_pt overshot the segment, NOT on where
        # the agent currently sits). Basing the decision on slide_pt rather than on
        # x is what makes this correct when x lies exactly on an edge -- the
        # recursion-onto-an-adjacent-triangle entry, or a degenerate hit landing on
        # a shared edge -- where a detector keyed on x would spuriously re-report
        # the edge it is sitting on and stick the agent there (and the 2D method,
        # used for edge detection, does return such a start-on-edge touch).
        Q0_list = np.array(intersection[2:5]) # Q0,Q1,Q2
        Q1_list = Q0_list[(1,2,0),:] # Q1,Q2,Q0
        if _point_in_triangle(slide_pt, Q0, Q1, Q2):
            # Projected end is still on the triangle: no edge was crossed.
            t_edge = None
        else:
            # Slid off: the exit is the last triangle edge the slide crosses
            # (largest s_I). x->slide_pt crosses a convex triangle's boundary at
            # most where it leaves; if x sits on an edge, that start touch has the
            # smaller s_I and is correctly skipped by taking the max.
            hits = _geom.seg_intersect_2D(x, slide_pt, Q0_list, Q1_list,
                                          get_all=True)
            hits = list(hits) if hits is not None else []
            if not hits:
                # Numerical corner case (slide_pt just outside but no crossing
                # found); treat as ending on the element.
                t_edge = None
            else:
                tri_intersect = max(hits, key=lambda r: r[1])
                t_edge = t_I + (1-t_I)*tri_intersect[1]
                x_edge = tri_intersect[0]
                idx_edge = tri_intersect[4]
            
    ##########                                                  ##########
    #####       Algorithms for going past end of mesh element        #####
    ##########                                                  ##########

    if t_edge is not None:
        # Find any adjacent mesh segments on the end we went past that would
        #   cause intersection
        if DIM == 2:
            # The joint between two segments has a single angle, and the slide
            #   direction is already the right reference for ranking candidates.
            rank_vec_u = proj_vec_u
            # In 2D, this is any mesh element that contains the endpoint
            #   we went past except the current mesh element
            if Q1_crit_dist > Q0_crit_dist:
                # went past Q0
                pt_bool = np.isclose(np.linalg.norm(mesh.reshape(
                    (mesh.shape[0]*mesh.shape[1],mesh.shape[2]))-Q0, axis=1), 0)
            else:
                # went past Q1
                pt_bool = np.isclose(np.linalg.norm(mesh.reshape(
                    (mesh.shape[0]*mesh.shape[1],mesh.shape[2]))-Q1, axis=1), 0)
            pt_bool = pt_bool.reshape((mesh.shape[0],mesh.shape[1]))
            # remove current mesh element
            pt_bool[idx,:] = False
            adj_mesh = mesh[np.any(pt_bool,axis=1)]
            
            # Determine if there are intersections with adjacent mesh elements
            if len(adj_mesh) > 0:
                # index into mesh for adjacent mesh elements
                adj_mesh_idx = np.any(pt_bool,axis=1).nonzero()[0]
                # get vectors in adjacent meshes oriented away from current edgepoint
                pt_bool_0 = pt_bool[adj_mesh_idx,0]
                adj_vec = np.zeros((adj_mesh.shape[0],adj_mesh.shape[2]))
                # if first entry is the focal edgepoint, get vector from that
                adj_vec[pt_bool_0] = adj_mesh[pt_bool_0,1,:] - \
                                        adj_mesh[pt_bool_0,0,:]
                # otherwise, get vector from the second edgepoint as the focal one
                adj_vec[~pt_bool_0] = adj_mesh[~pt_bool_0,0,:] - \
                                        adj_mesh[~pt_bool_0,1,:]
                # intersection cases will have an angle of -pi/2 to pi/2 between
                #   Q_norm_u and the adjacent mesh element oriented from the
                #   edge the agent is on. That means the dot product is positive.
                # A zero-length element -- what a duplicated vertex in a mesh
                #   file produces -- has no direction to slide along, so drop it
                #   rather than normalize a zero vector into a NaN.
                intersect_bool = np.logical_and(
                    np.dot(adj_vec, Q_norm_u) >= 0,
                    np.linalg.norm(adj_vec, axis=-1) > EPS)
            else:
                intersect_bool = np.array([False])

        elif DIM == 3:
            if idx_edge == 0:
                # Went past Q0Q1
                pt_bool0 = np.isclose(np.linalg.norm(mesh.reshape(
                        (mesh.shape[0]*mesh.shape[1],mesh.shape[2]))-Q0, axis=1), 0)
                pt_bool1 = np.isclose(np.linalg.norm(mesh.reshape(
                        (mesh.shape[0]*mesh.shape[1],mesh.shape[2]))-Q1, axis=1), 0)
            elif idx_edge == 1:
                # Went past Q1Q2
                pt_bool0 = np.isclose(np.linalg.norm(mesh.reshape(
                        (mesh.shape[0]*mesh.shape[1],mesh.shape[2]))-Q1, axis=1), 0)
                pt_bool1 = np.isclose(np.linalg.norm(mesh.reshape(
                        (mesh.shape[0]*mesh.shape[1],mesh.shape[2]))-Q2, axis=1), 0)
            elif idx_edge == 2:
                # Went past Q2Q0
                pt_bool0 = np.isclose(np.linalg.norm(mesh.reshape(
                        (mesh.shape[0]*mesh.shape[1],mesh.shape[2]))-Q2, axis=1), 0)
                pt_bool1 = np.isclose(np.linalg.norm(mesh.reshape(
                        (mesh.shape[0]*mesh.shape[1],mesh.shape[2]))-Q0, axis=1), 0)
            pt_bool0 = pt_bool0.reshape((mesh.shape[0],mesh.shape[1]))
            pt_bool1 = pt_bool1.reshape((mesh.shape[0],mesh.shape[1]))
            # remove current mesh element
            pt_bool0[idx,:] = False
            pt_bool1[idx,:] = False
            adj_mesh = mesh[np.logical_and(np.any(pt_bool0,axis=1),
                                        np.any(pt_bool1,axis=1))]
            
            # Determine if there are intersections with adjacent mesh elements
            if len(adj_mesh) > 0:
                # index into mesh for adjacent mesh elements
                adj_mesh_idx = np.logical_and(np.any(pt_bool0,axis=1),
                                            np.any(pt_bool1,axis=1)).nonzero()[0]
                # we need the mesh point of the adjacent mesh that is not part of the
                #   edge of intersection
                other_bool = np.logical_not(np.logical_or(pt_bool0[adj_mesh_idx,:],
                                                        pt_bool1[adj_mesh_idx,:]))
                adj_Q_other = adj_mesh[other_bool,:]
                # get vector pointed away from shared edge on adjacent elements
                adj_vec = adj_Q_other - x_edge

                # The joint between two triangles is a dihedral about the edge
                #   they share, so measure it in the plane perpendicular to that
                #   edge. Where a candidate's third vertex sits *along* the edge
                #   is free to vary without changing the dihedral at all, and
                #   must not be allowed to influence which candidate is chosen.
                E0, E1 = ((Q0, Q1), (Q1, Q2), (Q2, Q0))[idx_edge]
                e_vec = E1 - E0
                e_hat = e_vec/np.linalg.norm(e_vec)
                adj_vec = adj_vec - np.outer(adj_vec @ e_hat, e_hat)
                rank_vec = proj_vec_u - np.dot(proj_vec_u, e_hat)*e_hat
                rank_vec_norm = np.linalg.norm(rank_vec)
                # A slide running exactly along the edge never crosses it, so
                #   this is unreachable in practice; fall back rather than
                #   divide by zero if it ever is.
                if rank_vec_norm > 0:
                    rank_vec_u = rank_vec/rank_vec_norm
                else:
                    rank_vec_u = proj_vec_u

                # intersection cases will have an angle of -pi/2 to pi/2 between
                #   Q_norm_u and this vector oriented away from the edge the agent
                #   is on. That means the dot product is positive.
                # A candidate whose third vertex lies on the edge's own line is a
                #   zero-area sliver with no dihedral to speak of; drop it rather
                #   than normalize a zero vector.
                intersect_bool = np.logical_and(
                    np.dot(adj_vec, Q_norm_u) >= 0,
                    np.linalg.norm(adj_vec, axis=-1) > EPS)
            else:
                intersect_bool = np.array([False])

        # A noflux wall the element ends on, at the vertex the agent went
        #   past, is a candidate like an adjacent element, marked by the
        #   negative index -1 - k for wall_dirs[k].
        wall_dirs = []
        if DIM == 2 and walls:
            wall_dirs = _wall_directions(Q_edge, Q_norm_u, walls)
            if wall_dirs:
                if len(adj_mesh) == 0:
                    adj_vec = np.zeros((0, 2))
                    adj_mesh_idx = np.zeros(0, dtype=int)
                    intersect_bool = np.zeros(0, dtype=bool)
                adj_vec = np.vstack([adj_vec] + [t for t, _ in wall_dirs])
                adj_mesh_idx = np.concatenate(
                    (adj_mesh_idx, -1 - np.arange(len(wall_dirs))))
                intersect_bool = np.concatenate(
                    (intersect_bool, np.ones(len(wall_dirs), dtype=bool)))

        # Handle any intersections with adjacent elements and return
        if np.any(intersect_bool):
            # Get info about the relevant adjacent elements
            adj_vec = adj_vec[intersect_bool]
            # adj_vec is (k,DIM) and its norms are (k,); keepdims makes the
            # division per-element rather than per-coordinate.
            adj_vec_u = adj_vec/np.linalg.norm(adj_vec, axis=-1, keepdims=True)
            adj_vec_idx = adj_mesh_idx[intersect_bool]
            if adj_vec.shape[0] > 1:
                # Get the mesh element that forms the most acute angle with the
                #   current one, equivalently the largest angle between proj_vec
                #   and adj_vec. The agent reaches the joint hugging the current
                #   element, so it lies in the wedge bounded by that element and
                #   this one; every other candidate is beyond it.
                # clip protects against roundoff error
                proj_adj_angles = np.arccos(
                    np.clip(adj_vec_u @ rank_vec_u,-1.0, 1.0)
                    ) # (k,), all within interval [0,pi]
                adj_vec_int_idx = np.argmax(proj_adj_angles)
                adj_vec = adj_vec[adj_vec_int_idx,:]
                adj_vec_u = adj_vec_u[adj_vec_int_idx,:]
                adj_idx = adj_vec_idx[adj_vec_int_idx]
            else:
                adj_vec = adj_vec[0,:]
                adj_vec_u = adj_vec_u[0,:]
                adj_idx = adj_mesh_idx[intersect_bool][0]
                
            # Decide whether the agent stays at the joint or moves on to the
            #   adjacent element. It stays if the adjacent element is the one it
            #   just came from (prev_idx), or if its movement would not carry it
            #   along the adjacent element, away from the joint. That second
            #   test uses the full movement vec, the same vector the recursion
            #   below projects onto the adjacent element: a positive component
            #   along adj_vec_u means the agent travels along it.
            advances = np.dot(vec, adj_vec_u) > 0
            if (prev_idx is not None and prev_idx == adj_idx) or not advances:
                # Stay put: back away from the joint into the wedge between the
                #   two elements, ending EPS from both. In 3D that also clears
                #   any other triangle meeting there when the agent is at a
                #   vertex.
                if DIM == 2:
                    point = _clear_of_joint(Q_edge, Q_norm_u, Q_edge,
                                            -rank_vec_u, adj_vec_u, EPS)
                    # It rests against both; collinear elements share the
                    #   current element's normal.
                    contacts = [(idx, Q_norm_u)]
                    if adj_idx < 0:
                        contacts.append((None, wall_dirs[-1 - adj_idx][1]))
                    else:
                        n_adj = _joint_normal(-rank_vec_u, adj_vec_u)
                        if n_adj is not None:
                            contacts.append((adj_idx, n_adj))
                    return point, contacts
                elif DIM == 3:
                    return _slide_along_fold_3D(
                        vec, x_edge, t_edge, E0, E1, e_hat, Q_norm_u, mesh,
                        idx, max_meshpt_dist, EPS, walls)
            # Otherwise, slide on adjacent mesh element. An agent advancing
            #   along a wall leaves the element by the section "No
            #   intersection with adjacent element" below, and the domain pass
            #   clamps it to the wall if it ends past it.
            elif adj_idx >= 0:
                # Terminates: the agent enters the new element at the shared
                #   joint and, since it transfers only when its movement
                #   advances away from that joint, leaves by the far end. Each
                #   transfer thus consumes a whole element length, bounding the
                #   recursion by |vec|/(shortest element). The advance test above
                #   and the exclusion of zero-length elements both carry this.
                # Repeat project_and_slide on new segment.
                if DIM == 2:
                    adj_intersect = (Q_edge, t_edge, 
                                        mesh[adj_idx,0,:],
                                        mesh[adj_idx,1,:], adj_idx)
                    # Supply new start/end pts based on new intersection point 
                    #   and original trajectory
                    newstartpt = Q_edge - t_edge*vec
                    newendpt = Q_edge + (1-t_edge)*vec
                elif DIM == 3:
                    adj_intersect = (x_edge, t_edge, mesh[adj_idx,0,:],
                                    mesh[adj_idx,1,:], mesh[adj_idx,2,:],
                                    adj_idx)
                    # Supply new start/end pts based on new intersection point 
                    #   and original trajectory
                    newstartpt = x_edge - t_edge*vec
                    newendpt = x_edge + (1-t_edge)*vec

                return _project_and_slide_static(newstartpt, newendpt, 
                                                        adj_intersect, 
                                                        mesh, max_meshpt_dist, 
                                                        prev_idx=idx,
                                                        walls=walls)
                
    ##########                                         ##########
    #####       No intersection with adjacent element       #####
    ##########                                         ##########

    if t_edge is not None:
        # Continue on the original trajectory from the time of separation
        #   from the mesh element.
        # Recursively check for more intersections. This terminates because the
        #   remaining movement (1-t_edge)*vec strictly shrinks each time, but
        #   unlike the transfer above nothing bounds how much, so it limits
        #   depth only loosely.
        if DIM == 2:
            newstartpt = Q_edge + EPS*Q_norm_u
        elif DIM == 3:
            newstartpt = x_edge + EPS*Q_norm_u
        # The recursion hands on (1-t_edge)*vec, so it terminates only if that is
        #   strictly shorter than vec, i.e. only if t_edge > 0. Nothing in the
        #   arithmetic above guarantees that in floating point: a near-tangent hit
        #   could round t_edge to 0, and the recursion would then re-pose this
        #   exact problem forever. Stop the agent at the separation point instead;
        #   it is already displaced EPS along the outward normal, so it ends up
        #   outside the boundary. Spelled "not t_edge > 0" so a NaN stops too.
        if not t_edge > 0: return newstartpt, [(idx, Q_norm_u)]
        newendpt = newstartpt + (1-t_edge)*vec
        return _continue_after_exit_static(
            newstartpt, newendpt, mesh, max_meshpt_dist, walls)
    else:
        # Ended on mesh element
        # Perturb back toward where the agent came from, clear of the joint at
        #   the nearer vertex when the slide ended close to it (or within EPS
        #   past it, which does not count as going past).
        if DIM == 2:
            return _clear_of_mesh(slide_pt, Q_norm_u, mesh, idx, EPS, walls)
        return _clear_of_mesh_3D(slide_pt, Q_norm_u, mesh, idx, EPS)


def _tri_seam_intersect_3D(P0, P1, tris, tol=1e-12):
    '''First intersection of segment P0 -> P1 with 3D triangles tris, accepting
    hits on or within barycentric tolerance tol of an edge.

    tris has shape (N, 3, 3). Used at a fold vertex where P0 -> P1 can cross
    a continuation pair along their shared edge and miss exact zero-tolerance
    barycentric bounds by floating-point roundoff. When the accepted hit has
    a negative barycentric coordinate in [-tol, 0), the returned point is
    clamped onto the triangle and shifted 1e-12 toward its centroid so a
    subsequent 2D exit test sees a crossing.

    Returns None when no triangle in tris is hit, otherwise the 6-tuple
    (x, s_I, Q0, Q1, Q2, idx) matching _geom.seg_intersect_3D_triangles.
    '''
    Q0, Q1, Q2 = tris[:, 0, :], tris[:, 1, :], tris[:, 2, :]
    Q1Q0 = Q1 - Q0
    Q2Q0 = Q2 - Q0
    n_list = np.cross(Q1Q0, Q2Q0)
    u = P1 - P0
    s_I_list = _geom.seg_intersect_3D_plane(u, n_list, Q0 - P0)
    best = None
    for i, s_I in enumerate(s_I_list):
        if s_I == -1 or (best is not None and s_I >= best[1]):
            continue
        n_len = np.linalg.norm(n_list[i])
        if not n_len > 0:
            continue
        cross_pt = P0 + s_I*u
        normal = n_list[i]/n_len
        A_dbl = np.dot(n_list[i], normal)
        Q0Pt = cross_pt - Q0[i]
        c0 = np.dot(np.cross(Q0Pt, Q2Q0[i]), normal)/A_dbl
        c1 = np.dot(np.cross(Q1Q0[i], Q0Pt), normal)/A_dbl
        c2 = 1.0 - c0 - c1
        coords = np.array([c0, c1, c2])
        if np.all(coords >= -tol):
            if coords.min() < 0:
                c = np.maximum(coords, 0.0)
                c /= c.sum()
                c = (1.0 - 1e-12)*c + 1e-12/3.0
                cross_pt = c[2]*Q0[i] + c[0]*Q1[i] + c[1]*Q2[i]
            best = (cross_pt, float(s_I), Q0[i], Q1[i], Q2[i], i)
    return best


def _continue_after_exit_static(newstartpt, newendpt, mesh, max_meshpt_dist,
                                walls, seam_vertex=None, seam_edge=None):
    '''Continue static-mesh collision resolution from newstartpt toward
    newendpt after an agent leaves an element or fold edge.

    Searches eligible elements of mesh along newstartpt -> newendpt. When
    seam_vertex and seam_edge = (E0, E1) are given and the exact 3D triangle
    check finds no hit, triangles in the eligible subset that meet
    seam_vertex without sharing (E0, E1) are re-checked with _tri_seam_intersect_3D.
    Returns (newendpt, []) when nothing is hit, otherwise recurses into
    _project_and_slide_static.
    '''
    DIM = len(newstartpt)
    close_mesh, _ = _get_eligible_static_mesh_elements(
        newstartpt, newendpt, mesh, max_meshpt_dist*2/3)
    if len(close_mesh) == 0:
        return newendpt, []
    if DIM == 2:
        intersection_n = _geom.seg_intersect_2D(
            newstartpt, newendpt, close_mesh[:, 0, :], close_mesh[:, 1, :])
    else:
        intersection_n = _geom.seg_intersect_3D_triangles(
            newstartpt, newendpt,
            close_mesh[:, 0, :], close_mesh[:, 1, :], close_mesh[:, 2, :])
        if intersection_n is None and seam_vertex is not None:
            E0, E1 = seam_edge
            at_V = np.any(
                np.isclose(np.linalg.norm(close_mesh - seam_vertex, axis=-1),
                           0), axis=1)
            on_E0 = np.any(
                np.isclose(np.linalg.norm(close_mesh - E0, axis=-1), 0),
                axis=1)
            on_E1 = np.any(
                np.isclose(np.linalg.norm(close_mesh - E1, axis=-1), 0),
                axis=1)
            cand_idx = np.nonzero(at_V & ~(on_E0 & on_E1))[0]
            if len(cand_idx) > 0:
                hit = _tri_seam_intersect_3D(
                    newstartpt, newendpt, close_mesh[cand_idx])
                if hit is not None:
                    intersection_n = (*hit[:-1], int(cand_idx[hit[-1]]))
    if intersection_n is None:
        return newendpt, []
    elem = close_mesh[intersection_n[-1]]
    idx_n = np.argwhere((elem == mesh).all(axis=(1, 2)))[0, 0]
    intersection_n = (*intersection_n[:-1], idx_n)
    return _project_and_slide_static(
        newstartpt, newendpt, intersection_n, mesh, max_meshpt_dist,
        walls=walls)


def _slide_along_fold_3D(vec, x_edge, t_edge, E0, E1, e_hat, Q_norm_u, mesh,
                         idx, max_meshpt_dist, EPS, walls):
    '''Slide an agent along a 3D concave fold edge (E0, E1) from x_edge for
    the remaining step fraction 1 - t_edge.

    vec is the full step displacement endpt - startpt, e_hat is the unit
    vector from E0 to E1, and Q_norm_u is mesh[idx]'s unit normal toward the
    agent. Projects the remaining movement (1 - t_edge)*vec onto e_hat. If the
    slide ends on the edge, backs the endpoint off via _clear_of_mesh_3D. If
    it reaches the edge endpoint ahead of x_edge, stops there backed off by
    _clear_of_mesh_3D when the step is nearly exhausted or the faces meeting at
    that vertex block all motion along vec, and otherwise continues along
    the remaining free displacement via _continue_after_exit_static.
    '''
    v_fold = float(np.dot(vec, e_hat))
    vec_norm = float(np.linalg.norm(vec))
    if not 1.0 - t_edge > 0 or abs(v_fold) <= 1e-12*vec_norm:
        return _clear_of_mesh_3D(x_edge, Q_norm_u, mesh, idx, EPS)
    if v_fold > 0:
        fold_u, V_end = e_hat, E1
    else:
        fold_u, V_end = -e_hat, E0
    fold_dist = (1.0 - t_edge)*abs(v_fold)
    dist_to_end = max(0.0, float(np.dot(V_end - x_edge, fold_u)))
    if fold_dist <= dist_to_end:
        fold_end = x_edge + fold_dist*fold_u
        return _clear_of_mesh_3D(fold_end, Q_norm_u, mesh, idx, EPS)
    t_end = t_edge + dist_to_end/abs(v_fold)
    point, contacts = _clear_of_mesh_3D(V_end, Q_norm_u, mesh, idx, EPS)
    if 1.0 - t_end < 10e-7:
        return point, contacts
    normals = np.array([n for _, n in contacts])
    v_adm = _admissible_velocity(vec, normals, np.zeros_like(normals))
    if np.linalg.norm(v_adm) <= 1e-12*vec_norm:
        return point, contacts
    newendpt = point + (1.0 - t_end)*vec
    return _continue_after_exit_static(
        point, newendpt, mesh, max_meshpt_dist, walls,
        seam_vertex=V_end, seam_edge=(E0, E1))


def _project_and_slide_moving(startpt, endpt, intersection, mesh_start,
                              mesh_end, max_meshpt_dist, max_mov,
                              prev_idx=None, walls=()):
    '''Once we have an intersection point with an immersed mesh, slide the 
    agent along the moving mesh for its remaining movement (frictionless 
    boundary interaction), and then determine what happens if we fall off 
    the edge of the element or if the element rotates away.
    
    NOTE: Because we do not know the mass of the agents or the properties
    of the fluid, we neglect inertial and drag forces in this computation.

    Parameters
    ----------
    startpt : length 2 or 3 array
        original start point of movement, before intersection
    endpt : length 2 or 3 array
        original end point of movement, w/o intersection
    intersection : list-like of data
        result of seg_intersect_2D_multilinear_poly. various information 
        about the intersection with the immersed mesh element
    mesh_start : Nx2x2 or Nx3x3 array 
        eligible (nearby) mesh elements for interaction as they are at the 
        start time
    mesh_end : Nx2x2 or Nx3x3 array 
        eligible (nearby) mesh elements for interaction as they are at the 
        end time
    max_meshpt_dist : float
        max distance between two points on a mesh element (used to determine 
        how far away from startpt to search for mesh elements). 
        Passed-through here solely in case of recursion with 
        apply_internal_moving_BC.
    max_mov : float
        maximum distance any mesh vertex moved. Passed-through here solely 
        in case of recursion with apply_internal_moving_BC.
    prev_idx : int, optional
        in recursion with adjoining mesh elements, this prevents an infinite 
        recursion with, e.g., mesh elements in an acute angle.
    walls : tuple of (dim, coord, inward) tuples, optional
        the domain's noflux walls: each is the plane x[dim] = coord, and
        inward, +1 or -1, is the sign along dim of its inward normal. An
        element's end lying on one is a joint between the element and the wall.

    Returns
    -------
    newendpt : length 2 array
        new endpoint for movement after projection
    contacts : list of (int or None, ndarray)
        the elements the agent rests against at newendpt, as (index into
        mesh_start and mesh_end, unit normal pointing toward the agent) pairs:
        the element it ends on, any adjacent element or noflux wall (index
        None) it was backed off at a joint, and none when it leaves the
        mesh. Normals are those of the
        elements in mesh_end, except where a guard stops a slide that cannot
        advance: there they are the normals at the time it stops.
    '''

    # small number to perturb off of the actual boundary in order to avoid
    #   roundoff errors that would allow penetration
    # base its magnitude off of the given coordinate points
    EPS = _boundary_eps(startpt, endpt, mesh_start, mesh_end)

    DIM = len(startpt)

    if DIM != 2:
        raise NotImplementedError("3D moving meshes not supported for sliding.")
    
    x = intersection[0]    # (x,y) coordinates of intersection
    t_I = intersection[1]  # btwn 0 & 1, fraction of movement traveled so far
    Q0 = intersection[2]   # edge of mesh element at time of intersection
    Q1 = intersection[3]   # edge of mesh element at time of intersection
    idx = intersection[4]  # index into mesh_start/end above
    
    # Get full travel vector, to be integrated from t_I to 1
    vec = endpt-startpt

    Q_tI = Q1-Q0 # vector in direction of mesh elem at t_I
    Q_end = mesh_end[idx,1,:] - mesh_end[idx,0,:] # same but at t=1
    Qvec = lambda t: ((1-t)*Q_tI+(t-t_I)*Q_end)/(1-t_I) # same but as func of t
    Q0_t = lambda t: ((1-t)*Q0+(t-t_I)*mesh_end[idx,0,:])/(1-t_I) # interp of Q0
    # Signed barycentric coordinate of point x along the element at time t:
    #   0 at Q0, 1 at Q1, negative past Q0 and greater than 1 past Q1.
    s_of = lambda t, x: np.dot(x-Q0_t(t), Qvec(t))/np.dot(Qvec(t), Qvec(t))

    # Barycentric position of intersection on mesh element from Q0: the signed
    #   projection of x-Q0 onto the element, defined for any nonzero element.
    s_I = np.dot(x-Q0, Q_tI)/np.dot(Q_tI, Q_tI)
    # side_signum will orient back in the direction the agent came from
    side_signum = _side_came_from(startpt, vec, t_I, s_I, Q_tI,
                                  mesh_start[idx], mesh_end[idx])

    # get a perpendicular into the element
    Qperp = lambda t: -side_signum*np.array([Qvec(t)[1],-Qvec(t)[0]])
    # derivatives
    Qvec_d = (Q_end-Q_tI)/(1-t_I)
    Q0_d = (mesh_end[idx,0,:]-Q0)/(1-t_I)

    # Vector projection of vec onto direction Q is obtained via 
    #   Q/||Q||*dot(vec,Q/||Q||) = Q*dot(vec,Q)/||Q||**2.
    # Agent movement is the sum of two components:
    #   1) Movement along Qvec(t) due to projection of agent velocity (mesh 
    #       element is frictionless so does not impact this)
    #   2) Movement ortho to Qvec(t) due to movement of the mesh element
    # This means that dx/dt is the projection of vec onto direction Qvec plus 
    #   dx/dt due to mesh element movement projected onto direction Qperp.
    # dx/dt due to mesh element is given by 
    #   dx/dt = dQ0/dt + dQvec/dt*s(t) + Qvec*ds/dt where s(T) is the 
    #   barycentric coordinate of x(t) on the mesh element,
    #   s(t) = (x(t)-Q0(t)).Qvec(t)/||Qvec(t)||**2 (s_of above). The third term
    #   in dx/dt can be neglected because the dot product of Qvec and Qperp is
    #   zero.

    # Derivative of agent movement
    def x_DE(t,x):
        return Qvec(t)*np.dot(vec,Qvec(t))/np.dot(Qvec(t),Qvec(t)) +\
        Qperp(t)*np.dot(Q0_d + Qvec_d*s_of(t,x),
                        Qperp(t))/np.dot(Qperp(t),Qperp(t))
    
    # Solve for position at time t. The run-off tests and root solves below
    #   revisit the same times, so each position is kept once computed.
    # The agent stays on the element's line throughout the slide, so each
    #   integrated position is projected back onto that line: the integration
    #   error is then all along the element, and the EPS back-off from it is
    #   exact. The projection leaves s unchanged.
    path = {t_I: x}
    def proj_to_pt(t):
        if t not in path:
            y = integrate.solve_ivp(x_DE, t_span=(t_I,t), y0=x,
                                    rtol=1e-7, atol=1e-12).y[:,-1]
            path[t] = Q0_t(t) + s_of(t, y)*Qvec(t)
        return path[t].copy()

    # integrate to 1 to determine the final sliding location on the mesh element
    slide_pt = proj_to_pt(1)

    if 1-t_I < 10e-7:
        # Special case where we are practically finished with this time step.
        # Get a normal to the final position of mesh element that points 
        #   back toward where the agent came from. perturb in that direction
        norm_out_u = side_signum*np.array([Q_end[1],-Q_end[0]])
        norm_out_u /= np.linalg.norm(norm_out_u)
        # pull slide_pt back a bit for numerical stability and return
        return x + EPS*norm_out_u, [(idx, norm_out_u)]
    
    ##########                                             ##########
    #####             Test for sliding off the end              #####
    ##########                                             ##########

    # The agent's place along the element is measured by sigma, its signed
    #   distance from Q0 (negative past Q0), and by h = sigma - |Qvec|, its
    #   signed distance past Q1. Projecting x_DE onto Qvec gives
    #       dsigma/dt = Qvec(t).(vec - dQ0/dt)/|Qvec(t)|,
    #       dh/dt     = Qvec(t).(vec - dQ1/dt)/|Qvec(t)|,
    #   so along the element the agent moves relative to the endpoint in
    #   question. Both numerators are affine in t and change sign at most
    #   once, so sigma and h are each unimodal on [t_I,1]: the extremes are at
    #   t_I, at 1, or at the numerator's root. Sampling sigma and h at those
    #   times detects every run-off past either end, and the set of times off
    #   an end is a single interval, so the run-off time is the one root of
    #   sigma (or h) between its last on-element extreme and a sample off the
    #   end.
    Q1_d = Q0_d + Qvec_d
    sigma_at = lambda t: s_of(t, proj_to_pt(t))*np.linalg.norm(Qvec(t))
    h_at = lambda t: (s_of(t, proj_to_pt(t)) - 1)*np.linalg.norm(Qvec(t))

    def t_star(u):
        # The root in (t_I,1) of Qvec(t).u, which is affine in t, or None.
        #   Qvec is the interpolation (1-p)*Q_tI + p*Q_end in
        #   p = (t-t_I)/(1-t_I), so the root is at p = Q_tI.u/(Q_tI-Q_end).u.
        den = np.dot(Q_tI-Q_end, u)
        if den == 0:
            return None
        t = t_I + (1-t_I)*np.dot(Q_tI, u)/den
        return t if t_I < t < 1 else None

    def first_run_off(f, sign, t_c):
        # First time in [t_I,1] at which the agent is off the end measured by
        #   f (sigma_at with sign=-1, h_at with sign=+1), or None. g = sign*f
        #   is positive off the end; t_c is the root of g's derivative.
        for t_s in (t_c, 1):
            if t_s is None or not sign*f(t_s) > EPS:
                continue
            # g rises from a to t_s through its one root there. a is t_I, or
            #   t_c when g first falls to a negative minimum there (the agent
            #   first moves onto the element, away from this end), which also
            #   covers contact at the endpoint itself, where g(t_I) is zero to
            #   roundoff.
            a = t_I
            if t_c is not None and t_c < t_s and \
                    sign*f(t_c) < min(sign*f(t_I), 0):
                a = t_c
            if sign*f(a) >= 0:
                return a
            return optimize.brentq(f, a, t_s)
        return None

    t_off_Q0 = first_run_off(sigma_at, -1, t_star(vec-Q0_d))
    t_off_Q1 = first_run_off(h_at, 1, t_star(vec-Q1_d))
    went_past_el_bool = t_off_Q0 is not None or t_off_Q1 is not None

    if went_past_el_bool:
        # The agent leaves at whichever end it reaches first.
        past_Q0 = t_off_Q1 is None or (t_off_Q0 is not None and
                                       t_off_Q0 <= t_off_Q1)
        if past_Q0:
            t_edge = t_off_Q0
            # location of Q0 as a function of time, plus its derivative
            Q_edge = lambda t: ((1-t)*Q0 + (t-t_I)*mesh_end[idx,0,:])/(1-t_I)
            Q_edge_prime = (mesh_end[idx,0,:]-Q0)/(1-t_I)
        else:
            t_edge = t_off_Q1
            # location of Q1 as a function of time, plus its derivative
            Q_edge = lambda t: ((1-t)*Q1 + (t-t_I)*mesh_end[idx,1,:])/(1-t_I)
            Q_edge_prime = (mesh_end[idx,1,:]-Q1)/(1-t_I)
    
    ##########                                             ##########
    #####                Test for rotating away                 #####
    ##########                                             ##########

    # Check for the mesh element rotating until it is moving faster 
    #   than vec in the direction orth to the element (before reaching the 
    #   edge of the element). The speed of Qperp should be a convex up 
    #   function of position x along the element, which means we can check 
    #   the final time to see if this is possible.
    if went_past_el_bool:
        t_end = t_edge
    else:
        t_end = 1

    vec_Q_perp = np.dot(vec,Qperp(t_end))/np.dot(Qperp(t_end),Qperp(t_end))
    x_Q_perp = np.dot(Q0_d + Qvec_d*s_of(t_end, proj_to_pt(t_end)),
                    Qperp(t_end))/np.dot(Qperp(t_end),Qperp(t_end))
    rotated_past_bool = x_Q_perp > vec_Q_perp
    
    if rotated_past_bool:
        # Determine when the velocity magnitudes in the ortho direction 
        #   matched. This is a root finding problem.
        spd_diff = lambda t: np.dot(Q0_d + Qvec_d*s_of(t, proj_to_pt(t)),
            Qperp(t))/np.dot(Qperp(t),Qperp(t)) -\
            np.dot(vec,Qperp(t))/np.dot(Qperp(t),Qperp(t))
        
        sol = optimize.root_scalar(spd_diff, method='brentq', bracket=(t_I,t_end))

        if not sol.converged:
            raise RuntimeError("Brentq did not converge.")
        t_rot = sol.root
        # for debugging
        # print(f't_rot = {t_rot}')
        # rotated away before end of element was reached
        went_past_el_bool = False

    ##########                                                  ##########
    #####       Algorithms for going past end of mesh element        #####
    ##########                                                  ##########
    # If we went past the end of the mesh element, detect intersection with 
    #   adjoining elements.
    if went_past_el_bool:
        # unit vector along the element at edge time, toward the end crossed
        Qvec_tedge = Qvec(t_edge)
        Qslide_vec_u = Qvec_tedge/np.linalg.norm(Qvec_tedge)
        if past_Q0:
            Qslide_vec_u = -Qslide_vec_u
        # projection of vec onto mesh element in dir of travel at edge time
        # proj_Q = np.dot(vec,Qslide_vec_u)*Qslide_vec_u
        # unit normal to current mesh element toward where the agent came from
        norm_out_u = side_signum*np.array([Qvec_tedge[1],-Qvec_tedge[0]])
        norm_out_u /= np.linalg.norm(norm_out_u)

        # Now, find adjacent mesh segments on the end we went past. 
        #   This is any mesh element that contains the endpoint we went past
        #   except the current mesh element
        if past_Q0:
            # went past Q0
            pt_bool = np.isclose(np.linalg.norm(mesh_end.reshape(
                (mesh_end.shape[0]*mesh_end.shape[1],mesh_end.shape[2]))
                -mesh_end[idx,0,:], axis=1), 0)
        else:
            # went past Q1
            pt_bool = np.isclose(np.linalg.norm(mesh_end.reshape(
                (mesh_end.shape[0]*mesh_end.shape[1],mesh_end.shape[2]))
                -mesh_end[idx,1,:], axis=1), 0)
        pt_bool = pt_bool.reshape((mesh_end.shape[0],mesh_end.shape[1]))
        # remove current mesh element
        pt_bool[idx,:] = False
        adj_mesh_end = mesh_end[np.any(pt_bool,axis=1)]

        # if there are any adjacent mesh elements, get their location at 
        #   time t_edge as well and calculate the angle at that time between 
        #   the current mesh element and the adjacent ones. Then react 
        #   accordingly.
        ################
        if len(adj_mesh_end) > 0:
            # index into mesh_end for adjacent mesh elements
            adj_mesh_end_idx = np.any(pt_bool,axis=1).nonzero()[0]
            # location of adj mesh at time t_edge
            adj_mesh_newstart = mesh_start[adj_mesh_end_idx]*(1-t_edge)\
                                +adj_mesh_end*t_edge
            # get vectors in adjacent meshes oriented away from current edgepoint
            pt_bool_0 = pt_bool[adj_mesh_end_idx,0]
            adj_vec = np.zeros((adj_mesh_newstart.shape[0],adj_mesh_newstart.shape[2]))
            # if first entry is the focal edgepoint, get vector from that
            adj_vec[pt_bool_0] = adj_mesh_newstart[pt_bool_0,1,:] - \
                                    adj_mesh_newstart[pt_bool_0,0,:]
            # otherwise, get vector from the second edgepoint as the focal one
            adj_vec[~pt_bool_0] = adj_mesh_newstart[~pt_bool_0,0,:] - \
                                    adj_mesh_newstart[~pt_bool_0,1,:]
            # intersection cases will have an angle of -pi/2 to pi/2 between
            #   norm_out_u and the adjacent mesh element oriented from the
            #   edge the agent is on. That means the dot product is positive.
            # A zero-length element has no direction to slide along; keeping it
            #   as a candidate normalizes a zero vector, and the NaN that
            #   follows sends the moving solver into a loop it never leaves.
            intersect_bool = np.logical_and(
                np.dot(adj_vec, norm_out_u) >= 0,
                np.linalg.norm(adj_vec, axis=-1) > EPS)
        else:
            intersect_bool = np.array([False])

        # A noflux wall the element ends on at the joint J is a candidate like
        #   an adjacent element, marked by the negative index -1 - k for
        #   wall_dirs[k]. Walls do not move; the rows added to
        #   adj_mesh_newstart are never read.
        wall_dirs = []
        if walls:
            # The vertex J at the start and the end of this slide's interval
            v = 0 if past_Q0 else 1
            wall_dirs = _wall_directions(
                np.array([mesh_start[idx, v], mesh_end[idx, v]]), norm_out_u,
                walls)
            if wall_dirs:
                if len(adj_mesh_end) == 0:
                    adj_vec = np.zeros((0, 2))
                    adj_mesh_end_idx = np.zeros(0, dtype=int)
                    adj_mesh_newstart = np.zeros((0, 2, 2))
                    intersect_bool = np.zeros(0, dtype=bool)
                k = len(wall_dirs)
                adj_vec = np.vstack([adj_vec] + [t for t, _ in wall_dirs])
                adj_mesh_end_idx = np.concatenate(
                    (adj_mesh_end_idx, -1 - np.arange(k)))
                adj_mesh_newstart = np.concatenate(
                    (adj_mesh_newstart, np.zeros((k, 2, 2))))
                intersect_bool = np.concatenate(
                    (intersect_bool, np.ones(k, dtype=bool)))
        ################

        if np.any(intersect_bool):
            ########  Went past and intersected adjoining element! ########
            # Get info about it
            adj_vec = adj_vec[intersect_bool]
            # adj_vec is (k,2) and its norms are (k,); keepdims makes the
            # division per-element rather than per-coordinate.
            adj_vec_u = adj_vec/np.linalg.norm(adj_vec, axis=-1, keepdims=True)
            adj_vec_idx = adj_mesh_end_idx[intersect_bool]
            adj_mesh_newstart = adj_mesh_newstart[intersect_bool]
            if adj_vec.shape[0] > 1:
                # Get the one that is most acute on the side of norm_out_u,
                #   equivalently the largest angle between Qslide_vec_u and
                #   adj_vec_u. The agent reaches the joint hugging the element
                #   it is leaving, so it lies in the wedge bounded by that
                #   element and this one; the rest are beyond it.
                # clip protects against roundoff error
                proj_adj_angles = np.arccos(
                    np.clip(adj_vec_u @ Qslide_vec_u,-1.0, 1.0)
                    ) # (k,), all within interval [0,pi]
                adj_vec_int_idx = np.argmax(proj_adj_angles)
                adj_vec = adj_vec[adj_vec_int_idx,:]
                adj_vec_u = adj_vec_u[adj_vec_int_idx,:]
                adj_idx = adj_vec_idx[adj_vec_int_idx]
            else:
                adj_vec = adj_vec[0,:]
                adj_vec_u = adj_vec_u[0,:]
                adj_idx = adj_mesh_end_idx[intersect_bool][0]
                adj_vec_int_idx = 0
            # NOTE: This intersection happens at the same time as sliding 
            #   off of the last element because they are joined together.

            # Decide whether the agent stays at the joint J or moves on to the
            #   adjacent element. It stays if the adjacent element is the one it
            #   just came from (prev_idx), or if it would not travel along the
            #   adjacent element, away from J.
            # On a moving mesh, travel along an element means travel relative
            #   to that element, as in the run-off test above. The agent is at
            #   J, so its rate along the adjacent element is the component of
            #   its velocity relative to J along that element,
            #   (vec - dJ/dt).adj_vec_u, where Q_edge_prime is dJ/dt. When the
            #   whole mesh translates at velocity v, dJ/dt = v, and this is the
            #   static slider's test in the mesh's frame.
            advances = np.dot(vec - Q_edge_prime, adj_vec_u) > 0
            if (prev_idx is not None and prev_idx == adj_idx) or not advances:
                # Stay put at the joint: at the end of the step, back away into
                #   the wedge between the two elements, EPS from both lines.
                if adj_idx < 0:
                    # a wall, which does not move
                    adj_vec_end_u = adj_vec_u
                else:
                    if pt_bool[adj_idx,0]: # first entry is focal edgepoint
                        adj_vec_end = mesh_end[adj_idx,1,:] - mesh_end[adj_idx,0,:]
                    else:
                        adj_vec_end = mesh_end[adj_idx,0,:] - mesh_end[adj_idx,1,:]
                    adj_vec_end_u = adj_vec_end/np.linalg.norm(adj_vec_end)
                # unit vector from the joint along the current element
                Q_end_u = Q_end/np.linalg.norm(Q_end)
                if not past_Q0:
                    # went past Q1, not Q0
                    Q_end_u *= -1
                norm_end_u = side_signum*np.array([Q_end[1],-Q_end[0]])
                norm_end_u /= np.linalg.norm(norm_end_u)
                point = _clear_of_joint(Q_edge(1), norm_end_u, Q_edge(1),
                                        Q_end_u, adj_vec_end_u, EPS)
                # It rests against both; collinear elements share the
                #   current element's normal.
                contacts = [(idx, norm_end_u)]
                if adj_idx < 0:
                    contacts.append((None, wall_dirs[-1 - adj_idx][1]))
                else:
                    n_adj = _joint_normal(Q_end_u, adj_vec_end_u)
                    if n_adj is not None:
                        contacts.append((adj_idx, n_adj))
                return point, contacts
            # An agent advancing along a wall leaves the element by the
            #   section "Only reached if we did not intersect adjacent
            #   element" below, and the domain pass clamps it to the wall if
            #   it ends past it.
            elif adj_idx >= 0:
                # Terminates for the same reason as the static slider: each
                #   transfer crosses a whole element. Verified to hold here too
                #   under boundary motion toward, away from and along the agent.
                # Repeat project_and_slide_moving on new segment.
                adj_intersect = (Q_edge(t_edge), t_edge, 
                                    adj_mesh_newstart[adj_vec_int_idx,0,:],
                                    adj_mesh_newstart[adj_vec_int_idx,1,:], adj_idx)
                # Supply new start/end pts based on new intersection point 
                #   and original trajectory
                newstartpt = adj_intersect[0] - t_edge*vec
                newendpt = adj_intersect[0] + (1-t_edge)*vec

                # for debugging
                # print(f'newstartpt = {list(newstartpt)}')
                # print(f'newendpt = {list(newendpt)}')
                return _project_and_slide_moving(newstartpt, newendpt, 
                                                adj_intersect, 
                                                mesh_start, mesh_end, 
                                                max_meshpt_dist, max_mov,
                                                prev_idx=idx, walls=walls)      

    ##########                                                  ##########
    #####   Only reached if we did not intersect adjacent element    #####
    ##########                                                  ##########
    # If the mesh element rotated out of the way of the agent's original 
    #   trajectory or we did not intersect an adjoining mesh element at the 
    #   edge of the previous one, continue on the original trajectory from 
    #   the time of separation. Recursively check for any more intersections
    #   in those cases.
    if rotated_past_bool:
        # add EPS for separation from element
        norm_out_u = side_signum*np.array([Qvec(t_rot)[1],-Qvec(t_rot)[0]])
        norm_out_u /= np.linalg.norm(norm_out_u)
        mesh_now = _geom.mesh_between(mesh_start, mesh_end, t_rot)
        newstartpt, start_contacts = _clear_of_mesh(proj_to_pt(t_rot),
                                                    norm_out_u, mesh_now,
                                                    idx, EPS, walls)
        # Same termination guard as the static slider: see the comment there.
        if not t_rot > 0: return newstartpt, start_contacts
        newendpt = newstartpt + (1-t_rot)*vec
        # for debugging
        # print(f'newstartpt = {list(newstartpt)}')
        # print(f'newendpt = {list(newendpt)}')
    elif went_past_el_bool:
        # Slid off the end and encountered nothing.
        newstartpt = Q_edge(t_edge) + EPS*norm_out_u
        # Same termination guard as the static slider: see the comment there.
        if not t_edge > 0: return newstartpt, [(idx, norm_out_u)]
        newendpt = newstartpt + (1-t_edge)*vec
        mesh_now = _geom.mesh_between(mesh_start, mesh_end, t_edge)
        # for debugging
        # print(f'newstartpt = {list(newstartpt)}')
        # print(f'newendpt = {list(newendpt)}')
    else:
        ######### Ended on mesh element ##########
        # get a normal to the final position of mesh element that points 
        #   back toward where the agent came from. perturb in that direction
        norm_out_u = side_signum*np.array([Q_end[1],-Q_end[0]])
        norm_out_u /= np.linalg.norm(norm_out_u)
        # clear of the joint at the nearer vertex, as in the static slider
        return _clear_of_mesh(slide_pt, norm_out_u, mesh_end, idx, EPS, walls)

    # recursion on prev. eligible mesh elements and treating t_rot or t_edge 
    #   as the start time. Only look for intersections with subset of full 
    #   eligible mesh.
    close_mesh_start, close_mesh_end, _ = \
        _get_eligible_moving_mesh_elements(newstartpt, newendpt, 
                                                    mesh_now, mesh_end, max_mov, 
                                                    max_meshpt_dist*2/3)
    intersection_n = _geom.seg_intersect_2D_multilinear_poly(newstartpt, newendpt,
                            close_mesh_start[:,0,:], close_mesh_start[:,1,:],
                            close_mesh_end[:,0,:], close_mesh_end[:,1,:])
    if intersection_n is None:
        # Left the mesh: the agent rests against nothing.
        return newendpt, []
    else:
        # Get idx in intersection_n to match full mesh instead of close_mesh
        elem = close_mesh_start[intersection_n[4]]
        idx_n = np.argwhere((elem == mesh_now).all(axis=(1,2)))[0,0]
        intersection_n = (*intersection_n[:-1], idx_n)
        return _project_and_slide_moving(newstartpt, newendpt,
                                         intersection_n, mesh_now,
                                         mesh_end, max_meshpt_dist,
                                         max_mov, walls=walls)


#############################################################################
#####          PARALLEL DISPATCH WORKERS FOR POOL.MAP                    #####
#############################################################################
# These module-level workers let Swarm.apply_boundary_conditions dispatch the
# per-agent IB collision check through a user-supplied worker pool. They take a
# single packed argument (so they work with the one-argument calling convention
# of pool.map / the builtin map) and are picklable by qualified name, which is
# required for process pools on spawn-based platforms. Shared per-timestep mesh
# data is bound in once via functools.partial (see make_ib_worker), keeping each
# per-agent argument tiny and avoiding re-pickling the mesh for every agent.


def _check_off_walls(check, startpt, endpt, walls, ib_collisions):
    '''Run check(startpt, endpt, mode), a call to apply_internal_static_BC or
    apply_internal_moving_BC with collision type mode, with a path lying
    exactly in a noflux wall checked a distance EPS inside it.

    A path lying in no wall of walls is checked as it is, with mode
    ib_collisions. Otherwise, for each wall (dim, coord, inward) in walls,
    the plane x[dim] = coord with inward, +1 or -1, the sign along dim of its
    inward normal, with startpt[dim] == endpt[dim] == coord, the path
    is shifted by inward*EPS along dim, where EPS = _boundary_eps(startpt,
    endpt), and checked with mode ib_collisions. The result is then:

    - with no contact, (endpt, None, None), endpt unshifted;
    - with a contact ending strictly inside each wall the path lies in, the
      shifted check's result, with the agent also resting against each of
      those walls whose coordinate the check left exactly at the shifted
      path's;
    - otherwise, the shifted path checked with sticky collisions, except
      that the agent rests against the element, not stuck to it, and also
      against each wall the path lies in.

    A wall the agent rests against is given in the contacts as index None
    with the wall's inward unit normal.

    Returns
    -------
    tuple (new_loc, contact, mesh_idx), as check returns it
    '''
    # A mesh vertex meant to touch a noflux wall lies exactly on it (see
    #   Environment._check_ibmesh_in_domain), so a path in the wall's plane
    #   runs along the line or plane of an element's edge there. The
    #   intersection routines are degenerate for such a path; EPS inside the
    #   wall it crosses the element's interior instead.
    D = len(startpt)
    inward = np.zeros(D)
    for dim, coord, sign in walls:
        if startpt[dim] == coord and endpt[dim] == coord:
            inward[dim] = sign
    if not inward.any():
        return check(startpt, endpt, ib_collisions)
    on = np.nonzero(inward)[0]
    off = inward*_boundary_eps(startpt, endpt)
    p0, p1 = startpt + off, endpt + off
    new_loc, contact, mesh_idx = check(p0, p1, ib_collisions)
    if contact is None:
        return endpt, None, None
    if all(inward[d]*(new_loc[d] - startpt[d]) > 0 for d in on):
        # An agent the check carried only across the wall's plane, as along
        #   an element standing on it, still rests against the wall; the
        #   shift is all that separates them.
        resting = [d for d in on if new_loc[d] == p0[d]]
        stuck = contact[1]
    else:
        # A 3D slide reaching an element's edge that lies in the wall runs
        #   off the element there, into the wall and past the element. The
        #   element and the wall meet along that edge, enclosing the agent
        #   between them, so it stops at the element and rests against both.
        #   The 2D sliders stop in the corner where an element ends on a wall
        #   (see _wall_directions), inside the wall.
        new_loc, contact, mesh_idx = check(p0, p1, 'sticky')
        resting = on
        stuck = False
    walls_on = []
    for d in resting:
        n = np.zeros(D)
        n[d] = inward[d]
        walls_on.append((None, n))
    return new_loc, (contact[0] + walls_on, stuck), mesh_idx


def _ib_worker_static(arg, mesh, max_meshpt_dist, ib_collisions, walls=()):
    '''Per-agent static-mesh IB collision worker for pool.map.

    A path lying exactly in a noflux wall is checked EPS inside it (see
    _check_off_walls).

    Parameters
    ----------
    arg : tuple (idx, startpt, endpt)
        idx is the agent index; startpt/endpt are length-D ndarrays.
    mesh : ndarray
        static immersed boundary mesh (Nx2x2 or Nx3x3)
    max_meshpt_dist : float
    ib_collisions : {'sliding', 'sticky'}
    walls : tuple of (dim, coord, inward) tuples, optional
        the domain's noflux walls: each is the plane x[dim] = coord, and
        inward, +1 or -1, is the sign along dim of its inward normal

    Returns
    -------
    tuple (idx, (new_loc, contact, mesh_idx))
        idx is echoed back so results can be applied independent of ordering.
    '''
    idx, startpt, endpt = arg
    def check(p0, p1, mode):
        return apply_internal_static_BC(p0, p1, mesh, max_meshpt_dist,
                                        ib_collisions=mode, walls=walls)
    return idx, _check_off_walls(check, startpt, endpt, walls, ib_collisions)


def _ib_worker_moving(arg, start_mesh, end_mesh, max_meshpt_dist, max_mov,
                      ib_collisions, walls=()):
    '''Per-agent moving-mesh IB collision worker for pool.map.

    A path lying exactly in a noflux wall is checked EPS inside it (see
    _check_off_walls).

    Parameters
    ----------
    arg : tuple (idx, startpt, endpt)
        idx is the agent index; startpt/endpt are length-D ndarrays.
    start_mesh, end_mesh : ndarray
        immersed boundary mesh interpolated at the start and end of the step.
    max_meshpt_dist : float
    max_mov : float
        maximum distance any mesh vertex moved during the step.
    ib_collisions : {'sliding', 'sticky'}
    walls : tuple of (dim, coord, inward) tuples, optional
        the domain's noflux walls: each is the plane x[dim] = coord, and
        inward, +1 or -1, is the sign along dim of its inward normal

    Returns
    -------
    tuple (idx, (new_loc, contact, mesh_idx))
    '''
    idx, startpt, endpt = arg
    def check(p0, p1, mode):
        return apply_internal_moving_BC(p0, p1, start_mesh, end_mesh,
                                        max_meshpt_dist, max_mov,
                                        ib_collisions=mode, walls=walls)
    return idx, _check_off_walls(check, startpt, endpt, walls, ib_collisions)


def make_ib_worker(shared):
    '''Bind per-timestep shared mesh data into a one-argument callable for map().

    Parameters
    ----------
    shared : tuple
        Output of Swarm._precompute_ib_shared. shared[0] is a tag, either
        'static' -> ('static', mesh, max_meshpt_dist, ib_collisions, walls) or
        'moving' -> ('moving', start_mesh, end_mesh, max_meshpt_dist, max_mov,
        ib_collisions, walls), where walls lists the domain's noflux walls as
        (dim, coord, inward) tuples: each is the plane x[dim] = coord, and
        inward, +1 or -1, is the sign along dim of its inward normal.

    Returns
    -------
    callable
        A functools.partial taking a single (idx, startpt, endpt) argument and
        returning (idx, (new_loc, contact, mesh_idx)). Picklable for process pools
        because it wraps a module-level function with picklable bound arguments.
    '''
    tag = shared[0]
    if tag == 'static':
        _, mesh, max_meshpt_dist, ib_collisions, walls = shared
        return functools.partial(_ib_worker_static, mesh=mesh,
                                 max_meshpt_dist=max_meshpt_dist,
                                 ib_collisions=ib_collisions, walls=walls)
    elif tag == 'moving':
        (_, start_mesh, end_mesh, max_meshpt_dist, max_mov, ib_collisions,
         walls) = shared
        return functools.partial(_ib_worker_moving, start_mesh=start_mesh,
                                 end_mesh=end_mesh,
                                 max_meshpt_dist=max_meshpt_dist,
                                 max_mov=max_mov, ib_collisions=ib_collisions,
                                 walls=walls)
    raise ValueError("Unknown IB shared-data tag: {}".format(tag))
