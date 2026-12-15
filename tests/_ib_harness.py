'''Shared, deterministic immersed-boundary test harness.

Two roles:

1. Full-simulation scenarios (run_static / run_moving / SCENARIOS) that drive a
   small Swarm through a static or moving wall and return the full trajectory.
   These are consumed by test_parallel_ib.py to prove serial == threads ==
   processes and that the no-penetration invariant holds. Determinism: agent
   stochasticity comes only from Swarm.rndState, seeded here; the collision code
   itself draws no random numbers, so a fixed seed makes trajectories reproducible
   regardless of whether per-agent IB work runs serially or through a worker pool.

2. Single-trajectory primitives (mesh builders + geometry assertions) used by the
   test_collisions_static.py / test_collisions_moving.py unit tests, which call
   planktos._ibc.apply_internal_static_BC / apply_internal_moving_BC directly --
   no Environment, Swarm, flow, or RNG -- so the post-collision position is an
   exact, fast function of geometry alone.

The collision back-off is small (~1e-5): a stopped agent is placed just *inside*
the boundary it struck, never past it. POS_ATOL below is the position tolerance
used by the unit tests, chosen comfortably larger than that back-off.
'''

import numpy as np
from scipy.integrate import cumulative_trapezoid
import planktos
from planktos import _geom, _ibc


# Position tolerance for asserting exact post-collision locations. Larger than the
# code's ~1e-5 epsilon back-off, small enough to pin a real answer.
POS_ATOL = 1e-4


# --------------------------- mesh builders (2D) ----------------------------
# A 2D static mesh is an (M, 2, 2) array: M line segments, each [[x0,y0],[x1,y1]].

def wall_segments(M, x, y_lo=0.0, y_hi=10.0):
    '''A vertical wall at the given x, split into M line-segment elements.'''
    ys = np.linspace(y_lo, y_hi, M + 1)
    mesh = np.zeros((M, 2, 2))
    mesh[:, 0, 0] = x; mesh[:, 0, 1] = ys[:-1]
    mesh[:, 1, 0] = x; mesh[:, 1, 1] = ys[1:]
    return mesh


def horizontal_wall(M, y, x_lo=0.0, x_hi=10.0):
    '''A horizontal wall at the given y, split into M line-segment elements.'''
    xs = np.linspace(x_lo, x_hi, M + 1)
    mesh = np.zeros((M, 2, 2))
    mesh[:, 0, 0] = xs[:-1]; mesh[:, 0, 1] = y
    mesh[:, 1, 0] = xs[1:];  mesh[:, 1, 1] = y
    return mesh


def segment(Q0, Q1):
    '''A single 2D segment as a (1, 2, 2) mesh.'''
    return np.array([[Q0, Q1]], dtype=float)


def polyline(points):
    '''Connect a sequence of points into a chain of segments: (len-1, 2, 2).
    Use to build convex (e.g. L-shape) and concave (e.g. V) multi-element joints.'''
    pts = np.asarray(points, dtype=float)
    return np.stack([pts[:-1], pts[1:]], axis=1)


def star_2D(hub, tips):
    '''Segments radiating from a single hub point to each tip: (len(tips),2,2).

    Builds vertices of degree > 2, which every chain-shaped builder above is
    incapable of producing. The number of elements adjacent to a slide that runs
    off the hub is what exercises the multi-element branch of the slide code.
    '''
    hub = np.asarray(hub, dtype=float)
    return np.stack([np.stack([hub, np.asarray(t, dtype=float)]) for t in tips])


def closed_polygon(points):
    '''Closed chain of segments through points and back to the first: (N,2,2).'''
    pts = np.asarray(points, dtype=float)
    return polyline(np.vstack([pts, pts[:1]]))


def extruded_polygon(points, lo=0.0, hi=1.0, axis=2):
    '''Straight extrusion of a closed polygon from lo to hi along `axis`, as an
    STL exporter writes one: each wall a rectangle split into two triangles,
    each cap a fan. (4*len(points) - 4, 3, 3).'''
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    def lift(p, h):
        return np.insert(p, axis, h)
    tris = []
    for i in range(n):
        p, q = pts[i], pts[(i + 1) % n]
        tris.append([lift(p, lo), lift(q, lo), lift(q, hi)])
        tris.append([lift(p, lo), lift(q, hi), lift(p, hi)])
    for h in (lo, hi):
        for i in range(1, n - 1):
            tris.append([lift(pts[0], h), lift(pts[i], h), lift(pts[i + 1], h)])
    return np.array(tris)


def book_3D(e0, e1, tips):
    '''Triangles all sharing the edge e0->e1, one per tip: (len(tips),3,3).

    The 3D analogue of star_2D: a non-manifold edge. A closed surface shares each
    edge between exactly two triangles, so no manifold mesh can produce this.
    '''
    e0 = np.asarray(e0, dtype=float); e1 = np.asarray(e1, dtype=float)
    return np.stack([np.stack([e0, e1, np.asarray(t, dtype=float)]) for t in tips])


def max_meshpt_dist(mesh):
    '''Longest edge of any element. Vertex-count agnostic: for 2D segments
    (M,2,2) this is |v0-v1|; for 3D triangles (M,3,3) it is the longest of the
    three edges (matching read_stl_mesh). Accepts a leading time axis too.'''
    m = np.asarray(mesh, dtype=float)
    nv = m.shape[-2]
    return max(float(np.linalg.norm(m[..., i, :] - m[..., j, :], axis=-1).max())
               for i in range(nv) for j in range(i + 1, nv))


# --------------------------- 3D triangle helpers ---------------------------
# A 3D static mesh is an (M, 3, 3) array: M triangles, each [[P0],[P1],[P2]].

def triangle(P0, P1, P2):
    '''A single triangle as a (1, 3, 3) mesh.'''
    return np.array([[P0, P1, P2]], dtype=float)


def tri_unit_normal(P0, P1, P2):
    '''Unit normal of the triangle (right-hand rule on P0->P1->P2).'''
    n = np.cross(np.asarray(P1, float) - P0, np.asarray(P2, float) - P1)
    return n / np.linalg.norm(n)


def signed_dist_to_plane(P, P0, n):
    '''Signed distance from P to the plane through P0 with unit normal n.'''
    return float(np.dot(np.asarray(P, float) - P0, n))


def assert_not_penetrated_3D(start, end, P0, P1, P2, atol=POS_ATOL):
    '''Given a trajectory that started off the plane of triangle (P0,P1,P2),
    assert the end point did not cross to the far side of that plane (it may sit
    on it within atol). Use for full-span faces the agent cannot go around.'''
    n = tri_unit_normal(P0, P1, P2)
    s0 = signed_dist_to_plane(start, P0, n)
    s1 = signed_dist_to_plane(end, P0, n)
    assert abs(s0) > atol, "start point lies on the plane; pick a start off it"
    assert np.sign(s1) == np.sign(s0) or abs(s1) <= atol, (
        f"penetration: start side {s0:.2e}, end side {s1:.2e}")


def pivoting_segment(center, length, theta_start, theta_end):
    '''A single segment of the given length, centered on `center`, turning from
    theta_start to theta_end across the step. Returns (start_mesh, end_mesh),
    each a (1,2,2) mesh.

    Pivoting about a point *interior* to the element is what makes its two halves
    sweep in opposite directions: one rises toward an agent on a given side while
    the other drops away from it. That is what lets an agent make contact at all
    and only then have the boundary recede out from under it. An element pivoting
    about one of its endpoints sweeps the same way along its whole length, so an
    agent it is receding from never touches it in the first place -- which is why
    the rotation-away branch of the moving slider went unreached for so long.

    Note that the collision code interpolates the mesh *linearly* between the two
    snapshots, so the element does not trace a true rotation in between: it also
    contracts to a chord and re-extends. That is inherent to the moving-mesh
    model. The turning is what can reverse an agent's motion along the element,
    relative to either end, partway through a step.
    '''
    center = np.asarray(center, dtype=float)
    half = length/2

    def ends(theta):
        offset = np.array([np.cos(theta), np.sin(theta)])*half
        return np.array([[center - offset, center + offset]])

    return ends(theta_start), ends(theta_end)


# ----------------------- geometry assertion helpers ------------------------

def signed_perp_dist_2D(P, Q0, Q1):
    '''Signed perpendicular distance from point P to the infinite line through
    Q0->Q1. Sign indicates side (left of the directed line is positive).'''
    Q0 = np.asarray(Q0, float); Q1 = np.asarray(Q1, float); P = np.asarray(P, float)
    d = Q1 - Q0
    r = P - Q0
    # 2D scalar cross product, written out rather than via np.cross: numpy
    # removed support for 2-vectors in np.cross in 2.5 (deprecated since 1.x).
    return (d[0]*r[1] - d[1]*r[0]) / np.linalg.norm(d)


def assert_not_penetrated_2D(start, end, Q0, Q1, atol=POS_ATOL):
    '''Given a trajectory that started strictly on one side of the infinite line
    through Q0->Q1, assert the end point did not pass to the far side (it may sit
    on the line within atol). This is the no-penetration invariant for a single
    full-span boundary the agent could not go around.'''
    s0 = signed_perp_dist_2D(start, Q0, Q1)
    s1 = signed_perp_dist_2D(end, Q0, Q1)
    assert abs(s0) > atol, "start point is on the boundary; pick a start off it"
    # end must remain on the start side, give-or-take the on-line tolerance
    assert np.sign(s1) == np.sign(s0) or abs(s1) <= atol, (
        f"penetration: start side dist {s0:.2e}, end side dist {s1:.2e}")


# ------------- implementation-independent invariant assertions -------------
# These hold for ANY correct collision policy, so they can be asserted on
# geometries whose exact resolved position has not been specified.

def assert_finite(pt, label='result'):
    '''The resolved position must be a real point. NaN/inf means an agent has
    silently left the simulation rather than been placed somewhere.'''
    arr = np.asarray(pt, dtype=float)
    assert np.all(np.isfinite(arr)), f"{label} is not finite: {arr}"


def assert_acceleration_is_velocity_change(swrm, v_prev, dt):
    '''After a step of length dt, swrm.accelerations must equal
    (swrm.velocities - v_prev)/dt for every live agent, where v_prev is a copy
    of swrm.velocities taken before the step; an agent masked in positions
    must be masked in velocities and accelerations too.'''
    gone = np.ma.getmaskarray(swrm.positions)
    assert np.array_equal(np.ma.getmaskarray(swrm.velocities), gone)
    assert np.array_equal(np.ma.getmaskarray(swrm.accelerations), gone)
    live = ~gone[:, 0]
    v = np.ma.getdata(swrm.velocities)[live]
    a = np.ma.getdata(swrm.accelerations)[live]
    expected = (v - np.ma.getdata(v_prev)[live])/dt
    assert np.allclose(a, expected, rtol=1e-12, atol=1e-12), (
        f"accelerations differ from (v - v_prev)/dt by up to "
        f"{np.abs(a - expected).max():.3g}")


def assert_displacement_bounded(start, end, newend, rtol=1e-6, atol=POS_ATOL):
    '''Frictionless sliding projects the movement onto the boundary, so the
    resolved displacement can never exceed the attempted one. A result that
    travels further than the agent tried to means energy was added.'''
    start = np.asarray(start, float); end = np.asarray(end, float)
    attempted = np.linalg.norm(end - start)
    resolved = np.linalg.norm(np.asarray(newend, float) - start)
    assert resolved <= attempted*(1 + rtol) + atol, (
        f"resolved displacement {resolved:.6g} exceeds attempted {attempted:.6g}")


def assert_displacement_bounded_moving(start, end, newend, start_mesh, end_mesh,
                                       rtol=1e-6, atol=POS_ATOL):
    '''Moving-boundary counterpart of assert_displacement_bounded.

    A moving boundary does work on an agent -- it can push or carry it -- so the
    resolved displacement may legitimately exceed the attempted one. What it
    cannot exceed is the attempted movement plus how far the boundary itself
    travelled during the step.
    '''
    start = np.asarray(start, float); end = np.asarray(end, float)
    max_mov = float(np.linalg.norm(np.asarray(end_mesh, float) -
                                   np.asarray(start_mesh, float), axis=-1).max())
    attempted = np.linalg.norm(end - start)
    resolved = np.linalg.norm(np.asarray(newend, float) - start)
    assert resolved <= (attempted + max_mov)*(1 + rtol) + atol, (
        f"resolved displacement {resolved:.6g} exceeds attempted {attempted:.6g} "
        f"plus boundary travel {max_mov:.6g}")


def point_inside_polygon(P, poly_pts, tol=0.0):
    '''Ray-cast containment test for a simple closed polygon given as its
    vertices in order. Written out rather than pulled from matplotlib so the
    assertion has no rendering dependency.'''
    P = np.asarray(P, dtype=float)
    pts = np.asarray(poly_pts, dtype=float)
    inside = False
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        if (y0 > P[1]) != (y1 > P[1]):
            x_cross = x0 + (P[1] - y0)*(x1 - x0)/(y1 - y0)
            if P[0] < x_cross:
                inside = not inside
    return inside


def assert_outside_polygon(P, poly_pts, label='result'):
    '''The no-penetration invariant in the form that survives any sliding
    policy: an agent that started outside a closed obstacle must end outside it,
    wherever along the boundary it was placed.'''
    assert not point_inside_polygon(P, poly_pts), (
        f"{label} {np.asarray(P)} ended up INSIDE the closed obstacle")


def rigid_2D(theta, offset=(0.0, 0.0)):
    '''Return a function applying a rotation by theta then a translation to the
    last axis of any array of 2D points.'''
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    off = np.asarray(offset, dtype=float)

    def apply(pts):
        return np.asarray(pts, dtype=float) @ R.T + off
    return apply


def call_static(start, end, mesh, ib_collisions='sliding'):
    '''Thin wrapper: call apply_internal_static_BC with max_meshpt_dist derived
    from the mesh. Returns (newend, dx, idx).'''
    return _ibc.apply_internal_static_BC(
        np.asarray(start, float), np.asarray(end, float),
        np.asarray(mesh, float), max_meshpt_dist(mesh),
        ib_collisions=ib_collisions)


def call_moving(start, end, start_mesh, end_mesh, ib_collisions='sliding'):
    '''Thin wrapper: call apply_internal_moving_BC with max_meshpt_dist and
    max_mov derived from the two mesh slices. Returns (newend, dx, idx).'''
    start_mesh = np.asarray(start_mesh, float)
    end_mesh = np.asarray(end_mesh, float)
    mmd = max(max_meshpt_dist(start_mesh), max_meshpt_dist(end_mesh))
    max_mov = float(np.linalg.norm(end_mesh - start_mesh, axis=-1).max())
    return _ibc.apply_internal_moving_BC(
        np.asarray(start, float), np.asarray(end, float),
        start_mesh, end_mesh, mmd, max_mov, ib_collisions=ib_collisions)


def moving_slide_model(start, end, start_mesh, end_mesh, n=400001, tol=1e-12):
    '''Model answer for a frictionless slide on a single moving element, computed
    independently of _ibc: a dense quadrature of the agent's signed distance
    along the element, sigma, which obeys
        dsigma/dt = Qvec(t).(vec - dQ0/dt)/|Qvec(t)|.
    The agent is released at the first time it is off either end (sigma < 0 or
    sigma > |Qvec|) or the element moves away faster than the agent presses into
    it, by more than tol, and then flies the rest of vec freely. tol absorbs the
    roundoff of a contact exactly at a vertex. Re-contact after the release is
    not modelled; choose cases where none happens.

    The contact itself comes from _geom.seg_intersect_2D_multilinear_poly.
    Returns a dict: 'released' (bool); when released, also 't_exit', 'why'
    ('end' or 'rotate'), 'final', the model end point, and 'transient', whether
    the agent would be back over the element by the end of the step had it
    stayed in contact. The crossing time is
    refined linearly between grid points, so 'final' is accurate to well under
    1e-6 for unit-scale geometry.
    '''
    start = np.asarray(start, float); end = np.asarray(end, float)
    sm = np.asarray(start_mesh, float); em = np.asarray(end_mesh, float)
    x, t_I, Q0, Q1 = _geom.seg_intersect_2D_multilinear_poly(
        start, end, sm[:, 0], sm[:, 1], em[:, 0], em[:, 1])[:4]
    vec = end - start
    Q_tI = Q1 - Q0; Q_end = em[0, 1] - em[0, 0]
    Q0_d = (em[0, 0] - Q0)/(1 - t_I); Qvec_d = (Q_end - Q_tI)/(1 - t_I)
    ts = np.linspace(t_I, 1, n)
    Qs = ((1 - ts)[:, None]*Q_tI + (ts - t_I)[:, None]*Q_end)/(1 - t_I)
    L = np.linalg.norm(Qs, axis=1)
    sigma = np.dot(x - Q0, Q_tI)/np.linalg.norm(Q_tI) + cumulative_trapezoid(
        Qs @ (vec - Q0_d)/L, ts, initial=0)
    s = sigma/L
    # Unit normal into the element from the agent's side, from where the agent
    # was relative to the element at the start of the step.
    nrm = np.c_[Qs[:, 1], -Qs[:, 0]]/L[:, None]
    q0_start = sm[0, 0] + s[0]*(sm[0, 1] - sm[0, 0])
    n_in = -np.sign(np.dot(start - q0_start, nrm[0]))*nrm
    press = np.einsum('ij,ij->i', vec - (Q0_d + s[:, None]*Qvec_d), n_in)
    g = np.maximum.reduce([-sigma, sigma - L, -press])  # > 0 once released
    if not (g > tol).any():
        return dict(released=False)
    k = int(np.argmax(g > tol))
    t_exit = ts[0] if k == 0 else ts[k-1] + (ts[k] - ts[k-1])*g[k-1]/(g[k-1] - g[k])
    why = 'rotate' if press[k] < 0 and 0 <= sigma[k] <= L[k] else 'end'
    p = (t_exit - t_I)/(1 - t_I)
    Q0_e = Q0 + Q0_d*(t_exit - t_I); Q_e = (1 - p)*Q_tI + p*Q_end
    s_e = np.clip(s[k-1] + (s[k] - s[k-1])*(t_exit - ts[k-1])/(ts[k] - ts[k-1])
                  if k > 0 else s[0], 0, 1)
    return dict(released=True, t_exit=t_exit, why=why,
                final=Q0_e + s_e*Q_e + (1 - t_exit)*vec,
                transient=bool(0 <= sigma[-1] <= L[-1]))


# ----- scenario parameters (changing these invalidates a saved baseline) -----

STATIC = dict(N=40, M=20, K=25, seed=54321, ic_seed=12345,
              mu=(2.0, 0.0), cov=0.01, dt=0.1, ib='sliding',
              x_lo=3.0, x_hi=4.8, wall_x=5.0)

MOVING = dict(N=40, M=20, K=25, T=6, seed=54321, ic_seed=12345,
              mu=(2.0, 0.0), cov=0.01, dt=0.1, ib='sliding',
              x_lo=3.0, x_hi=4.2, wall_x0=4.5, wall_x1=5.5)


# Back-compat alias for the full-simulation scenarios below.
_wall_segments = wall_segments


def _initial_conditions(N, ic_seed, x_lo, x_hi, y_lo=0.5, y_hi=9.5):
    rng = np.random.default_rng(ic_seed)
    ICs = np.zeros((N, 2))
    ICs[:, 0] = rng.uniform(x_lo, x_hi, N)
    ICs[:, 1] = rng.uniform(y_lo, y_hi, N)
    return ICs


def _trajectory(pos_history, vel_history, ib_history):
    '''Stack histories into plain ndarrays, masked entries -> NaN.'''
    pos = np.stack([np.ma.filled(p, np.nan) for p in pos_history])
    vel = np.stack([np.ma.filled(v, np.nan) for v in vel_history])
    ib = np.stack(ib_history)
    return dict(pos=pos, vel=vel, ib=ib)


def run_static(pool=None):
    '''Run the static-wall scenario. Returns dict of pos/vel/ib trajectories.'''
    cfg = STATIC
    envir = planktos.Environment(Lx=10, Ly=10, x_bndry='noflux', y_bndry='noflux')
    mesh = _wall_segments(cfg['M'], cfg['wall_x'])
    envir.ibmesh = mesh
    envir.max_meshpt_dist = float(
        np.linalg.norm(mesh[:, 0, :] - mesh[:, 1, :], axis=1).max())

    ICs = _initial_conditions(cfg['N'], cfg['ic_seed'], cfg['x_lo'], cfg['x_hi'])
    kw = {} if pool is None else {'pool': pool}
    swrm = planktos.Swarm(swarm_size=cfg['N'], envir=envir, init=ICs,
                          seed=cfg['seed'], **kw)
    swrm.shared_props['mu'] = np.array(cfg['mu'])
    swrm.shared_props['cov'] = np.eye(2) * cfg['cov']

    ib_history = []
    for _ in range(cfg['K']):
        swrm.move(cfg['dt'], ib_collisions=cfg['ib'], silent=True)
        ib_history.append(np.asarray(swrm.ib_collision_idx).copy())
    return _trajectory(swrm.full_pos_history, swrm.full_vel_history, ib_history)


def run_moving(pool=None):
    '''Run the moving-wall scenario. Returns dict of pos/vel/ib trajectories.'''
    cfg = MOVING
    envir = planktos.Environment(Lx=10, Ly=10, x_bndry='noflux', y_bndry='noflux')
    base = _wall_segments(cfg['M'], 0.0)  # x filled in per time below
    times = np.linspace(0.0, cfg['dt'] * cfg['K'], cfg['T'])
    xpos = np.linspace(cfg['wall_x0'], cfg['wall_x1'], cfg['T'])
    mesh = np.zeros((cfg['T'], cfg['M'], 2, 2))
    for ti in range(cfg['T']):
        mesh[ti] = base
        mesh[ti, :, 0, 0] = xpos[ti]
        mesh[ti, :, 1, 0] = xpos[ti]
    envir.ibmesh = mesh
    envir.ibmesh_times = times
    envir.max_meshpt_dist = float(
        np.linalg.norm(base[:, 0, :] - base[:, 1, :], axis=1).max())

    ICs = _initial_conditions(cfg['N'], cfg['ic_seed'], cfg['x_lo'], cfg['x_hi'])
    kw = {} if pool is None else {'pool': pool}
    swrm = planktos.Swarm(swarm_size=cfg['N'], envir=envir, init=ICs,
                          seed=cfg['seed'], **kw)
    swrm.shared_props['mu'] = np.array(cfg['mu'])
    swrm.shared_props['cov'] = np.eye(2) * cfg['cov']

    ib_history = []
    for _ in range(cfg['K']):
        swrm.move(cfg['dt'], ib_collisions=cfg['ib'], silent=True)
        ib_history.append(np.asarray(swrm.ib_collision_idx).copy())
    return _trajectory(swrm.full_pos_history, swrm.full_vel_history, ib_history)


# Map scenario name -> runner, for convenience in tests/generator.
SCENARIOS = {'static': run_static, 'moving': run_moving}


# ---- golden moving-boundary trajectory (deterministic; drift detector) -----
# A small, fully deterministic multi-step run through a translating wall, pinned
# as a baseline in test_collisions_moving.py. No RNG and no flow (agents advance
# by a fixed per-agent velocity), so the trajectory is reproducible to FP and any
# change is a genuine drift in the moving-collision code. The four agents cover:
#   0: catches the wall head-on and rides it,
#   1: catches the wall and slides tangentially (+y) along it,
#   2: trails the wall and never makes contact (control),
#   3: starts ahead of the wall and is swept/pushed by it from behind.
# Changing any value here invalidates the pinned baseline.

GOLDEN_MOVING = dict(
    M=20, n_steps=6, dt=1.0, wall_x0=5.0, wall_x1=8.0, y_lo=0.5, y_hi=9.5,
    init=[[4.0, 3.0], [4.0, 7.0], [2.0, 5.0], [6.0, 5.0]],
    drift=[[1.0, 0.0], [0.8, 0.4], [0.3, 0.0], [0.2, 0.0]],
)


class _ConstDriftSwarm(planktos.Swarm):
    '''Agents advance by a fixed per-agent velocity (self._drift) each step,
    ignoring flow and diffusion -- a deterministic driver for the golden lock.'''
    def apply_agent_model(self, dt):
        return self.positions + self._drift * dt


def golden_moving_wall_x(t):
    '''Analytic x-position of the translating golden wall at time t (linear in
    time between the two snapshots).'''
    c = GOLDEN_MOVING
    frac = t / (c['n_steps'] * c['dt'])
    return c['wall_x0'] + (c['wall_x1'] - c['wall_x0']) * frac


def run_moving_golden(ib_collisions='sliding'):
    '''Deterministic multi-step trajectory of GOLDEN_MOVING['init'] agents
    interacting with a wall translating wall_x0 -> wall_x1. Returns the
    (n_steps+1, N, 2) trajectory (masked entries -> NaN).'''
    c = GOLDEN_MOVING
    envir = planktos.Environment(Lx=10, Ly=10, x_bndry='noflux', y_bndry='noflux',
                                 flow=[np.zeros((5, 5)), np.zeros((5, 5))])
    base = wall_segments(c['M'], 0.0, y_lo=c['y_lo'], y_hi=c['y_hi'])
    mesh = np.zeros((2, c['M'], 2, 2))
    for ti, xpos in enumerate((c['wall_x0'], c['wall_x1'])):
        mesh[ti] = base
        mesh[ti, :, 0, 0] = xpos
        mesh[ti, :, 1, 0] = xpos
    envir.ibmesh = mesh
    envir.ibmesh_times = np.array([0.0, c['n_steps'] * c['dt']])
    envir.max_meshpt_dist = max_meshpt_dist(base)

    swrm = _ConstDriftSwarm(swarm_size=len(c['init']), envir=envir,
                            init=np.array(c['init'], float), seed=1)
    swrm._drift = np.array(c['drift'], float)
    for _ in range(c['n_steps']):
        swrm.move(c['dt'], ib_collisions=ib_collisions, silent=True)
    return np.stack([np.ma.filled(p, np.nan) for p in swrm.full_pos_history])
