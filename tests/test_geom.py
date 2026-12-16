'''Unit tests for planktos._geom -- the pure geometry workhorses underneath all
agent-boundary interaction.

Every function here is deterministic and side-effect free, so the tests use exact,
analytically-known answers and reconstruct the intersection point from the
returned parameter to prove internal consistency. No Environment, Swarm, flow, or
RNG is involved.

Return conventions (verified against the code):
  seg_intersect_2D(P0,P1,Q0,Q1)            -> None or (x, s_I, Q0, Q1, idx)
  seg_intersect_3D_triangles(...)          -> None or (x, s_I, Q0, Q1, Q2, idx)
  seg_intersect_2D_multilinear_poly(...)   -> None or (x, t_I, Q0_t, Q1_t, idx)
  seg_intersect_2D(..., get_all=True)      -> lazy zip of the above tuples
where x is the intersection point, s_I in [0,1] is the fraction of P0->P1
traveled, and idx indexes the struck element (None for a single element).
'''

import numpy as np
import pytest

from planktos import _geom
import _ib_harness as H


# --------------------------------------------------------------------------- #
#                       2D segment-segment intersection                       #
# --------------------------------------------------------------------------- #

def _recon_2D(x, s_I, P0, P1):
    '''The returned point must equal P0 + s_I*(P1-P0).'''
    assert np.allclose(x, np.asarray(P0) + s_I * (np.asarray(P1) - np.asarray(P0)))


def test_2D_parallel_returns_none():
    P0 = np.array([0.0, 0.0]); P1 = np.array([0.0, 1.0])
    Q0 = np.array([1.0, 0.0]); Q1 = np.array([1.0, 0.5])      # parallel, offset
    assert _geom.seg_intersect_2D(P0, P1, Q0, Q1) is None


def test_2D_no_intersection_returns_none():
    P0 = np.array([0.0, 0.0]); P1 = np.array([0.0, 1.0])
    Q0 = np.array([1.0, 0.0]); Q1 = np.array([0.5, 0.5])      # misses
    assert _geom.seg_intersect_2D(P0, P1, Q0, Q1) is None


def test_2D_single_intersection_known_point():
    # Vertical P crosses a slanted Q at (1,2). P spans y in [0,5], so s_I = 2/5.
    P0 = np.array([1.0, 0.0]); P1 = np.array([1.0, 5.0])
    Q0 = np.array([0.0, 2.0]); Q1 = np.array([3.0, 2.0])
    x, s_I, q0, q1, idx = _geom.seg_intersect_2D(P0, P1, Q0, Q1)
    assert np.allclose(x, [1.0, 2.0])
    assert np.isclose(s_I, 2.0 / 5.0)
    _recon_2D(x, s_I, P0, P1)


def test_2D_first_of_many_is_closest_in_s():
    # Four candidate segments; the true hit closest along P (smallest s_I) wins.
    P0 = np.array([1.0, 0.0]); P1 = np.array([1.0, 5.0])
    Q0 = np.array([[0., 4.], [0., 1.], [0., 2.], [10., 10.]])
    Q1 = np.array([[5., 4.], [0.5, 2.], [3., 2.], [11., 11.]])
    x, s_I, q0, q1, idx = _geom.seg_intersect_2D(P0, P1, Q0, Q1)
    assert np.allclose(x, [1.0, 2.0])
    assert np.isclose(s_I, 2.0 / 5.0)
    assert idx == 2                          # the [0,2]-[3,2] segment
    assert np.allclose(q0, [0., 2.]) and np.allclose(q1, [3., 2.])


def test_2D_get_all_returns_every_hit():
    P0 = np.array([1.0, 0.0]); P1 = np.array([1.0, 5.0])
    Q0 = np.array([[0., 4.], [0., 1.], [0., 2.], [10., 10.]])
    Q1 = np.array([[5., 4.], [0.5, 2.], [3., 2.], [11., 11.]])
    allhits = list(_geom.seg_intersect_2D(P0, P1, Q0, Q1, get_all=True))
    hit_idx = sorted(h[4] for h in allhits)
    assert hit_idx == [0, 2]                 # both crossing segments, not the misses
    # the scalar (non-get_all) call must return the smallest-s_I member
    scalar = _geom.seg_intersect_2D(P0, P1, Q0, Q1)
    assert np.isclose(scalar[1], min(h[1] for h in allhits))


def test_2D_grazing_endpoint_hit():
    # P just reaches the endpoint of Q. Should register as a hit at that endpoint.
    P0 = np.array([0.0, 0.0]); P1 = np.array([2.0, 0.0])
    Q0 = np.array([1.0, 0.0]); Q1 = np.array([1.0, 3.0])
    res = _geom.seg_intersect_2D(P0, P1, Q0, Q1)
    assert res is not None
    assert np.allclose(res[0], [1.0, 0.0])
    assert np.isclose(res[1], 0.5)


# ---- 2D routine operating on coplanar points embedded in 3D (z held fixed) ---

def test_2D_in_3D_coplanar_cases():
    tri0 = np.array([1., 1., 1.]); tri1 = np.array([2., 1., 1.]); tri2 = np.array([1., 2., 1.])
    Q0 = np.array([tri0, tri1, tri2]); Q1 = np.array([tri1, tri2, tri0])
    # segment above the z=1 plane: no intersection with the in-plane edges
    assert _geom.seg_intersect_2D(np.array([1.1, 1.1, 1.]),
                                  np.array([1.2, 1.2, 1.]), Q0, Q1) is None
    # along an edge, reaching across it: intersection at the far vertex tri1
    res = _geom.seg_intersect_2D(np.array([1.1, 1., 1.]),
                                 np.array([2.1, 1., 1.]), Q0, Q1)
    assert res is not None and np.allclose(res[0], tri1)
    # off the edges, crossing the hypotenuse at (1.5,1.5,1)
    res = _geom.seg_intersect_2D(np.array([1.1, 1.1, 1.]),
                                 np.array([2.1, 2.1, 1.]), Q0, Q1)
    assert np.allclose(res[0], [1.5, 1.5, 1.0])


# --------------------------------------------------------------------------- #
#                     3D segment-triangle intersection                        #
# --------------------------------------------------------------------------- #

def test_3D_parallel_returns_none():
    # Segment in a plane parallel to the triangle (above and in-plane) -> None.
    tri0 = np.array([1., 1., 1.]); tri1 = np.array([2., 1., 1.]); tri2 = np.array([1., 2., 1.])
    assert _geom.seg_intersect_3D_triangles(np.array([0.5, 0.5, 2.]),
                                            np.array([2.5, 2.5, 2.]), tri0, tri1, tri2) is None
    assert _geom.seg_intersect_3D_triangles(np.array([0.5, 0.5, 1.]),
                                            np.array([2.5, 2.5, 1.]), tri0, tri1, tri2) is None


def test_3D_no_hit_returns_none():
    tri0 = np.array([1., 1., 1.]); tri1 = np.array([2., 1., 1.]); tri2 = np.array([1., 2., 1.])
    # crosses the plane but outside the triangle
    assert _geom.seg_intersect_3D_triangles(np.array([0.5, 0.5, 2.]),
                                            np.array([2.5, 2.5, 1.5]), tri0, tri1, tri2) is None


def test_3D_single_hit_known_point():
    P0 = np.array([0.5, 0.5, 0.5]); P1 = np.array([2.0, 2.0, 1.5])
    tri0 = np.array([1., 1., 1.]); tri1 = np.array([4., 1., 1.]); tri2 = np.array([1., 4., 1.])
    x, s_I, q0, q1, q2, idx = _geom.seg_intersect_3D_triangles(P0, P1, tri0, tri1, tri2)
    assert np.allclose(x, [1.25, 1.25, 1.0])
    assert np.isclose(s_I, 0.5)
    _recon_2D(x, s_I, P0, P1)                 # reconstruction works in 3D too
    assert np.allclose(q0, tri0) and np.allclose(q1, tri1) and np.allclose(q2, tri2)


def test_3D_first_of_many_triangles():
    P0 = np.array([0.5, 0.5, 0.5]); P1 = np.array([2.0, 2.0, 1.5])
    tri0 = np.array([[1., 1., 1.2], [2.5, 2.5, 20.], [1., 1., 1.],
                     [6., 1., 10.], [1., 1., 1.1]])
    tri1 = np.array([[4., 1., 1.2], [4., 1., 1.], [4., 1., 1.],
                     [4., 1., 1.], [4., 1., 1.1]])
    tri2 = np.array([[1., 4., 1.2], [1., 4., 1.], [1., 4., 1.],
                     [8., 1., 1.], [1., 4., 1.1]])
    x, s_I, q0, q1, q2, idx = _geom.seg_intersect_3D_triangles(P0, P1, tri0, tri1, tri2)
    assert np.allclose(x, [1.25, 1.25, 1.0])
    assert np.isclose(s_I, 0.5)
    assert idx == 2                            # the z=1 triangle hit at s_I=0.5


# --------------------------------------------------------------------------- #
#         2D moving-mesh intersection (multilinear polynomial in t)           #
# --------------------------------------------------------------------------- #
# A segment that translates/deforms linearly over the step: endpoints go
# Q0->Q2 and Q1->Q3 as t runs 0->1. Used by the moving-boundary collision code.

def test_multilinear_translating_wall_closed_form():
    # Wall at x=5 (t=0) translating to x=6 (t=1): v_wall = 1 in x.
    # Agent (4.8,5)->(6.3,5): v_agent = 1.5 in x, initial gap delta = 0.2.
    # Closed form catch time t* = delta/(v_agent - v_wall) = 0.2/0.5 = 0.4,
    # at x = 4.8 + 0.4*1.5 = 5.4.
    Q0 = np.array([5., 0.]); Q1 = np.array([5., 10.])
    Q2 = np.array([6., 0.]); Q3 = np.array([6., 10.])
    P0 = np.array([4.8, 5.]); P1 = np.array([6.3, 5.])
    x, t_I, q0t, q1t, idx = _geom.seg_intersect_2D_multilinear_poly(P0, P1, Q0, Q1, Q2, Q3)
    assert np.isclose(t_I, 0.4)
    assert np.allclose(x, [5.4, 5.0])
    # the interpolated segment at t_I is the wall at x = 5.4
    assert np.allclose(q0t, [5.4, 0.0]) and np.allclose(q1t, [5.4, 10.0])


def test_multilinear_wall_outruns_agent_returns_none():
    # Wall x=5 -> x=7 (v=2) outruns a slow agent (4.8,5)->(5.3,5) (v=0.5).
    Q0 = np.array([5., 0.]); Q1 = np.array([5., 10.])
    Q2 = np.array([7., 0.]); Q3 = np.array([7., 10.])
    P0 = np.array([4.8, 5.]); P1 = np.array([5.3, 5.])
    assert _geom.seg_intersect_2D_multilinear_poly(P0, P1, Q0, Q1, Q2, Q3) is None


def test_multilinear_degenerates_to_static():
    # No mesh motion (Q0==Q2, Q1==Q3): reduces to a static wall at x=5.
    # Agent (4.8,5)->(5.6,5): catch at x=5, t = (5-4.8)/(5.6-4.8) = 0.25.
    Q0 = np.array([5., 0.]); Q1 = np.array([5., 10.])
    P0 = np.array([4.8, 5.]); P1 = np.array([5.6, 5.])
    x, t_I, q0t, q1t, idx = _geom.seg_intersect_2D_multilinear_poly(
        P0, P1, Q0, Q1, Q0.copy(), Q1.copy())
    assert np.isclose(t_I, 0.25)
    assert np.allclose(x, [5.0, 5.0])


@pytest.mark.parametrize('branch', ['single', 'vectorized'])
def test_multilinear_hit_at_the_later_of_two_line_crossings(branch):
    # A segment pivoting about Q0 = (0, 0), its far end going (1, 1) -> (1, -1).
    #   The agent (-1.2, -0.48) -> (0.8, -0.48) crosses the turning line at
    #   t = 0.2, at x = -0.8, beyond the pivot end, and again at t = 0.9, at
    #   (0.6, -0.48), on the segment. Defect pinned: only the earlier crossing
    #   was tested, so the hit was missed.
    Q0 = np.array([0., 0.]); Q1 = np.array([1., 1.])
    Q2 = np.array([0., 0.]); Q3 = np.array([1., -1.])
    P0 = np.array([-1.2, -0.48]); P1 = np.array([0.8, -0.48])
    if branch == 'vectorized':
        # with a far-away element first, which no crossing reaches
        far = np.array([[50., 50.], [51., 50.]])
        Q0, Q1, Q2, Q3 = (np.stack([f, q]) for f, q in
                          zip([far[0], far[1], far[0], far[1]], [Q0, Q1, Q2, Q3]))
    x, t_I, q0t, q1t, idx = _geom.seg_intersect_2D_multilinear_poly(
        P0, P1, Q0, Q1, Q2, Q3)
    assert np.isclose(t_I, 0.9)
    assert np.allclose(x, [0.6, -0.48])
    assert np.allclose(q0t, [0.0, 0.0]) and np.allclose(q1t, [1.0, -0.8])
    assert idx == (1 if branch == 'vectorized' else None)


# ---- contacts within roundoff of the moving line ----------------------------
# The quadratic's coefficients were formed in absolute coordinates, where its
# constant term C, near zero for an agent within roundoff of the line, is a sum
# of products of size |P0|**2. Roundoff then put the root on either side of
# t = 0 (or of t = 1), and about half of these contacts were missed. Its roots
# came from the textbook formula, which rounds a small negative root to exactly
# 0 when |4AC| << B**2, giving a false contact at t = 0 for an agent just past a
# slowly turning line and moving away from it.

# Agent x positions over the wall. The offset keeps every contact off the
# wall's shared vertices, where which element is struck is itself roundoff.
_SWEEP_X = np.linspace(1.5, 2.95, 291) + 0.0013


def _turning_wall(turn):
    '''The ten-element wall y = 5 on [1, 9], shifted (0.4, 0) at the start of the
    step and (0.5, 0) at the end, where it has also turned to slope `turn`
    about x = 3. Returns (start_mesh, end_mesh) and the wall's height at x at
    the end of the step. turn = 0 slides the wall along itself, which makes the
    quadratic linear (A = 0).'''
    wall = H.horizontal_wall(10, 5.0, 1.0, 9.0)
    sm = wall + [0.4, 0.0]
    em = wall + [0.5, 0.0]
    em[..., 1] += turn*(em[..., 0] - 3.0)
    return sm, em, (lambda x: 5.0 + turn*(x - 3.0))


def _multilinear_hits(P0, P1, sm, em, branch):
    '''Whether the agent's path hits the moving wall, through the vectorized
    branch (all elements at once) or the single-element branch (one at a time).'''
    if branch == 'vectorized':
        return _geom.seg_intersect_2D_multilinear_poly(
            P0, P1, sm[:, 0], sm[:, 1], em[:, 0], em[:, 1]) is not None
    return any(_geom.seg_intersect_2D_multilinear_poly(
                   P0, P1, sm[k, 0], sm[k, 1], em[k, 0], em[k, 1]) is not None
               for k in range(len(sm)))


@pytest.mark.parametrize('branch', ['single', 'vectorized'])
@pytest.mark.parametrize('turn', [0.0, 1e-2])
def test_multilinear_finds_a_contact_at_the_start_of_the_step(turn, branch):
    '''An agent starting one ulp below the moving line, and moving up through
    it, hits it at t ~ 0.'''
    sm, em, _ = _turning_wall(turn)
    missed = [x for x in _SWEEP_X
              if not _multilinear_hits(np.array([x, np.nextafter(5.0, 0)]),
                                       np.array([x + 0.02, 5.05]), sm, em,
                                       branch)]
    assert not missed, f'{len(missed)}/{len(_SWEEP_X)} missed, e.g. x = {missed[0]}'


@pytest.mark.parametrize('branch', ['single', 'vectorized'])
@pytest.mark.parametrize('turn', [0.0, 1e-2])
def test_multilinear_finds_a_contact_at_the_end_of_the_step(turn, branch):
    '''A step ending 1e-15 past the moving line hits it at t ~ 1.'''
    sm, em, height = _turning_wall(turn)
    missed = [x for x in _SWEEP_X
              if not _multilinear_hits(np.array([x, 4.95]),
                                       np.array([x + 0.02,
                                                 height(x + 0.02) + 1e-15]),
                                       sm, em, branch)]
    assert not missed, f'{len(missed)}/{len(_SWEEP_X)} missed, e.g. x = {missed[0]}'


@pytest.mark.parametrize('branch', ['single', 'vectorized'])
@pytest.mark.parametrize('turn', [0.0, 1e-2])
def test_multilinear_step_ending_just_short_of_the_line_misses(turn, branch):
    '''A step ending 1e-9 short of the moving line does not hit it.'''
    sm, em, height = _turning_wall(turn)
    hit = [x for x in _SWEEP_X
           if _multilinear_hits(np.array([x, 4.95]),
                                np.array([x + 0.02, height(x + 0.02) - 1e-9]),
                                sm, em, branch)]
    assert not hit, f'{len(hit)}/{len(_SWEEP_X)} false contacts, e.g. x = {hit[0]}'


@pytest.mark.parametrize('branch', ['single', 'vectorized'])
@pytest.mark.parametrize('gap', [1e-9, 1e-12])
def test_multilinear_agent_moving_away_from_a_slowly_turning_line_misses(gap,
                                                                         branch):
    '''An agent starting just past a slowly turning line, on either side, and
    moving away from it, does not hit it.'''
    sm, em, _ = _turning_wall(1e-9)
    hit = [(x, side) for x in _SWEEP_X for side in (1, -1)
           if _multilinear_hits(np.array([x, 5.0 + side*gap]),
                                np.array([x + 0.02, 5.0 + side*(gap + 0.05)]),
                                sm, em, branch)]
    assert not hit, f'{len(hit)}/{2*len(_SWEEP_X)} false contacts, e.g. {hit[0]}'


def test_stable_quadratic_roots():
    '''Both roots, accurate when |4AC| << B**2, as plain floats for scalar input
    and arrays for array input.'''
    # roots of 1e-12 t^2 + t - 1e-15: about -1e12 and 1e-15
    big, small = _geom._stable_quadratic_roots(1e-12, 1.0, -1e-15,
                                              1.0 + 4e-27)
    assert np.isclose(small, 1e-15, rtol=1e-12)
    assert np.isclose(big, -1e12, rtol=1e-12)
    assert not isinstance(small, np.ndarray) and not isinstance(big, np.ndarray)
    # double root at 0 (B = 0, desc = 0)
    assert _geom._stable_quadratic_roots(2.0, 0.0, 0.0, 0.0) == (0.0, 0.0)
    # arrays: (t - 1)(t - 2) and (t + 3)^2
    A = np.array([1.0, 1.0]); B = np.array([-3.0, 6.0]); C = np.array([2.0, 9.0])
    t1, t2 = _geom._stable_quadratic_roots(A, B, C, B**2 - 4*A*C)
    assert np.allclose(np.sort([t1, t2], axis=0), [[1.0, -3.0], [2.0, -3.0]])


# --------------------------------------------------------------------------- #
#                     closest-distance routines                               #
# --------------------------------------------------------------------------- #

def test_closest_dist_line_and_pts_is_segment_aware():
    # Segment along the x-axis from (0,0) to (10,0).
    start = np.array([0., 0.]); end = np.array([10., 0.])
    pts = np.array([[5., 0.],    # on the segment        -> 0
                    [5., 3.],    # perpendicular offset  -> 3
                    [-2., 0.],   # past the start cap     -> 2
                    [12., 0.],   # past the end cap       -> 2
                    [0., 4.]])   # off the start, in y    -> 4
    d = _geom.closest_dist_btwn_line_and_pts(start, end, pts)
    assert np.allclose(d, [0., 3., 2., 2., 4.])


def test_closest_dist_lines_and_pt():
    Q0 = np.array([[0., 0.], [0., 1.]])
    Q1 = np.array([[10., 0.], [10., 1.]])
    pt = np.array([5., 0.])
    assert np.allclose(_geom.closest_dist_btwn_lines_and_pt(Q0, Q1, pt), [0., 1.])


def test_closest_dist_lines_and_pt_mixed_zero_length():
    # A zero-length segment (the point (5,0)) mixed with a normal segment.
    # Regression for BUG-ZEROLEN-SEG (fixed): _geom previously did a
    # shape-mismatched `seg_lengths_2[~z_check] = seg_lengths_2` and raised
    # ValueError whenever some -- but not all -- segments were zero-length.
    # Distances to (5,5): point (5,0) -> 5; segment (0,1)-(10,1) -> 4.
    Q0 = np.array([[5., 0.], [0., 1.]])
    Q1 = np.array([[5., 0.], [10., 1.]])
    pt = np.array([5., 5.])
    assert np.allclose(_geom.closest_dist_btwn_lines_and_pt(Q0, Q1, pt), [5.0, 4.0])


def test_closest_dist_lines_and_pt_all_zero_length():
    # Every segment degenerate to a point: distances are point-to-point.
    Q0 = np.array([[1., 1.], [2., 2.]])
    d = _geom.closest_dist_btwn_lines_and_pt(Q0, Q0.copy(), np.array([1., 1.]))
    assert np.allclose(d, [0.0, np.sqrt(2)])


def test_closest_dist_two_lines_3D_skew():
    # Line A along x at z=0; line B along y at z=2 crossing x=5: gap is 2.
    a0 = np.array([0., 0., 0.]); a1 = np.array([10., 0., 0.])
    b0 = np.array([[5., -5., 2.]]); b1 = np.array([[5., 5., 2.]])
    assert np.allclose(_geom.closest_dist_btwn_two_lines(a0, a1, b0, b1), [2.])


def test_closest_dist_two_lines_intersecting_is_zero():
    a0 = np.array([0., 0., 0.]); a1 = np.array([10., 0., 0.])
    b0 = np.array([[5., -5., 0.]]); b1 = np.array([[5., 5., 0.]])   # crosses A at (5,0,0)
    assert np.allclose(_geom.closest_dist_btwn_two_lines(a0, a1, b0, b1), [0.])


# --------------------------------------------------------------------------- #
#                          point-to-plane distance                            #
# --------------------------------------------------------------------------- #

def test_dist_point_to_plane_known_values():
    Q0 = np.array([0., 0., 0.]); n = np.array([0., 0., 1.])
    assert np.isclose(_geom.dist_point_to_plane(np.array([0., 0., 3.]), n, Q0), 3.0)
    assert np.isclose(_geom.dist_point_to_plane(np.array([7., -4., 3.]), n, Q0), 3.0)
    # unsigned: below the plane gives the same magnitude, and |normal| is divided out
    assert np.isclose(_geom.dist_point_to_plane(np.array([0., 0., -3.]),
                                                np.array([0., 0., 2.]), Q0), 3.0)


def test_dist_point_to_plane_on_plane_is_zero():
    Q0 = np.array([1., 2., 3.]); n = np.array([0., 1., 0.])
    assert np.isclose(_geom.dist_point_to_plane(np.array([9., 2., -4.]), n, Q0), 0.0)


# --------------------------------------------------------------------------- #
#                 flattening a straight extrusion to its outline              #
# --------------------------------------------------------------------------- #
# The outline must come back *exactly*, not approximately: flattening copies
# coordinates rather than computing them, and the collision code finds a joint
# between two segments by the endpoint they share.

SQUARE = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (0.0, 1.0)]
# A sloped side and coordinates that are not round in binary.
TRIANGLE = [(0.1, 0.2), (1.3, 0.2), (0.1, 0.7)]


def _edges(segs):
    '''The outline as a set of undirected edges, compared exactly.'''
    return {frozenset(map(tuple, seg)) for seg in np.asarray(segs)}


@pytest.mark.parametrize('poly', [SQUARE, TRIANGLE])
def test_flatten_recovers_the_extruded_outline_exactly(poly):
    tris = H.extruded_polygon(poly, 0.25, 0.75)
    segs = _geom.flatten_extruded_mesh(tris)
    assert segs.shape == (len(poly), 2, 2)
    assert _edges(segs) == _edges(H.closed_polygon(poly))


@pytest.mark.parametrize('axis', [0, 1, 2])
def test_flatten_drops_the_axis_it_is_given(axis):
    tris = H.extruded_polygon(TRIANGLE, -1.0, 3.0, axis=axis)
    segs = _geom.flatten_extruded_mesh(tris, axis=axis)
    assert _edges(segs) == _edges(H.closed_polygon(TRIANGLE))


def test_flatten_refuses_a_mesh_that_is_not_an_extrusion_along_the_axis():
    # A triangular prism along z is not one along x: its sloped wall is slanted
    # with respect to x.
    tris = H.extruded_polygon(TRIANGLE, 0.0, 1.0, axis=2)
    with pytest.raises(ValueError, match='not parallel to the x-axis'):
        _geom.flatten_extruded_mesh(tris, axis=0)


def test_flatten_refuses_slanted_walls():
    tet = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    tris = tet[[[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]]
    with pytest.raises(ValueError, match='not parallel to the z-axis'):
        _geom.flatten_extruded_mesh(tris)


def test_flatten_refuses_vertices_at_more_than_two_levels():
    stacked = np.concatenate((H.extruded_polygon(SQUARE, 0.0, 1.0),
                              H.extruded_polygon(SQUARE, 1.0, 2.0)))
    with pytest.raises(ValueError, match='3 distinct z-coordinates'):
        _geom.flatten_extruded_mesh(stacked)


def test_flatten_refuses_a_flat_sheet():
    sheet = np.array([[[0., 0, 0], [1, 0, 0], [0, 1, 0]]])
    with pytest.raises(ValueError, match='1 distinct z-coordinates'):
        _geom.flatten_extruded_mesh(sheet)


def test_max_edge_length_of_segments_and_triangles():
    assert _geom.max_edge_length(H.closed_polygon(SQUARE)) == 2.0
    tris = np.array([[[0., 0, 0], [3, 0, 0], [0, 4, 0]]])
    assert _geom.max_edge_length(tris) == 5.0
