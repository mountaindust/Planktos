'''No-penetration and known-answer tests for *3D* static immersed-boundary
collisions -- the triangle-mesh project-and-slide path in
planktos._ibc.apply_internal_static_BC / _project_and_slide_static.

3D cannot be checked visually, so these were derived by computing the correct
post-collision position independently (plane projection, edge crossing, dihedral
joints) and asserting both the exact answer where known and the no-penetration
invariant against the *finite* triangles. Built from in-memory triangle meshes
(M,3,3); no Environment, Swarm, flow, or RNG.

Two of these (coplanar tiled surface, gentle concave fold) are regressions for a
fixed bug: agents used to stick at a shared edge instead of sliding onto the
adjacent triangle, because the recursion re-detected the just-crossed edge. The
3D edge test now keys on whether the projected end overshot the triangle (like the
2D branch) rather than on where the agent currently sits.
'''

import sys
from pathlib import Path

import numpy as np
import pytest

from planktos import _ibc

sys.path.insert(0, str(Path(__file__).parent))
import _ib_harness as h
from _ib_harness import POS_ATOL

pytestmark = pytest.mark.filterwarnings('ignore:invalid value encountered in')


# --------------------------------------------------------------------------- #
#            single horizontal triangle (z=1): exact known answers            #
# --------------------------------------------------------------------------- #
# Big triangle so slides stay within it; agents approach from below (z<1).

@pytest.fixture
def htri():
    return h.triangle([0., 0., 1.], [10., 0., 1.], [0., 10., 1.])


@pytest.mark.parametrize('ib', ['sliding', 'sticky'])
def test_normal_hit_stops_at_plane(htri, ib):
    # Head-on in +z: no in-plane component, so both modes stop just below z=1.
    start = np.array([2., 2., 0.9]); end = np.array([2., 2., 1.3])
    newend, dx, idx = h.call_static(start, end, htri, ib)
    assert newend[2] <= 1.0 + 1e-9, "penetrated the triangle plane"
    assert np.allclose(newend, [2., 2., 1.0], atol=POS_ATOL)
    assert idx is not None


def test_oblique_slide_matches_plane_projection(htri):
    # (2,2,0.9)->(5,2,1.3): hits z=1 at (2.75,2,1); the +x part slides in-plane,
    # landing at (5,2,~1) -- exactly the projection of the travel onto the plane.
    start = np.array([2., 2., 0.9]); end = np.array([5., 2., 1.3])
    newend, dx, idx = h.call_static(start, end, htri, 'sliding')
    assert newend[2] <= 1.0 + 1e-9
    assert np.allclose(newend, [5., 2., 1.0], atol=POS_ATOL)


def test_oblique_sticky_stops_at_intersection(htri):
    start = np.array([2., 2., 0.9]); end = np.array([5., 2., 1.3])
    newend, dx, idx = h.call_static(start, end, htri, 'sticky')
    assert np.allclose(newend, [2.75, 2., 1.0], atol=POS_ATOL)


def test_no_collision_passes_through(htri):
    start = np.array([2., 2., 0.9]); end = np.array([2.5, 2., 0.95])
    newend, dx, idx = h.call_static(start, end, htri, 'sliding')
    assert idx is None and dx is None
    assert np.allclose(newend, end)


def test_grazing_hit_stays_outside(htri):
    # Nearly tangent: barely dips below z=1 while moving mostly in +x.
    start = np.array([1., 1., 0.999]); end = np.array([6., 1., 1.001])
    newend, dx, idx = h.call_static(start, end, htri, 'sliding')
    assert idx is not None
    assert newend[2] <= 1.0 + POS_ATOL, "grazing hit penetrated"


def test_slide_off_finite_edge(htri):
    # Small triangle: the slide reaches the hypotenuse and the agent rounds the
    # finite edge, continuing on its original trajectory beyond the triangle.
    tri = h.triangle([0., 0., 1.], [2., 0., 1.], [0., 2., 1.])
    start = np.array([0.5, 0.5, 0.9]); end = np.array([3., 0.5, 1.3])
    newend, dx, idx = h.call_static(start, end, tri, 'sliding')
    assert newend[0] + newend[1] > 2.0, "did not round the finite edge"
    assert newend[2] >= 1.0 - POS_ATOL                    # over (not through) the edge
    assert np.allclose(newend, [3.0, 0.5, 1.24], atol=POS_ATOL)


# --------------------------------------------------------------------------- #
#                       convex dihedral (ridge)                               #
# --------------------------------------------------------------------------- #

def test_convex_ridge_crests_without_penetrating():
    # Right face x+z=2 and left face z=2+x meet at the ridge edge x=0,z=2.
    # An agent above the right face moving left crests the ridge and ends above
    # the left face (within its extent) -- it does not drop through.
    A = [0., 0., 2.]; B = [0., 10., 2.]
    mesh = np.array([[A, B, [2., 5., 0.]],      # right face
                     [A, B, [-2., 5., 0.]]])    # left face
    start = np.array([1., 5., 1.5]); end = np.array([-1., 5., 1.5])
    newend, dx, idx = h.call_static(start, end, mesh, 'sliding')
    assert newend[0] < 0.0, "did not cross the ridge"
    assert -2.0 <= newend[0] <= 0.0                       # within the left face extent
    assert newend[2] - newend[0] >= 2.0 - POS_ATOL, "dropped below the left face"


# --------------------------------------------------------------------------- #
#                       concave joints                                        #
# --------------------------------------------------------------------------- #

def test_concave_right_angle_corner_stops_no_penetration():
    # Floor (z=0, +x) and wall (x=0, +z) meeting along the y-axis. An agent in the
    # open quadrant driven at the corner stops at the edge, on the near side of
    # BOTH faces (x>=0 and z>=0).
    floor = [[0., 0., 0.], [0., 10., 0.], [8., 0., 0.]]
    wall = [[0., 0., 0.], [0., 10., 0.], [0., 0., 8.]]
    mesh = np.array([floor, wall])
    start = np.array([4., 5., 3.]); end = np.array([-2., 5., -1.])
    newend, dx, idx = h.call_static(start, end, mesh, 'sliding')
    assert newend[0] >= -POS_ATOL, "penetrated the wall (x<0)"
    assert newend[2] >= -POS_ATOL, "penetrated the floor (z<0)"
    assert np.allclose(newend, [0., 5., 0.], atol=POS_ATOL)


@pytest.mark.parametrize('end', [np.array([-0.3, 5., -1.]),      # gentle drive
                                 np.array([-0.5, 5., -6.])])     # hard-driven overshoot
def test_acute_groove_no_penetration(end):
    # A sharp (~40deg) concave V. However hard the agent is driven into it, it
    # ends on the open side of both faces (no penetration of either).
    ang = np.deg2rad(20)
    A = np.array([0., 0., 0.]); B = np.array([0., 10., 0.])
    Lf = np.array([-np.sin(ang), 5., np.cos(ang)]) * 4
    Rf = np.array([np.sin(ang), 5., np.cos(ang)]) * 4
    left = np.array([A, B, Lf]); right = np.array([A, B, Rf])
    start = np.array([0.2, 5., 4.])
    newend, dx, idx = h.call_static(start, end, np.array([left, right]), 'sliding')
    h.assert_not_penetrated_3D(start, newend, A, B, Lf)
    h.assert_not_penetrated_3D(start, newend, A, B, Rf)


# --------------------------------------------------------------------------- #
#        slide onto the adjacent triangle (regression: BUG-3D-SLIDE-STICK)     #
# --------------------------------------------------------------------------- #

def test_coplanar_tiled_surface_slides_across_internal_edge():
    # A flat z=0 square tiled by two triangles along the diagonal. An agent that
    # pierces one triangle must glide across the internal edge into the other,
    # not stick at it. (Previously it stuck at (2,2,0).)
    t1 = [[0., 0., 0.], [4., 0., 0.], [4., 4., 0.]]   # lower-right
    t2 = [[0., 0., 0.], [4., 4., 0.], [0., 4., 0.]]   # upper-left
    start = np.array([3., 1., 0.3]); end = np.array([1., 3., -0.5])
    newend, dx, idx = h.call_static(start, end, np.array([t1, t2]), 'sliding')
    assert newend[2] >= -POS_ATOL, "penetrated the flat surface"
    assert newend[1] - newend[0] > 1.0, "stuck at the internal diagonal edge"
    assert np.allclose(newend[:2], [1.0, 3.0], atol=POS_ATOL)   # slid to slide_pt in t2


@pytest.mark.parametrize('roll', [0, 1, 2])
def test_slide_across_internal_edge_ignores_vertex_rotation(roll):
    '''Where a triangle's vertices start in its stored list is arbitrary -- a
    mesh file may list any of the three first -- so rotating them must not move
    the agent.

    It is worth checking because the slider identifies the edge an agent leaves
    by its position in the triangle (Q0Q1, Q1Q2 or Q2Q0) and takes a different
    branch for each. Rolling the vertices walks all three: the same physical
    edge is the first, second and third in turn. Rotation is used rather than an
    arbitrary permutation because it preserves the winding, and so the normal.

    Every other 3D case in the suite builds its triangles with the shared edge
    written first, which is why the middle branch went unreached.
    '''
    t1 = np.array([[0., 0., 0.], [4., 0., 0.], [4., 4., 0.]])   # lower-right
    t2 = np.array([[0., 0., 0.], [4., 4., 0.], [0., 4., 0.]])   # upper-left
    start = np.array([3., 1., 0.3]); end = np.array([1., 3., -0.5])

    mesh = np.array([np.roll(t1, roll, axis=0), t2])
    newend, dx, idx = h.call_static(start, end, mesh, 'sliding')

    assert newend[2] >= -POS_ATOL, "penetrated the flat surface"
    assert newend[1] - newend[0] > 1.0, "stuck at the internal diagonal edge"
    assert np.allclose(newend[:2], [1.0, 3.0], atol=POS_ATOL), \
        f"vertex rotation {roll} moved the agent to {newend}"


@pytest.mark.parametrize('slope', [0.05, 0.2, 0.5])
def test_gentle_concave_fold_slides_onto_neighbor(slope):
    # A gentle concave valley (faces z = slope*|x|). An agent sliding down one
    # face crosses the valley edge and continues up the other face, ending on (or
    # above) its surface -- it neither sticks at the edge nor drops through.
    A = [0., 0., 0.]; B = [0., 10., 0.]
    left = np.array([A, B, [-4., 5., 4. * slope]])
    right = np.array([A, B, [4., 5., 4. * slope]])
    start = np.array([-3., 5., 2.]); end = np.array([3., 5., -1.])
    newend, dx, idx = h.call_static(start, end, np.array([left, right]), 'sliding')
    assert newend[0] > 0.5, "stuck near the valley edge instead of sliding onto the far face"
    # on or above the (finite) right face surface z = slope*x: no penetration
    assert newend[2] >= slope * newend[0] - POS_ATOL, "dropped through the far face"


# --------------------------------------------------------------------------- #
#        backing off EPS clear of every face near a fold (issue #76)          #
# --------------------------------------------------------------------------- #
# The 3D counterpart of the 2D joint tests in test_collisions_static.py. An
# agent the slider leaves near a concave fold must end EPS from *both* faces'
# planes. Backing off along the struck face's normal alone (or by EPS along the
# mean of the two in-plane directions) left it under EPS from the neighbor, and
# on its solid side when the slide ended just short of an acute fold.
#
# Coordinates reach 7, so _boundary_eps gives EPS = 1e-6 throughout, and
# 4.9999995 is 0.5 EPS short of the edge at x = 5.

def _fold(phi_deg):
    '''A floor (z = 5, x <= 5) and a wall rising from the shared edge x = 5,
    z = 5 at interior angle phi_deg. Returns the (2,3,3) mesh, a point on the
    edge, and each face's unit normal pointing into the free wedge.'''
    phi = np.radians(phi_deg)
    e0, e1 = [5., 3., 5.], [5., 7., 5.]
    tip = [5 - 2*np.cos(phi), 5., 5 + 2*np.sin(phi)]
    mesh = np.array([[e0, e1, [3., 5., 5.]], [e0, e1, tip]])
    normals = np.array([[0., 0., 1.], [-np.sin(phi), 0., -np.cos(phi)]])
    return mesh, np.array(e0), normals


def _assert_EPS_clear(newend, V, normals, eps):
    '''newend is at least EPS from each plane through V with the given normals,
    on the normal's side.'''
    for k, n in enumerate(normals):
        d = np.dot(newend - V, n)
        assert d >= eps*(1 - 1e-6), f'{d/eps:+.4f} EPS from face {k}'


@pytest.mark.parametrize('phi, start, end', [
    (170, [4.9, 5., 5.5], [5.5, 5.2, 1.5]),     # nearly flat
    (90, [4., 5., 5.5], [5.5, 5.2, 4.6]),
    (45, [4., 5., 5.5], [5.5, 5.2, 4.6]),
    (20, [4., 5., 5.2], [5.5, 5.2, 4.6]),       # sharp groove
])
def test_stay_put_at_a_concave_fold_backs_off_EPS_from_both_faces(phi, start,
                                                                  end):
    '''An agent that slides into a concave fold and cannot advance up the wall
    stops at the edge, EPS from both faces. Backing off by EPS along the mean
    of the two in-plane directions left it (EPS/2)*sin(phi) from each.'''
    mesh, V, normals = _fold(phi)
    start, end = np.array(start), np.array(end)
    eps = _ibc._boundary_eps(start, end, mesh)

    newend, dx, idx = h.call_static(start, end, mesh)

    assert idx == 0
    assert np.hypot(newend[0] - 5, newend[2] - 5) < POS_ATOL, 'not left at the edge'
    _assert_EPS_clear(newend, V, normals, eps)


@pytest.mark.parametrize('phi, start', [(90, [4., 5., 5.5]),
                                        (45, [4., 5., 5.5]),
                                        (20, [4., 5., 5.2])])
def test_slide_ending_just_short_of_a_concave_fold_clears_both_faces(phi,
                                                                     start):
    '''A slide ending 0.5 EPS short of a concave fold ends EPS from both faces.
    It was backed off along the floor's normal alone, which at 45 and 20
    degrees put it on the solid side of the wall.'''
    mesh, V, normals = _fold(phi)
    start, end = np.array(start), np.array([4.9999995, 5., 4.9])
    eps = _ibc._boundary_eps(start, end, mesh)

    newend, dx, idx = h.call_static(start, end, mesh)

    assert idx == 0
    _assert_EPS_clear(newend, V, normals, eps)


@pytest.mark.parametrize('phi', [90, 45])
def test_contact_at_the_end_of_the_step_near_a_concave_fold_clears_both(phi):
    '''A step that reaches the floor 1e-7 before it ends, 0.5 EPS short of a
    concave fold, ends EPS from both faces. That contact skips the slide and
    was backed off along the floor's normal alone.'''
    mesh, V, normals = _fold(phi)
    contact = np.array([4.9999995, 5., 5.])
    vec = np.array([0.6, 0.1, -0.5])
    start, end = contact - (1 - 1e-7)*vec, contact + 1e-7*vec
    eps = _ibc._boundary_eps(start, end, mesh)

    newend, dx, idx = h.call_static(start, end, mesh)

    assert idx == 0
    _assert_EPS_clear(newend, V, normals, eps)


# A box corner: floor z = 5 and walls x = 5 and y = 5, meeting at C. Near C,
# three faces are within EPS, which no single fold's construction covers.
_C = [5., 5., 5.]
_BOX = np.array([[_C, [5., 1., 5.], [1., 5., 5.]],      # floor
                 [_C, [5., 1., 5.], [5., 5., 9.]],      # wall x = 5
                 [_C, [1., 5., 5.], [5., 5., 9.]]])     # wall y = 5
_BOX_NORMALS = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])


@pytest.mark.parametrize('start, end', [
    ([4., 4.9999995, 5.5], [5.5, 4.9999995, 4.5]),     # stops at the x = 5 edge
    ([4., 4.5, 5.5], [4.9999995, 4.9999995, 4.5]),     # ends on the floor
], ids=['stay-put', 'ends-short'])
def test_slide_ending_at_a_concave_corner_clears_all_three_faces(start, end):
    '''A slide ending within EPS of a corner where three faces meet ends EPS
    from all three. Each was backed off from at most two of them.'''
    start, end = np.array(start), np.array(end)
    eps = _ibc._boundary_eps(start, end, _BOX)

    newend, dx, idx = h.call_static(start, end, _BOX)

    assert idx == 0
    assert np.linalg.norm(newend - _C) < POS_ATOL, 'not left at the corner'
    _assert_EPS_clear(newend, np.array(_C), _BOX_NORMALS, eps)


def test_slide_ending_just_short_of_a_convex_fold_backs_off_along_the_normal():
    '''Near a convex fold the neighbor falls away from the agent, so the slide
    end is backed off EPS along the struck face's normal and nothing more.'''
    mesh = np.array([[[5., 3., 5.], [5., 7., 5.], [3., 5., 5.]],    # floor
                     [[5., 3., 5.], [5., 7., 5.], [7., 5., 3.]]])   # falls away
    start, end = np.array([4., 5., 5.5]), np.array([4.9999995, 5., 4.9])
    eps = _ibc._boundary_eps(start, end, mesh)

    newend, dx, idx = h.call_static(start, end, mesh)

    assert idx == 0
    assert np.allclose(newend, [4.9999995, 5., 5. + eps], rtol=0, atol=1e-12)


@pytest.mark.parametrize('phi', [90, 45, 20])
def test_sticky_hit_just_short_of_a_concave_fold_does_not_penetrate(phi):
    '''A sticky hit 0.5 EPS short of a concave fold ends on the free side of
    both faces. Sticky backs off along the reversed travel direction, which
    retraces the path the agent arrived by.'''
    mesh, V, normals = _fold(phi)
    contact = np.array([4.9999995, 5., 5.])
    vec = np.array([0.6, 0.1, -0.1])     # shallower than the 20 degree wall
    start, end = contact - 0.5*vec, contact + 0.5*vec

    newend, dx, idx = h.call_static(start, end, mesh, 'sticky')

    assert idx == 0
    for k, n in enumerate(normals):
        assert np.dot(newend - V, n) > 0, f'on the solid side of face {k}'


# --------------------------------------------------------------------------- #
#            sliding along a 3D concave fold (issue #78)                      #
# --------------------------------------------------------------------------- #

def _valley(x0=1., x1=9.):
    '''A valley along y = z = 5, x in [x0, x1]: plane A (z = y, y >= 5) and
    plane B (z = 10 - y, y <= 5), two triangles each. Returns the (4,3,3) mesh,
    a point on the fold line, and each plane's unit normal into the free wedge.
    '''
    A = [[x0, 5., 5.], [x1, 5., 5.], [x1, 7., 7.], [x0, 7., 7.]]
    B = [[x0, 3., 7.], [x1, 3., 7.], [x1, 5., 5.], [x0, 5., 5.]]
    mesh = np.array([[A[0], A[1], A[2]], [A[0], A[2], A[3]],
                     [B[0], B[1], B[2]], [B[0], B[2], B[3]]], float)
    s = np.sqrt(0.5)
    normals = np.array([[0., -s, s], [0., s, s]])
    return mesh, np.array([x0, 5., 5.]), normals


@pytest.mark.parametrize('start, end, expected_x', [
    ([2., 5.5, 6.], [8., 5.5, 4.], 8.),     # issue #78 reproduction (+x)
    ([8., 5.5, 6.], [2., 5.5, 4.], 2.),     # opposite direction (-x)
])
def test_concave_fold_slides_along_shared_edge(start, end, expected_x):
    '''An agent that reaches a concave fold and cannot advance up the
    adjacent triangle continues sliding along the shared edge for its
    remaining movement, ending EPS clear of both faces.'''
    mesh, V, normals = _valley()
    start, end = np.array(start), np.array(end)
    eps = _ibc._boundary_eps(start, end, mesh)

    newend, contact, idx = h.call_static(start, end, mesh)

    assert idx == 0
    assert np.allclose(newend, [expected_x, 5., 5.], atol=POS_ATOL)
    _assert_EPS_clear(newend, V, normals, eps)
    contacts, stuck = contact
    assert not stuck
    assert len(contacts) == 2


@pytest.mark.parametrize('angles', [
    (0.0, 0.0, 0.0),
    (0.37, 0.51, 0.83),
    (0.123, 0.456, 0.789),
])
def test_concave_fold_slide_continues_across_tiled_valley(angles):
    '''A fold slide that reaches the shared edge's endpoint where the valley
    continues onto another pair of triangles continues along the next fold
    segment without slipping through the seam.'''
    m1, V, normals = _valley(1., 5.)
    m2, _, _ = _valley(5., 9.)
    mesh = np.concatenate([m1, m2])
    a1, a2, a3 = angles
    Rx = np.array([[1., 0., 0.], [0., np.cos(a1), -np.sin(a1)],
                   [0., np.sin(a1), np.cos(a1)]])
    Ry = np.array([[np.cos(a2), 0., np.sin(a2)], [0., 1., 0.],
                   [-np.sin(a2), 0., np.cos(a2)]])
    Rz = np.array([[np.cos(a3), -np.sin(a3), 0.],
                   [np.sin(a3), np.cos(a3), 0.], [0., 0., 1.]])
    R = Rz @ Ry @ Rx
    mesh_r = mesh @ R.T
    start = np.array([1.5, 5.2, 5.8]) @ R.T
    end = np.array([7.5, 5.2, 3.8]) @ R.T
    eps = _ibc._boundary_eps(start, end, mesh_r)

    newend, contact, _ = h.call_static(start, end, mesh_r)

    assert np.allclose(newend @ R, [7.5, 5., 5.], atol=POS_ATOL)
    _assert_EPS_clear(newend, V @ R.T, normals @ R.T, eps)
    assert len(contact[0]) == 2


def test_concave_fold_slide_leaves_mesh_at_open_end():
    '''When a fold slide reaches the open end of the valley, the agent leaves
    the mesh and travels along its remaining free movement.'''
    mesh, _, _ = _valley(1., 5.)
    start, end = np.array([1.5, 5.2, 5.8]), np.array([7.5, 5.2, 3.8])

    newend, contact, idx = h.call_static(start, end, mesh)

    assert idx == 0
    assert np.allclose(newend, [7.5, 5., 5. - 5./6.], atol=POS_ATOL)
    assert contact == ([], False)


def test_concave_fold_slide_stops_at_blocking_corner():
    '''When a fold slide reaches a vertex where a third face closes the wedge,
    the agent stops at the corner, EPS from all three faces.'''
    start, end = np.array([4., 4., 5.5]), np.array([6., 6., 4.5])
    eps = _ibc._boundary_eps(start, end, _BOX)

    newend, contact, idx = h.call_static(start, end, _BOX)

    assert idx == 0
    assert np.linalg.norm(newend - _C) < POS_ATOL
    _assert_EPS_clear(newend, np.array(_C), _BOX_NORMALS, eps)
    assert len(contact[0]) == 3


def test_concave_fold_slide_ending_near_corner_clears_all_three_faces():
    '''A fold slide ending 0.5 EPS short of a three-face corner ends EPS from
    all three faces.'''
    start, end = np.array([4., 4.5, 5.5]), np.array([6., 4.9999995, 4.5])
    eps = _ibc._boundary_eps(start, end, _BOX)

    newend, contact, idx = h.call_static(start, end, _BOX)

    assert idx == 0
    assert np.linalg.norm(newend - _C) < POS_ATOL
    _assert_EPS_clear(newend, np.array(_C), _BOX_NORMALS, eps)
    assert len(contact[0]) == 3
