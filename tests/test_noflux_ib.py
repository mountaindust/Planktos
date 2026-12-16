'''Noflux and zero domain boundaries meeting an immersed mesh in the same step.

When an agent crosses a noflux wall, Swarm._domain_BC_loop clamps it to the wall
and re-checks the part of the step after the wall crossing against the mesh. A
path lying exactly in a noflux wall, such as that part, is checked EPS inside
the wall, and a 3D slide that runs into the wall stops at the element
(_ibc._check_off_walls). The 2D sliders treat an element's end lying exactly on
a noflux wall as a joint with the wall. A mesh may touch a noflux wall, so this
pins:

- a contact made earlier in the step survives the domain pass in
  ib_collision_idx, at noflux and zero edges;
- no agent passes under the foot of an element standing on a noflux wall, in 2D
  (static and moving) and 3D, including an obstacle spanning floor to ceiling;
- no agent passes under an element leaning over it from a foot on any of the
  four walls, moving parallel or nearly parallel to the wall, so that it may
  never cross the wall, nor when it lies exactly on the wall and moves
  exactly along it, in 2D and 3D;
- an agent clamped to the floor slides along a 3D wall standing on it, and its
  velocity presses into neither;
- in the acute wedge between a noflux floor and an element whose foot is read
  up to the mesh-placement tolerance below it, no agent ends on the far side of
  the element or outside the domain, and an agent sliding into the corner
  stops there;
- a vertex just clear of a wall is no joint with it.

The leak oracles count an agent past the element only where it cannot have gone
around: a sticky hit, or a slide pointing toward the foot, in the frame of a
translating element. A slide toward the free end may legitimately pass over it.
'''

import numpy as np
import pytest

import planktos

pytestmark = pytest.mark.filterwarnings('ignore:invalid value encountered in')


class _Drift(planktos.Swarm):
    '''A swarm moved by a constant drift, set per agent in self.drift.'''
    def apply_agent_model(self, dt):
        return self.positions + self.drift*dt


def _envir_2d(x_bndry='noflux', y_bndry='noflux'):
    return planktos.Environment(Lx=10, Ly=10, x_bndry=x_bndry, y_bndry=y_bndry,
                                flow=[np.zeros((5, 5)), np.zeros((5, 5))])


def _envir_3d(Lz=10.0):
    zeros = np.zeros((4, 4, 4))
    return planktos.Environment(Lx=10, Ly=10, Lz=Lz, x_bndry='noflux',
                                y_bndry='noflux', z_bndry='noflux',
                                flow=[zeros, zeros.copy(), zeros.copy()])


def _one_step(envir, x0, w, ib):
    s = _Drift(swarm_size=1, envir=envir, init=np.array([x0], float), seed=1)
    s.drift = np.array([w], float)
    s.move(1.0, ib_collisions=ib, silent=True)
    return s


# --------------------------------------------------------------------------- #
#                 a contact before a domain edge is kept                      #
# --------------------------------------------------------------------------- #

def test_contact_before_a_noflux_wall_is_kept():
    # The agent hits the slanted segment at (5, 9.4), slides off its top end and
    #   crosses y = 10, where it is clamped.
    envir = _envir_2d()
    envir.ibmesh = np.array([[[4.9, 9.2], [5.1, 9.6]]])
    envir.max_meshpt_dist = np.linalg.norm([0.2, 0.4])
    s = _one_step(envir, [5.0, 9.0], [0.0, 2.0], 'sliding')
    assert np.isclose(s.positions[0, 1], 10.0)
    assert s.ib_collision_idx[0] == 0


def test_contact_before_a_zero_exit_is_kept():
    # The same slide, leaving through a zero boundary: the agent is masked and
    #   its contact is still reported.
    envir = _envir_2d(y_bndry='zero')
    envir.ibmesh = np.array([[[4.9, 9.2], [5.1, 9.6]]])
    envir.max_meshpt_dist = np.linalg.norm([0.2, 0.4])
    s = _one_step(envir, [5.0, 9.0], [0.0, 2.0], 'sliding')
    assert np.ma.getmaskarray(s.positions)[0].all()
    assert s.ib_collision_idx[0] == 0


# --------------------------------------------------------------------------- #
#              an element standing on a noflux floor does not leak            #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize('moving', [False, True])
def test_no_leak_under_a_2D_segment_on_the_floor(moving):
    # A segment from (a, 0) on the floor y = 0 to (b, h). Agents start just left
    #   of it and move right and down, into it and the floor.
    rng = np.random.default_rng(11 + moving)
    leaks = []
    for k in range(200):
        a = rng.uniform(4.5, 5.5)
        b = a + rng.uniform(-0.8, 0.8)
        h = rng.uniform(0.3, 2.0)
        seg = np.array([[[a, 0.0], [b, h]]])
        envir = _envir_2d()
        if moving:
            v = rng.uniform(-0.3, 0.3)
            envir.ibmesh = np.stack([seg, seg + np.array([v, 0.0])])
            envir.ibmesh_times = np.array([0.0, 1.0])
        else:
            envir.ibmesh = seg
        envir.max_meshpt_dist = np.linalg.norm(seg[0, 1] - seg[0, 0])
        y0 = rng.uniform(0.02, h)
        x0 = [a + (b - a)*y0/h - rng.uniform(0.02, 0.5), y0]
        w = np.array([rng.uniform(0.2, 1.5), -rng.uniform(0.3, 2.0)])
        ib = str(rng.choice(['sliding', 'sticky']))
        s = _one_step(envir, x0, w, ib)
        p = np.asarray(s.positions[0], float)
        P, Q = envir.ibmesh[-1, 0] if moving else envir.ibmesh[0]
        right_of_segment = (Q - P)[0]*(p - P)[1] - (Q - P)[1]*(p - P)[0] < -1e-9
        toward_foot = ib == 'sticky' or np.dot(w, Q - P) < 0
        if toward_foot and 0 <= p[1] <= h and right_of_segment:
            leaks.append((k, ib, x0, w, p))
    assert leaks == []


# Coordinates along a wall: u along it and h above it. Each map takes (u, h)
#   to (x, y) in the 10 x 10 domain, for the wall named.
_ON_WALL = {'bottom': lambda u, h: (u, h), 'top': lambda u, h: (10 - u, 10 - h),
            'left': lambda u, h: (h, 10 - u), 'right': lambda u, h: (10 - h, u)}
_OFF_WALL = {'bottom': lambda x, y: (x, y), 'top': lambda x, y: (10 - x, 10 - y),
             'left': lambda x, y: (10 - y, x), 'right': lambda x, y: (y, 10 - x)}


@pytest.mark.parametrize('moving', [False, True])
def test_no_leak_under_an_overhang_on_any_wall(moving):
    # A segment from (a, 0) on the wall to (a + lean, h), leaning either way.
    #   Agents start on its near side and move along the wall, exactly or
    #   nearly parallel to it, into the segment. A moving segment translates
    #   along the wall by du over the step. Defect pinned: a slide down to the
    #   foot left the segment's end there and carried on under it, on the far
    #   side, without crossing the wall.
    rng = np.random.default_rng(21 + moving)
    leaks, hits = [], 0
    for k in range(240):
        wall = list(_ON_WALL)[k % 4]
        to_xy, to_uh = _ON_WALL[wall], _OFF_WALL[wall]
        a = rng.uniform(4, 6)
        lean = rng.uniform(-1.5, 1.5)
        h = rng.uniform(0.5, 2.5)
        P, Q = np.array([a, 0.]), np.array([a + lean, h])
        seg = np.array([[to_xy(*P), to_xy(*Q)]])
        envir = _envir_2d()
        du = rng.uniform(-0.5, 0.5) if moving else 0.0
        if moving:
            shift = np.array(to_xy(du, 0.)) - np.array(to_xy(0., 0.))
            envir.ibmesh = np.stack([seg, seg + shift])
            envir.ibmesh_times = np.array([0.0, 1.0])
        else:
            envir.ibmesh = seg
        envir.max_meshpt_dist = np.linalg.norm(Q - P)
        y0 = rng.uniform(0.0, h)
        x0 = a + lean*y0/h - rng.uniform(0.05, 1.0)
        w = np.array([rng.uniform(0.5, 6),
                      0.0 if k % 8 < 4 else rng.uniform(-0.3, 0.3)])
        w_xy = np.array(to_xy(*w)) - np.array(to_xy(0., 0.))
        s = _one_step(envir, to_xy(x0, y0), w_xy, 'sliding')
        hits += s.ib_collision_idx[0] >= 0
        p = np.array(to_uh(*np.asarray(s.positions[0], float))) - [du, 0.]
        far_side = (Q - P)[0]*(p - P)[1] - (Q - P)[1]*(p - P)[0] < -1e-9
        toward_foot = np.dot(w - [du, 0.], Q - P) < 0
        if toward_foot and far_side and 0 <= p[1] <= h:
            leaks.append((k, wall, x0, y0, w, p))
    assert hits > 150
    assert leaks == []


@pytest.mark.parametrize('moving', [False, True])
def test_no_leak_for_an_agent_moving_exactly_along_the_wall_it_lies_on(moving):
    # The overhang test's segments, with the agent exactly on the wall and
    #   moving exactly along it, so its path runs through the foot, or, for a
    #   moving segment, along the line the foot travels. Defect pinned: the
    #   check of that path missed the segment, and the agent passed under it.
    rng = np.random.default_rng(41 + moving)
    leaks, hits = [], 0
    for k in range(240):
        wall = list(_ON_WALL)[k % 4]
        to_xy, to_uh = _ON_WALL[wall], _OFF_WALL[wall]
        a = rng.uniform(4, 6)
        lean = rng.uniform(-1.5, 1.5)
        h = rng.uniform(0.5, 2.5)
        P, Q = np.array([a, 0.]), np.array([a + lean, h])
        seg = np.array([[to_xy(*P), to_xy(*Q)]])
        envir = _envir_2d()
        du = rng.uniform(-0.5, 0.5) if moving else 0.0
        if moving:
            shift = np.array(to_xy(du, 0.)) - np.array(to_xy(0., 0.))
            envir.ibmesh = np.stack([seg, seg + shift])
            envir.ibmesh_times = np.array([0.0, 1.0])
        else:
            envir.ibmesh = seg
        envir.max_meshpt_dist = np.linalg.norm(Q - P)
        x0 = a - rng.uniform(0.05, 1.0)
        w = np.array([rng.uniform(0.5, 6), 0.0])
        w_xy = np.array(to_xy(*w)) - np.array(to_xy(0., 0.))
        ib = ['sliding', 'sticky'][(k//4) % 2]
        s = _one_step(envir, to_xy(x0, 0.0), w_xy, ib)
        hits += s.ib_collision_idx[0] >= 0
        p = np.array(to_uh(*np.asarray(s.positions[0], float))) - [du, 0.]
        far_side = (Q - P)[0]*(p - P)[1] - (Q - P)[1]*(p - P)[0] < -1e-9
        toward_foot = ib == 'sticky' or np.dot(w - [du, 0.], Q - P) < 0
        if toward_foot and far_side and 0 <= p[1] <= h:
            leaks.append((k, wall, ib, x0, w, p))
    assert hits > 200
    assert leaks == []


# A vertex 2*2**-20*L above the floor, just beyond the distance within which
#   Environment._check_ibmesh_in_domain moves a vertex onto a wall.
_JUST_CLEAR = 2*2.0**-20*10


def test_a_vertex_just_clear_of_a_wall_is_no_joint_with_it():
    # A polyline along the floor, its middle vertex just above it. The agent
    #   slides along the polyline and over the vertex.
    envir = _envir_2d()
    envir.ibmesh = np.array([[[3.0, 0.0], [5.0, _JUST_CLEAR]],
                             [[5.0, _JUST_CLEAR], [7.0, 0.0]]])
    envir.max_meshpt_dist = 2.0
    s = _Drift(swarm_size=1, envir=envir, init=np.array([[3.5, 0.3]]), seed=1)
    s.drift = np.array([[1.0, -0.5]])
    for _ in range(3):
        s.move(1.0, ib_collisions='sliding', silent=True)
    assert envir.ibmesh[0, 1, 1] == _JUST_CLEAR
    assert np.asarray(s.positions[0], float)[0] > 6.4


def test_an_element_end_just_clear_of_a_wall_is_no_foot():
    # A plate from (5, _JUST_CLEAR) down to its foot (7, 0) on the floor. An
    #   agent sliding down it runs off the upper end and on to the floor.
    envir = _envir_2d()
    envir.ibmesh = np.array([[[5.0, _JUST_CLEAR], [7.0, 0.0]]])
    envir.max_meshpt_dist = 2.0
    s = _one_step(envir, [6.5, 0.5], [-2.0, -1.0], 'sliding')
    p = np.asarray(s.positions[0], float)
    assert p[0] < 4.6 and p[1] == 0.0


def _vertical_wall(z0, z1, x=5.0, y0=2.0, y1=8.0):
    '''A rectangle in the plane x = const, y in [y0, y1], z in [z0, z1], as two
    triangles.'''
    A, B, C, D = (np.array(p, float) for p in
                  ([x, y0, z0], [x, y1, z0], [x, y1, z1], [x, y0, z1]))
    return np.array([[A, B, C], [A, C, D]]), np.linalg.norm(C - A)


def test_no_leak_under_a_3D_wall_on_the_floor():
    # Agents start at x < 5 with no y motion and move +x and -z, so the only
    #   ways to x > 5 are through the wall or under its foot on z = 0.
    rng = np.random.default_rng(3)
    leaks = []
    for k in range(200):
        h = rng.uniform(0.5, 2.0)
        envir = _envir_3d()
        envir.ibmesh, envir.max_meshpt_dist = _vertical_wall(0.0, h)
        x0 = [5 - rng.uniform(0.02, 0.5), rng.uniform(4, 6), rng.uniform(0.02, h)]
        w = [rng.uniform(0.2, 1.5), 0.0, -rng.uniform(0.3, 2.0)]
        s = _one_step(envir, x0, w, str(rng.choice(['sliding', 'sticky'])))
        p = np.asarray(s.positions[0], float)
        if p[0] > 5 and p[2] <= h:
            leaks.append((k, x0, w, p))
    assert leaks == []


@pytest.mark.parametrize('down', [True, False])
def test_no_leak_past_a_3D_obstacle_spanning_floor_to_ceiling(down):
    # The shape of examples/14_vicsek_model_3d.py's cylinder: a wall from the
    #   floor z = 0 to the ceiling z = Lz, both noflux. Agents driven into its
    #   side and down into the floor (or up into the ceiling) must stay on
    #   their side.
    Lz = 2.0
    rng = np.random.default_rng(5 + down)
    leaks = []
    for k in range(200):
        envir = _envir_3d(Lz)
        envir.ibmesh, envir.max_meshpt_dist = _vertical_wall(0.0, Lz)
        x0 = [5 - rng.uniform(0.02, 0.5), rng.uniform(4, 6), rng.uniform(0.02, Lz - 0.02)]
        wz = rng.uniform(0.3, 3.0)*(-1 if down else 1)
        w = [rng.uniform(0.2, 1.5), 0.0, wz]
        s = _one_step(envir, x0, w, str(rng.choice(['sliding', 'sticky'])))
        p = np.asarray(s.positions[0], float)
        if p[0] > 5:
            leaks.append((k, x0, w, p))
    assert leaks == []


def test_no_leak_under_a_3D_plate_for_an_agent_moving_along_the_floor():
    # A plate standing on the floor z = 0 along its bottom edge x = a, leaning
    #   either way. Agents lie exactly on the floor on the -x side and move
    #   exactly along it into the plate, so the path runs in the plane of the
    #   plate's bottom edge. Defect pinned: under a plate leaning over them,
    #   they passed under its bottom edge.
    rng = np.random.default_rng(3)
    leaks, hits = [], 0
    for k in range(120):
        lean = rng.uniform(-1.5, 1.5)
        h = rng.uniform(0.5, 2.5)
        a = rng.uniform(3, 6)
        A, B = [a, 2, 0], [a, 8, 0]
        C, D = [a + lean, 8, h], [a + lean, 2, h]
        envir = _envir_3d()
        envir.ibmesh = np.array([[A, B, C], [A, C, D]], float)
        envir.max_meshpt_dist = 10.0
        x0 = [a - rng.uniform(0.05, 1.5), rng.uniform(3, 7), 0.0]
        w = [rng.uniform(1, 4), rng.uniform(-0.3, 0.3), 0.0]
        ib = ['sliding', 'sticky'][k % 2]
        s = _one_step(envir, x0, w, ib)
        hits += s.ib_collision_idx[0] >= 0
        p = np.asarray(s.positions[0], float)
        # Past the plate: on its +x side, below its top edge, between its ends.
        if lean*p[2] - h*(p[0] - a) < -1e-9 and p[2] < h and 2 < p[1] < 8:
            leaks.append((k, ib, lean, x0, w, p))
    assert hits > 100
    assert leaks == []


def test_an_agent_clamped_to_the_floor_slides_along_a_3D_wall_standing_on_it():
    # The agent crosses the floor early in the step and is clamped to it. The
    #   rest of its step runs along the floor into the wall x = 5 standing on
    #   it, then along the wall in y, resting against both: its velocity
    #   loses the parts pressing into the wall and the floor.
    envir = _envir_3d()
    envir.ibmesh, envir.max_meshpt_dist = _vertical_wall(0.0, 2.0)
    s = _one_step(envir, [4.5, 5.0, 0.05], [1.0, 0.3, -1.0], 'sliding')
    p = np.asarray(s.positions[0], float)
    assert 5 - 1e-5 < p[0] < 5 and np.isclose(p[1], 5.3) and 0 <= p[2] < 1e-5
    assert s.ib_collision_idx[0] >= 0
    assert np.allclose(np.asarray(s.velocities[0]), [0.0, 0.3, 0.0],
                       rtol=0, atol=1e-15)


# --------------------------------------------------------------------------- #
#       the wedge between a noflux floor and an element's foot on it          #
# --------------------------------------------------------------------------- #

TOL = 2.0**-20 * 10.0      # the mesh-placement tolerance for L = 10


def test_no_leak_in_the_wedge_at_a_foot_just_below_the_floor():
    # A static segment slants up to the right from a foot up to TOL below the
    #   noflux floor y = 0, which the mesh check accepts and moves onto the
    #   floor. Agents start in the acute wedge between the segment and the
    #   floor and move left, slightly down, so they hit its underside and slide
    #   toward the foot, many ending on the element there.
    rng = np.random.default_rng(5)
    bad = []
    for k in range(200):
        a = rng.uniform(4, 6)
        ang = rng.uniform(0.15, 1.4)
        h = min(rng.uniform(0.5, 2), 3*np.tan(ang))
        F = np.array([a, -TOL*rng.random()])
        Q = np.array([a + h/np.tan(ang), h])
        envir = _envir_2d()
        envir.ibmesh = np.array([[F, Q]])
        envir.max_meshpt_dist = np.linalg.norm(Q - F)
        x0 = F + rng.uniform(0.05, 0.6)*(Q - F) + np.array([rng.uniform(0.01, 0.3), 0])
        x0[1] = max(x0[1]*rng.uniform(0.3, 0.99), 1e-3)
        reach = np.linalg.norm(x0 - F)*rng.uniform(0.8, 1.6)
        w = [-reach, -10.0**rng.uniform(-9, -1)]
        ib = str(rng.choice(['sliding', 'sticky']))
        s = _one_step(envir, x0, w, ib)
        p = np.asarray(s.positions[0], float)
        P, Q = envir.ibmesh[0]
        left_of_segment = (Q - P)[0]*(p - P)[1] - (Q - P)[1]*(p - P)[0] > 1e-12
        if not 0 <= p[1] <= 10 or (p[1] <= h and left_of_segment):
            bad.append((k, ib, x0, w, p))
    assert bad == []


def test_contact_near_a_foot_read_just_below_the_floor_ends_in_the_corner():
    # The segment's foot is read 6.3e-6 below the floor and moved onto it by
    #   Environment._check_ibmesh_in_domain. The agent slides down the
    #   segment into the corner where it meets the floor and stops there.
    F = np.array([5.715684, -6.28497005e-06])
    Q = np.array([6.95146145, 1.34420817])
    envir = _envir_2d()
    envir.ibmesh = np.array([[F, Q]])
    envir.max_meshpt_dist = np.linalg.norm(Q - F)
    s = _one_step(envir, [6.09893514, 0.09286646],
                  [-0.578455266, -6.80348233e-08], 'sliding')
    F = envir.ibmesh[0, 0]
    assert F[1] == 0.0
    p = np.asarray(s.positions[0], float)
    assert np.allclose(p, F, atol=1e-5) and p[1] >= 0.0
    assert (Q - F)[0]*(p - F)[1] - (Q - F)[1]*(p - F)[0] < 0   # its own side
    assert s.ib_collision_idx[0] == 0
    assert np.array_equal(np.asarray(s.velocities[0]), [0.0, 0.0])
