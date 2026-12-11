'''Noflux and zero domain boundaries meeting an immersed mesh in the same step.

When an agent crosses a noflux wall, Swarm._domain_BC_loop clamps it to the wall
and re-checks the part of the step after the wall crossing against the mesh, with
sticky collisions, offset EPS into the domain. A mesh may touch a noflux wall, so
this pins two things:

- a contact made earlier in the step survives the domain pass in
  ib_collision_idx, at noflux and zero edges;
- no agent passes under the foot of an element standing on a noflux wall, in 2D
  (static and moving) and 3D, including an obstacle spanning floor to ceiling;
- in the acute wedge between a noflux floor and an element whose foot lies up
  to the mesh-placement tolerance below it, no agent ends on the far side of
  the element or outside the domain, and a contact that backs an agent off
  through the wall leaves it on the wall.

The leak oracles count an agent past the element only where it cannot have gone
around: a sticky hit, or a slide pointing toward the foot. A slide toward the
free end may legitimately pass over it.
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


def test_contact_backing_off_through_a_noflux_wall_ends_on_it(monkeypatch):
    # With the mesh check disabled, the segment's foot stays 6.3e-6 below the
    #   floor. The agent slides off the foot, and the noflux branch's sticky
    #   check, shifted EPS above the floor, strikes the segment; backing off
    #   it leaves the agent below the floor. Defect pinned: each later pass
    #   clamped the agent, struck the segment again and returned to the same
    #   point, recursing until the stack ran out.
    monkeypatch.setattr(planktos.Environment, '_check_ibmesh_in_domain',
                        lambda self: None)
    F = np.array([5.715684, -6.28497005e-06])
    Q = np.array([6.95146145, 1.34420817])
    envir = _envir_2d()
    envir.ibmesh = np.array([[F, Q]])
    envir.max_meshpt_dist = np.linalg.norm(Q - F)
    s = _one_step(envir, [6.09893514, 0.09286646],
                  [-0.578455266, -6.80348233e-08], 'sliding')
    p = np.asarray(s.positions[0], float)
    assert p[1] == 0.0
    assert (Q - F)[0]*(p - F)[1] - (Q - F)[1]*(p - F)[0] < 0   # its own side
    assert s.ib_collision_idx[0] == 0
