'''Periodic domain boundary x immersed boundary interaction.

When an agent crosses a periodic domain boundary, Swarm._domain_BC_loop wraps it
to the opposite side and then re-runs the immersed-boundary collision check on the
re-entry piece of the step, rebuilt from the far edge using the step's free
displacement w = P1 - P0, and checked over the part of the step after the
crossing. An agent can wrap across the domain and immediately meet a wall on the
far side.

The main oracle is translation invariance: in a domain periodic in x, shifting
the agent and the mesh by a constant in x must shift the result by the same
constant, modulo L. Each seam test runs once across the seam and once shifted by
L/2 and compares position, mask, ib_collision_idx, velocity and acceleration.

Each test drives a real Swarm.move() with zero diffusion and a constant drift, so
the single step is deterministic and the post-collision position is known. The
collision back-off places a stopped agent ~1e-5..1e-4 *inside* the boundary it
struck (never past it); POS_ATOL is sized for that. A head-on hit makes the
projected slide vector zero, tripping a benign "invalid value in divide"
RuntimeWarning in _ibc (the result is still correct); it is filtered here as in
test_collisions_static.py.
'''

import sys
from pathlib import Path

import numpy as np
import pytest

import planktos

sys.path.insert(0, str(Path(__file__).parent))
import _ib_harness as h
from _ib_harness import POS_ATOL

pytestmark = pytest.mark.filterwarnings('ignore:invalid value encountered in')


def _run(init, mu, wall_x=None, x_bndry='periodic', y_bndry='noflux',
         ib='sliding', dt=1.0):
    '''Advance a single agent one deterministic step: zero flow, constant drift
    mu (zero diffusion), and an optional vertical wall at x=wall_x spanning
    y in [1,9]. Returns (final_position, ib_collision_idx).'''
    envir = planktos.Environment(Lx=10, Ly=10, x_bndry=x_bndry, y_bndry=y_bndry,
                                 flow=[np.zeros((5, 5)), np.zeros((5, 5))])
    if wall_x is not None:
        mesh = h.wall_segments(20, wall_x, y_lo=1.0, y_hi=9.0)
        envir.ibmesh = mesh
        envir.max_meshpt_dist = h.max_meshpt_dist(mesh)
    swrm = planktos.Swarm(swarm_size=1, envir=envir, init=np.array([init], float),
                          seed=1)
    swrm.shared_props['cov'] = np.zeros((2, 2))
    swrm.shared_props['mu'] = np.array(mu, float)
    swrm.move(dt, ib_collisions=ib, silent=True)
    return np.asarray(swrm.positions)[0], int(swrm.ib_collision_idx[0])


def test_periodic_wrap_without_wall_reenters_cleanly():
    # Control: drifting -4 from x=1 exits the left boundary and wraps to x=7,
    # with no immersed boundary present and no collision recorded.
    pos, idx = _run([1.0, 5.0], [-4.0, 0.0])
    assert np.allclose(pos, [7.0, 5.0], atol=POS_ATOL)
    assert idx == -1


@pytest.mark.parametrize('ib', ['sliding', 'sticky'])
def test_periodic_left_wrap_hits_far_wall_head_on(ib):
    # Exit the left boundary, wrap to the right, and immediately meet a wall at
    # x=8. The agent re-enters at x=10 moving -x and must stop on the +x side of
    # the wall (no penetration) rather than landing at the bare wrap point x=7.
    pos, idx = _run([1.0, 5.0], [-4.0, 0.0], wall_x=8.0, ib=ib)
    assert pos[0] >= 8.0 - POS_ATOL, "penetrated past the far-side wall"
    assert np.allclose(pos, [8.0, 5.0], atol=POS_ATOL)
    assert idx != -1, "the post-wrap IB collision was not recorded"


def test_periodic_left_wrap_then_slides_along_far_wall():
    # Diagonal drift (-4, 2): exit left, wrap to the right, strike the wall at
    # x=8 at an angle and slide up. The tangential (y) motion completes (5 -> 7)
    # while x is held at the wall -- the recursive slide runs on the wrapped path.
    pos, idx = _run([1.0, 5.0], [-4.0, 2.0], wall_x=8.0, ib='sliding')
    assert pos[0] >= 8.0 - POS_ATOL, "penetrated past the far-side wall"
    assert np.allclose(pos, [8.0, 7.0], atol=POS_ATOL)
    assert idx != -1


@pytest.mark.parametrize('ib', ['sliding', 'sticky'])
def test_periodic_right_wrap_hits_far_wall(ib):
    # Mirror image: drift +4 from x=9 exits the right boundary, wraps to the
    # left, and meets a wall at x=2. The agent re-enters at x=0 moving +x and
    # must stop on the -x side of the wall.
    pos, idx = _run([9.0, 5.0], [4.0, 0.0], wall_x=2.0, ib=ib)
    assert pos[0] <= 2.0 + POS_ATOL, "penetrated past the far-side wall"
    assert np.allclose(pos, [2.0, 5.0], atol=POS_ATOL)
    assert idx != -1


# --------------------------------------------------------------------------- #
#                  seam invariance: one step across x = L                     #
# --------------------------------------------------------------------------- #

L = 10.0


class _Drift(planktos.Swarm):
    '''A swarm moved by a constant drift, set per agent in self.drift.'''
    def apply_agent_model(self, dt):
        return self.positions + self.drift*dt


def _seam_step(init, drift, mesh, times=None, ib='sliding', shift=0.0,
               bndry=('periodic', 'noflux')):
    '''One step of length 1 for one agent with constant drift and zero flow,
    with the agent and the mesh shifted by `shift` in x modulo L, and the
    result shifted back. Returns (position, ib_collision_idx, masked, velocity,
    acceleration).'''
    envir = planktos.Environment(Lx=L, Ly=L, x_bndry=bndry[0], y_bndry=bndry[1],
                                 flow=[np.zeros((5, 5)), np.zeros((5, 5))])
    mesh = np.array(mesh, float)
    mesh[..., 0] = np.mod(mesh[..., 0] + shift, L)
    envir.ibmesh = mesh
    if times is not None:
        envir.ibmesh_times = np.array(times, float)
    envir.max_meshpt_dist = np.linalg.norm(mesh[..., 1, :] - mesh[..., 0, :],
                                           axis=-1).max()
    x0 = np.array(init, float)
    x0[0] = np.mod(x0[0] + shift, L)
    s = _Drift(swarm_size=1, envir=envir, init=x0[None, :], seed=1)
    s.drift = np.array(drift, float)[None, :]
    s.move(1.0, ib_collisions=ib, silent=True)
    masked = bool(np.ma.getmaskarray(s.positions)[0, 0])
    pos = np.asarray(np.ma.getdata(s.positions[0]), float).copy()
    pos[0] = np.mod(pos[0] - shift, L)
    return (pos, int(s.ib_collision_idx[0]), masked,
            np.asarray(np.ma.getdata(s.velocities[0]), float).copy(),
            np.asarray(np.ma.getdata(s.accelerations[0]), float).copy())


def _assert_seam_invariant(*args, kinematics=False, **kwargs):
    '''Run _seam_step across the seam and shifted by -L/2, assert the two
    agree in position, mask and ib_collision_idx (and in velocity and
    acceleration when kinematics is True), and return the shifted run's
    result.'''
    a = _seam_step(*args, **kwargs)
    b = _seam_step(*args, shift=-L/2, **kwargs)
    assert a[2] == b[2], f'mask differs: seam {a[2]}, shifted {b[2]}'
    assert a[1] == b[1], f'ib_collision_idx differs: seam {a[1]}, shifted {b[1]}'
    if not a[2]:
        # The EPS back-off scales with the coordinates, so the two runs differ
        #   by about 1e-5.
        assert np.allclose(a[0], b[0], atol=1e-4), f'seam {a[0]}, shifted {b[0]}'
        if kinematics:
            assert np.allclose(a[3], b[3], atol=1e-4), f'velocity {a[3]} vs {b[3]}'
            assert np.allclose(a[4], b[4], atol=1e-4), \
                f'acceleration {a[4]} vs {b[4]}'
    return b


def _vseg(x, ylo, n):
    return np.array([[[x, ylo], [x, ylo + n]]])


# The agent goes (9, 5) -> (11, 5) with drift (2, 0), wrapping to (1, 5). It
#   reaches x = 0 at t = 0.5 and x = 0.5 at t = 0.75. Moving meshes have frames
#   at t = 0 and t = 1.

@pytest.mark.parametrize('ib, expected', [('sticky', [0.5, 4.75]),
                                          ('sliding', [0.5, 5.0])])
def test_moving_element_on_reentry_path_is_hit(ib, expected):
    # A vertical segment at x = 0.5 spanning y in [5.6-t, 6.1-t] covers y = 5
    #   at t = 0.75, when the agent reaches x = 0.5.
    mesh = np.stack([_vseg(0.5, 5.6, 0.5), _vseg(0.5, 4.6, 0.5)])
    pos, idx, _, _, _ = _assert_seam_invariant([9, 5], [2, 0], mesh, [0, 1], ib)
    assert np.allclose(pos, expected, atol=POS_ATOL)
    assert idx == 0


@pytest.mark.parametrize('ib', ['sticky', 'sliding'])
def test_moving_element_clear_of_reentry_path_is_missed(ib):
    # y in [4.3+t, 4.8+t]: past y = 5 by t = 0.75.
    mesh = np.stack([_vseg(0.5, 4.3, 0.5), _vseg(0.5, 5.3, 0.5)])
    pos, idx, _, _, _ = _assert_seam_invariant([9, 5], [2, 0], mesh, [0, 1], ib)
    assert np.allclose(pos, [1.0, 5.0], atol=POS_ATOL)
    assert idx == -1


# A static slanted segment the agent hits at (9.4, 5); it slides off the top end
#   (9.6, 5.1) and leaves horizontally, re-entering at (0, 5.1).
_SLANT = np.array([[[9.2, 4.9], [9.6, 5.1]]])


def test_contact_before_the_seam_is_kept():
    pos, idx, _, _, _ = _assert_seam_invariant([9, 5], [2, 0], _SLANT)
    assert np.allclose(pos, [0.95, 5.1], atol=POS_ATOL)
    assert idx == 0


def test_element_on_the_rebuilt_reentry_path_is_hit():
    # A short segment across the true re-entry path, at x = 0.2. The path after
    #   the slide runs along y = 5.1, not along the line from the slide's end
    #   back through the seam.
    mesh = np.concatenate([_SLANT, _vseg(0.2, 5.08, 0.04)])
    pos, idx, _, _, _ = _assert_seam_invariant([9, 5], [2, 0], mesh)
    assert np.allclose(pos, [0.2, 5.1], atol=POS_ATOL)
    assert idx == 0


@pytest.mark.parametrize('y_bndry', ['noflux', 'periodic'])
def test_slide_after_a_wrap_cannot_leave_the_domain(y_bndry):
    # The agent wraps in x, then slides up a steep element near y = L. The
    #   slide carries it past y = L, so it must be handled at that edge too.
    mesh = np.array([[[0.05, 9.45], [0.15, 9.98]]])
    pos, _, masked, _, _ = _assert_seam_invariant(
        [8, 9.15], [4, 0.8], mesh, bndry=('periodic', y_bndry))
    assert not masked
    assert 0 <= pos[1] <= L


# --------------------------------------------------------------------------- #
#                      randomized seam invariance                             #
# --------------------------------------------------------------------------- #

def _random_seam_case(rng, corner):
    '''A random step crossing x = L (and y = L when corner is True), with one
    to three short segments near the seam, static or moving (translating and
    rotating). Every vertex in every frame lies at least 0.05 from x = 0, x = L
    and y = L.'''
    while True:
        if corner:
            x0 = np.array([L - rng.uniform(0.05, 1.0), L - rng.uniform(0.05, 1.0)])
            ang = rng.uniform(0.2, 1.37)
        else:
            x0 = np.array([L - rng.uniform(0.05, 1.0), rng.uniform(3, 7)])
            ang = rng.uniform(-1.2, 1.2)
        w = rng.uniform(1.1, 2.0)*(L - x0[0])*np.array([np.cos(ang), np.sin(ang)])
        segs = []
        for _ in range(rng.integers(1, 4)):
            c = np.array([rng.choice([rng.uniform(L-1.0, L-0.15),
                                      rng.uniform(0.15, 1.0)]),
                          x0[1] + rng.uniform(-1.2, 1.2)])
            th = rng.uniform(0, np.pi)
            d = rng.uniform(0.1, 0.5)*np.array([np.cos(th), np.sin(th)])
            segs.append([c - d, c + d])
        mesh = np.array(segs)
        if np.any((mesh < 0.05) | (mesh > L - 0.05)):
            continue
        times = None
        if rng.random() < 0.5:
            v = rng.uniform(-0.6, 0.6, size=2)
            rot = rng.uniform(-0.6, 0.6)
            ctr = mesh.mean(axis=1, keepdims=True)
            R = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
            mesh1 = (mesh - ctr) @ R.T + ctr + v
            if np.any((mesh1 < 0.05) | (mesh1 > L - 0.05)):
                continue
            mesh = np.stack([mesh, mesh1])
            times = [0.0, 1.0]
        return x0, w, mesh, times


def _run_random_seam_cases(seed, n, corner):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        x0, w, mesh, times = _random_seam_case(rng, corner)
        ib = str(rng.choice(['sliding', 'sticky']))
        y_bndry = str(rng.choice(['noflux', 'periodic']))
        _assert_seam_invariant(x0, w, mesh, times, ib,
                               bndry=('periodic', y_bndry))


@pytest.mark.parametrize('corner', [False, True])
def test_random_seam_crossings_are_translation_invariant(corner):
    _run_random_seam_cases(seed=20261209 + corner, n=100, corner=corner)


@pytest.mark.slow
@pytest.mark.parametrize('corner', [False, True])
def test_many_random_seam_crossings_are_translation_invariant(corner):
    _run_random_seam_cases(seed=7 + corner, n=1000, corner=corner)
