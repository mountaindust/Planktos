'''The immersed mesh must lie inside the domain.

Environment._check_ibmesh_in_domain runs before any state changes in
Swarm.move, Environment.move_swarms and calculate_FTLE. It refuses, with
ValueError, a mesh with a vertex outside [0, L] on any axis (in any frame of a
moving mesh), and a mesh with a vertex on or within 2**-20*L of a periodic
boundary. A mesh may touch a noflux or zero boundary, within the same tolerance,
which absorbs float32 rounding of a mesh read from an STL file.

The result is cached on the mesh array, L and the boundary types; these tests
also pin that each of those, and an in-place shift by
shift_ibmesh_to_match_LLC, makes the check run again.
'''

import numpy as np
import pytest

import planktos
import planktos._environment as _env_mod


L = 10.0
TOL = 2.0**-20 * L


def _envir(x_bndry='noflux', y_bndry='noflux', dim=2):
    if dim == 2:
        return planktos.Environment(Lx=L, Ly=L, x_bndry=x_bndry,
                                    y_bndry=y_bndry,
                                    flow=[np.zeros((5, 5)), np.zeros((5, 5))])
    zeros = np.zeros((5, 5, 5))
    return planktos.Environment(Lx=L, Ly=L, Lz=L, x_bndry=x_bndry,
                                y_bndry=y_bndry, z_bndry='noflux',
                                flow=[zeros, zeros.copy(), zeros.copy()])


def _seg(x0, y0, x1, y1):
    return np.array([[[x0, y0], [x1, y1]]], dtype=float)


def _swarm(envir):
    D = len(envir.L)
    s = planktos.Swarm(swarm_size=1, envir=envir,
                       init=np.array([[5.0]*D]), seed=1)
    s.shared_props['cov'] = np.zeros((D, D))
    s.shared_props['mu'] = np.array([0.5] + [0.0]*(D-1))
    return s


def _set_static(envir, mesh):
    envir.ibmesh = mesh
    envir.max_meshpt_dist = np.linalg.norm(
        mesh[:, 1, :] - mesh[:, 0, :], axis=1).max()


# --------------------------------------------------------------------------- #
#                           refused configurations                            #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize('mesh, side', [
    (_seg(9.0, 4.0, 10.3, 4.0), 'x = 10'),
    (_seg(-0.2, 4.0, 1.0, 4.0), 'x = 0'),
    (_seg(4.0, 9.0, 4.0, 10.5), 'y = 10'),
])
def test_static_2D_vertex_outside_is_refused(mesh, side):
    envir = _envir()
    _set_static(envir, mesh)
    s = _swarm(envir)
    with pytest.raises(ValueError, match='extends past the domain boundary ' + side):
        s.move(0.1, silent=True)


def test_static_3D_vertex_outside_is_refused():
    envir = _envir(dim=3)
    envir.ibmesh = np.array([[[4., 4., 4.], [6., 4., 4.], [5., 6., 10.2]]])
    envir.max_meshpt_dist = 7.0
    s = _swarm(envir)
    with pytest.raises(ValueError, match='z = 10 by 0.2'):
        s.move(0.1, silent=True)


def test_moving_mesh_whose_later_frame_leaves_is_refused():
    envir = _envir()
    frame0 = _seg(4.0, 2.0, 4.0, 3.0)[0]
    frame1 = frame0.copy()
    frame2 = frame0 + np.array([6.5, 0.0])      # x = 10.5 in the last frame
    envir.ibmesh = np.stack([frame0[None], frame1[None], frame2[None]])
    envir.ibmesh_times = np.array([0.0, 1.0, 2.0])
    s = _swarm(envir)
    with pytest.raises(ValueError, match='x = 10 by 0.5'):
        s.move(0.1, silent=True)


@pytest.mark.parametrize('offset', [0.0, 1e-12, 0.5*TOL])
@pytest.mark.parametrize('side', ['low', 'high'])
def test_vertex_on_or_near_a_periodic_boundary_is_refused(offset, side):
    envir = _envir(x_bndry='periodic')
    x = offset if side == 'low' else L - offset
    _set_static(envir, _seg(x, 4.0, 5.0, 4.0))
    s = _swarm(envir)
    with pytest.raises(ValueError, match='reaches the periodic boundary'):
        s.move(0.1, silent=True)


def test_periodic_on_one_side_only():
    # x periodic on the high side only: touching the low (zero) side is fine,
    #   touching the high side is refused.
    envir = _envir(x_bndry=('zero', 'periodic'))
    _set_static(envir, _seg(0.0, 4.0, 5.0, 4.0))
    s = _swarm(envir)
    s.move(0.1, silent=True)
    _set_static(envir, _seg(5.0, 4.0, L, 4.0))
    with pytest.raises(ValueError, match='periodic boundary x = 10'):
        s.move(0.1, silent=True)


def test_mesh_clear_of_a_periodic_boundary_is_accepted():
    envir = _envir(x_bndry='periodic')
    _set_static(envir, _seg(4.0*TOL, 4.0, L - 4.0*TOL, 4.0))
    _swarm(envir).move(0.1, silent=True)


# --------------------------------------------------------------------------- #
#                          accepted configurations                            #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize('bndry', ['noflux', 'zero'])
def test_touching_a_noflux_or_zero_boundary_is_accepted(bndry):
    envir = _envir(x_bndry=bndry, y_bndry=bndry)
    # a wall spanning the domain, floor to ceiling, and one along the floor
    _set_static(envir, np.concatenate([_seg(3.0, 0.0, 3.0, L),
                                       _seg(0.0, 0.0, L, 0.0)]))
    _swarm(envir).move(0.1, silent=True)


def test_float32_overshoot_of_a_noflux_boundary_is_accepted():
    # The size of example 14's float32 cylinder overshooting Lz = 0.2 by 3e-9.
    envir = _envir(dim=3)
    over = 1.5e-8 * L
    envir.ibmesh = np.array([[[4., 4., 0. - over], [6., 4., 0.],
                              [5., 6., L + over]]])
    envir.max_meshpt_dist = 11.0
    _swarm(envir).move(0.1, silent=True)


# --------------------------------------------------------------------------- #
#                     a refused step changes nothing                          #
# --------------------------------------------------------------------------- #

def _state(envir, s):
    return (envir.time, list(envir.time_history), len(s.pos_history),
            np.asarray(s.positions).copy(), np.asarray(s.velocities).copy())


def _assert_same(a, b):
    assert a[0] == b[0] and a[1] == b[1] and a[2] == b[2]
    np.testing.assert_array_equal(a[3], b[3])
    np.testing.assert_array_equal(a[4], b[4])


def test_refused_move_leaves_state_unchanged():
    envir = _envir()
    s = _swarm(envir)
    s.move(0.1, silent=True)                    # no mesh yet: moves
    _set_static(envir, _seg(9.0, 4.0, 10.3, 4.0))
    before = _state(envir, s)
    with pytest.raises(ValueError):
        s.move(0.1, silent=True)
    _assert_same(_state(envir, s), before)


def test_refused_move_swarms_leaves_state_unchanged():
    envir = _envir()
    s1 = _swarm(envir)
    s2 = _swarm(envir)
    envir.move_swarms(0.1, silent=True)
    _set_static(envir, _seg(9.0, 4.0, 10.3, 4.0))
    before = [_state(envir, s) for s in (s1, s2)]
    with pytest.raises(ValueError):
        envir.move_swarms(0.1, silent=True)
    for s, b in zip((s1, s2), before):
        _assert_same(_state(envir, s), b)


def test_calculate_FTLE_refuses_before_making_its_swarm():
    envir = _envir()
    _set_static(envir, _seg(9.0, 4.0, 10.3, 4.0))
    with pytest.raises(ValueError, match='extends past the domain boundary'):
        envir.calculate_FTLE(grid_dim=(4, 4), T=0.02, dt=0.01)
    assert envir.swarms == []
    assert envir.time == 0


def test_checked_with_ib_collisions_off():
    # A mesh outside the domain is a configuration error even when no swarm
    #   collides with it this step.
    envir = _envir()
    _set_static(envir, _seg(9.0, 4.0, 10.3, 4.0))
    s = _swarm(envir)
    with pytest.raises(ValueError):
        s.move(0.1, ib_collisions=None, silent=True)


# --------------------------------------------------------------------------- #
#                                  the cache                                  #
# --------------------------------------------------------------------------- #

@pytest.fixture
def bound_calls(monkeypatch):
    calls = []
    real = _env_mod._vertex_bounds

    def counting(mesh):
        calls.append(1)
        return real(mesh)
    monkeypatch.setattr(_env_mod, '_vertex_bounds', counting)
    return calls


def test_check_runs_once_per_configuration(bound_calls):
    envir = _envir()
    _set_static(envir, _seg(3.0, 4.0, 5.0, 4.0))
    s = _swarm(envir)
    s.move(0.1, silent=True)
    s.move(0.1, silent=True)
    assert len(bound_calls) == 1
    # a new mesh array
    _set_static(envir, _seg(3.0, 4.0, 5.0, 6.0))
    s.move(0.1, silent=True)
    assert len(bound_calls) == 2


def test_new_boundary_types_rerun_the_check():
    envir = _envir()
    _set_static(envir, _seg(0.0, 4.0, 5.0, 4.0))     # touches x = 0
    s = _swarm(envir)
    s.move(0.1, silent=True)                         # noflux: accepted
    envir.set_boundary_conditions('periodic', 'noflux')
    with pytest.raises(ValueError, match='periodic boundary x = 0'):
        s.move(0.1, silent=True)


def test_new_domain_length_reruns_the_check():
    envir = _envir()
    _set_static(envir, _seg(3.0, 4.0, 9.0, 4.0))
    s = _swarm(envir)
    s.move(0.1, silent=True)
    envir.L = [8.0, L]
    with pytest.raises(ValueError, match='x = 8 by 1'):
        s.move(0.1, silent=True)


def test_shift_ibmesh_to_match_LLC_reruns_the_check():
    envir = _envir()
    _set_static(envir, _seg(1.0, 4.0, 5.0, 4.0))
    s = _swarm(envir)
    s.move(0.1, silent=True)
    envir.flow.fluid_domain_LLC = (2.0, 0.0)         # shifts x by -2, in place
    mesh = envir.ibmesh
    envir.shift_ibmesh_to_match_LLC()
    assert envir.ibmesh is mesh
    with pytest.raises(ValueError, match='x = 0 by 1'):
        s.move(0.1, silent=True)
