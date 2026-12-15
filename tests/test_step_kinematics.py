'''The velocity and acceleration a step records.

velocities is each agent's velocity at the end of its most recent step: the
model's end velocity, modified by whatever boundary the agent rests against
then. accelerations is the change in velocities over the step, divided by dt.

The model's end velocity. A second-order model stepped by
motion.Euler_brownian_motion with an ode takes the Taylor step
x0 + dt*v0 + dt**2/2*a0, whose end velocity v0 + dt*a0 the next step starts
from, so the recorded velocity integrates dv/dt = a. The defect these tests
pin: move recorded the step's mean velocity (x1 - x0)/dt = v0 + dt/2*a0
instead, so velocity grew at half the rate the ODE gives, by an error that
does not shrink with dt; and a swarm drift mu, added to dx/dt, was handed back
to the ODE inside its velocity state and grew by mu every step.

At boundaries. An agent stuck to an element moves with it; an agent resting
against elements or noflux walls keeps the part of its velocity that does not
press into them. The defects these tests pin: a sliding agent recorded its
mean velocity over the step, which includes the part of the step spent moving
toward the element; a stuck agent recorded the same, not the element's
velocity; and an agent at a noflux wall recorded a zero normal velocity but an
acceleration that was not the change in its velocity.

Every setup here has zero diffusion and an exact or converging answer.
'''

import contextlib
import io
import warnings

import numpy as np
import numpy.ma as ma
import pytest

import planktos
from planktos import _ibc, motion

from _ib_harness import POS_ATOL, assert_acceleration_is_velocity_change


def _second_order(accel):
    '''An ode with dx/dt = v and dv/dt = accel(x, v), for Euler_brownian_motion.'''
    def ode(t, x):
        N = x.shape[0]//2
        return ma.concatenate((x[N:], accel(x[:N], x[N:])))
    return ode


class _OdeSwarm(planktos.Swarm):
    '''Steps the whole swarm with self.ode through Euler_brownian_motion.'''
    def apply_agent_model(self, dt):
        return motion.Euler_brownian_motion(self, dt, ode=self.ode,
                                            sigma=np.zeros((2, 2)))


def _ode_swarm(ode, init, velocities, L=1000.0):
    envir = planktos.Environment(Lx=L, Ly=L)
    swrm = _OdeSwarm(swarm_size=len(init), envir=envir, init=np.asarray(init, float),
                     seed=1)
    swrm.ode = ode
    swrm.velocities[:] = velocities
    return swrm


def _run(swrm, dt, T):
    for _ in range(int(round(T/dt))):
        swrm.move(dt, silent=True)


# --------------------------------------------------------------------------- #
#                 the end velocity of Euler_brownian_motion                   #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize('dt', [0.1, 0.01])
def test_constant_acceleration_is_exact(dt):
    # Falling from rest under a = (0, -1): the Taylor step is exact for
    # constant acceleration, so at t = 1, v = (0, -1) and the drop is 1/2. The
    # mean-velocity recording gave v_y = -0.5 and a drop near 0.26 at every dt.
    g = np.array([0.0, -1.0])
    swrm = _ode_swarm(_second_order(lambda x, v: np.tile(g, (x.shape[0], 1))),
                      [[500., 900.]], 0.0)
    _run(swrm, dt, 1.0)
    assert np.allclose(np.asarray(swrm.velocities), [[0., -1.]], rtol=0, atol=1e-12)
    assert np.allclose(np.asarray(swrm.positions), [[500., 899.5]], rtol=0, atol=1e-10)


def test_linear_drag_velocity_converges_at_first_order():
    # dv/dt = -k(v - u) with constant u: v(T) = u + (v0 - u) exp(-kT). The
    # recorded velocity is an explicit Euler solution, so its error at T halves
    # with dt.
    k, u, v0, T = 2.0, np.array([1.0, -0.5]), np.array([-1.0, 2.0]), 1.0
    exact = u + (v0 - u)*np.exp(-k*T)
    errs = []
    for dt in [0.05, 0.025, 0.0125]:
        swrm = _ode_swarm(_second_order(lambda x, v: -k*(v - u)), [[500., 500.]], v0)
        _run(swrm, dt, T)
        errs.append(np.abs(np.asarray(swrm.velocities[0]) - exact).max())
    ratios = np.array(errs[:-1])/np.array(errs[1:])
    assert np.all((ratios > 1.9) & (ratios < 2.1)), (errs, ratios)
    assert errs[-1] < 0.01


def test_tracer_ode_records_the_fluid_velocity():
    # tracer_particles has dx/dt = u and dv/dt = 0, and never reads the
    # velocity state. The end velocity is dx/dt at the end of the step, u,
    # whatever the velocities held before.
    envir = planktos.Environment(Lx=50, Ly=50,
                                 flow=[np.full((5, 5), 3.0), np.full((5, 5), -1.0)])

    class Tracer(planktos.Swarm):
        def apply_agent_model(self, dt):
            return motion.Euler_brownian_motion(
                self, dt, ode=motion.tracer_particles(self), sigma=np.zeros((2, 2)))

    swrm = Tracer(swarm_size=2, envir=envir, init=np.array([[20., 20.]]*2), seed=1)
    swrm.velocities[:] = 0.0
    for _ in range(3):
        swrm.move(0.1, silent=True)
        assert np.allclose(np.asarray(swrm.velocities), [[3., -1.]]*2, rtol=0, atol=1e-12)


def test_mu_with_acceleration_rows_records_the_end_velocity():
    # With no ode, a 2N-row mu gives velocity rows then acceleration rows, and
    # the step is the same Taylor step.
    envir = planktos.Environment(Lx=100, Ly=100)
    vel, acc, dt = np.array([[1.0, 2.0]]), np.array([[-4.0, 0.5]]), 0.5

    class TwoRowMu(planktos.Swarm):
        def apply_agent_model(self, dt):
            return motion.Euler_brownian_motion(self, dt, mu=np.vstack((vel, acc)),
                                                sigma=np.zeros((2, 2)))

    swrm = TwoRowMu(swarm_size=1, envir=envir, init=np.array([[50., 50.]]), seed=1)
    swrm.move(dt, silent=True)
    assert np.allclose(np.asarray(swrm.velocities), vel + dt*acc, rtol=0, atol=1e-12)
    assert np.allclose(np.asarray(swrm.positions), 50 + dt*vel + dt**2/2*acc,
                       rtol=0, atol=1e-12)


# --------------------------------------------------------------------------- #
#                     a drift added to an ode's dx/dt                         #
# --------------------------------------------------------------------------- #

def _coasting_swarm_with_drift():
    # dx/dt = v + mu, dv/dt = 0, with mu = (1, 0) and v = 0.
    swrm = _ode_swarm(_second_order(lambda x, v: np.zeros_like(v)),
                      [[500., 500.], [400., 400.]], 0.0)
    swrm.shared_props['mu'] = np.array([1.0, 0.0])
    return swrm


def test_drift_is_recorded_but_not_fed_back_into_the_ode():
    # The recorded velocity is the agent's motion, v + mu = (1, 0), every
    # step. The mean-velocity recording handed it back to the ODE as v, so the
    # velocity read 1, 2, 3, ... and the steps lengthened to match.
    swrm = _coasting_swarm_with_drift()
    for _ in range(5):
        x0 = np.asarray(swrm.positions).copy()
        swrm.move(0.1, silent=True)
        assert np.allclose(np.asarray(swrm.velocities), [[1., 0.]]*2, rtol=0, atol=1e-12)
        assert np.allclose(np.asarray(swrm.positions) - x0, [[0.1, 0.]]*2,
                           rtol=0, atol=1e-12)


def test_a_released_agent_starts_from_the_velocity_given():
    # A released agent's velocity is its ODE state as given, with no drift to
    # take out of it: released at v = (2, 0), it moves at v + mu = (3, 0).
    swrm = _coasting_swarm_with_drift()
    swrm.move(0.1, silent=True)
    swrm.retire(0)
    swrm.release(0, [[500., 500.]], velocities=[[2., 0.]])
    swrm.move(0.1, silent=True)
    assert np.allclose(np.asarray(swrm.velocities), [[3., 0.], [1., 0.]], rtol=0, atol=1e-12)
    assert np.allclose(np.asarray(swrm.positions[0]), [500.3, 500.], rtol=0, atol=1e-12)


def _sinking_drag_swarm(state, mesh=None):
    # dx/dt = v + mu and dv/dt = -2v, with a sinking drift mu = (0, -1), on a
    #   noflux floor y = 0 or, given a mesh, on the floor element y = 5.
    y = 0.0 if mesh is None else 5.0 + 1e-6
    envir = planktos.Environment(Lx=10, Ly=10, y_bndry='noflux')
    if mesh is not None:
        envir.ibmesh = np.asarray(mesh, float)
        envir.max_meshpt_dist = 6.0
    swrm = _OdeSwarm(swarm_size=1, envir=envir, init=np.array([[5., y]]), seed=1)
    swrm.ode = _second_order(lambda x, v: -2.0*v)
    swrm.velocities[:] = state
    swrm.shared_props['mu'] = np.array([0., -1.])
    return swrm


@pytest.mark.parametrize('on', ['wall', 'element'])
def test_a_drift_held_against_a_boundary_releases_nothing_when_it_stops(on):
    # The boundary absorbs the drift pressing the agent into it. When the
    #   drift stops, the agent stays where it is: the ODE's velocity state
    #   was never charged with the blocked drift.
    swrm = _sinking_drag_swarm(0.0, None if on == 'wall' else [[[2., 5.], [8., 5.]]])
    for _ in range(3):
        swrm.move(0.1, ib_collisions='sliding', silent=True)
    y = float(swrm.positions[0, 1])
    swrm.shared_props['mu'] = np.array([0., 0.])
    for _ in range(3):
        swrm.move(0.1, ib_collisions='sliding', silent=True)
        assert np.allclose(np.asarray(swrm.velocities[0]), 0., rtol=0, atol=1e-12)
        assert abs(float(swrm.positions[0, 1]) - y) < 1e-4


def test_the_ODE_state_of_an_agent_held_by_a_drift_evolves_freely():
    # The ODE's own velocity points away from the floor: (0, 0.5), decaying by
    #   the factor 1 - 2*dt = 0.8 each step. The drift holds the agent on the
    #   floor meanwhile. When the drift stops, the agent rises at the state's
    #   current value.
    swrm = _sinking_drag_swarm([0., 0.5])
    for _ in range(4):
        swrm.move(0.1, silent=True)
        assert float(swrm.positions[0, 1]) == 0.0
        assert np.array_equal(np.asarray(swrm.velocities[0]), [0., 0.])
    swrm.shared_props['mu'] = np.array([0., 0.])
    swrm.move(0.1, silent=True)
    assert np.allclose(np.asarray(swrm.velocities[0]), [0., 0.5*0.8**5], rtol=0, atol=1e-12)


# --------------------------------------------------------------------------- #
#             when the end velocity is not used: the displacement             #
# --------------------------------------------------------------------------- #

def test_a_model_that_changes_the_returned_array_gets_the_displacement_and_one_warning():
    g = np.array([0.0, -1.0])
    ode = _second_order(lambda x, v: np.tile(g, (x.shape[0], 1)))

    class Shifted(planktos.Swarm):
        def apply_agent_model(self, dt):
            new = motion.Euler_brownian_motion(self, dt, ode=ode, sigma=np.zeros((2, 2)))
            return new + np.array([0.01, 0.0])

    swrm = Shifted(swarm_size=1, envir=planktos.Environment(Lx=1000, Ly=1000),
                   init=np.array([[500., 900.]]), seed=1)
    swrm.velocities[:] = 0.0
    with pytest.warns(RuntimeWarning, match='Euler_brownian_motion') as rec:
        for _ in range(3):
            x0 = np.asarray(swrm.positions).copy()
            swrm.move(0.1, silent=True)
            assert np.allclose(np.asarray(swrm.velocities),
                               (np.asarray(swrm.positions) - x0)/0.1, rtol=0, atol=1e-12)
    assert len([w for w in rec if 'Euler_brownian_motion' in str(w.message)]) == 1


def test_a_step_of_given_positions_hands_over_no_end_velocity():
    # Euler_brownian_motion called with positions is part of a custom model;
    # move records the displacement and does not warn.
    g = np.array([0.0, -1.0])
    ode = _second_order(lambda x, v: np.tile(g, (x.shape[0], 1)))

    class Explicit(planktos.Swarm):
        def apply_agent_model(self, dt):
            return motion.Euler_brownian_motion(
                self, dt, positions=self.positions, velocities=self.velocities,
                ode=ode, sigma=np.zeros((2, 2)))

    swrm = Explicit(swarm_size=1, envir=planktos.Environment(Lx=1000, Ly=1000),
                    init=np.array([[500., 900.]]), seed=1)
    swrm.velocities[:] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        swrm.move(0.1, silent=True)
    assert np.allclose(np.asarray(swrm.velocities), [[0., -0.05]], rtol=0, atol=1e-12)


# --------------------------------------------------------------------------- #
#        inertial_particles through move and through calculate_FTLE          #
# --------------------------------------------------------------------------- #
# Solid-body rotation about the domain's center, which the fluid grid's linear
# interpolation reproduces exactly. Neutrally buoyant particles (R = 2/3, so
# gravity drops out) with diam chosen so that the drag rate R/St is 2.

_W, _C = 1.0, 5.0
_INERTIAL = dict(diam=2*np.sqrt(1.5), R=2/3)


def _rotation_envir():
    x = np.linspace(0, 10, 11)
    X, Y = np.meshgrid(x, x, indexing='ij')
    envir = planktos.Environment(Lx=10, Ly=10, rho=1.0, mu=1.0, char_L=1.0,
                                 flow=[-_W*(Y - _C), _W*(X - _C)])
    envir.U = 1.0
    return envir


class _InertialSwarm(planktos.Swarm):
    def apply_agent_model(self, dt):
        return motion.Euler_brownian_motion(self, dt, ode=motion.inertial_particles(self),
                                            sigma=np.zeros((2, 2)))


def _quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return fn(*args, **kwargs)


def _ftle_rk45(dt, T):
    '''The FTLE working Swarm after RK45 integration of inertial_particles.'''
    return _quiet(_rotation_envir().calculate_FTLE, grid_dim=(5, 5), T=T, dt=dt,
                  ode_gen=motion.inertial_particles, props=_INERTIAL)[0]


def _moved(init, dt, T):
    swrm = _InertialSwarm(swarm_size=len(init), envir=_rotation_envir(), init=init, seed=1)
    swrm.shared_props.update(_INERTIAL)
    _quiet(_run, swrm, dt, T)
    return swrm


def test_inertial_particles_through_move_converge_to_the_RK45_path():
    # Agents within 3.5 of the center stay in the domain through T = 1.
    T, errs = 1.0, []
    for dt in [0.1, 0.05, 0.025]:
        ref = _ftle_rk45(dt, T)
        init = np.asarray(ref.pos_history[0])
        keep = np.hypot(*(init - _C).T) < 3.5
        swrm = _moved(init[keep], dt, T)
        errs.append(max(
            np.abs(np.asarray(swrm.velocities) - np.asarray(ref.velocities)[keep]).max(),
            np.abs(np.asarray(swrm.positions) - np.asarray(ref.positions)[keep]).max()))
    ratios = np.array(errs[:-1])/np.array(errs[1:])
    assert np.all((ratios > 1.9) & (ratios < 2.1)), (errs, ratios)
    assert errs[-1] < 0.02


def test_FTLE_on_a_supplied_swarm_records_the_same_velocity_as_move():
    # calculate_FTLE(swrm=...) steps apply_agent_model in its own loop, which
    # takes the end velocity just as move does. That loop counts time by
    #   accumulating dt, so dt is dyadic to make its step count exactly T/dt.
    dt, T = 0.0625, 0.5
    swrm = _InertialSwarm(swarm_size=1, envir=_rotation_envir(), seed=1)
    swrm.shared_props.update(_INERTIAL)
    envir = swrm.envir
    working = _quiet(envir.calculate_FTLE, grid_dim=(5, 5), T=T, dt=dt, swrm=swrm)[0]
    init = np.asarray(working.pos_history[0])
    moved = _moved(init, dt, T)
    live = ~ma.getmaskarray(working.positions[:, 0])
    assert np.array_equal(live, ~ma.getmaskarray(moved.positions[:, 0]))
    assert np.allclose(np.asarray(working.velocities)[live],
                       np.asarray(moved.velocities)[live], rtol=0, atol=1e-12)


def test_FTLE_tracer_path_records_velocity():
    # The default (tracer) FTLE integrates a first-order ODE with no velocity
    # state; the working Swarm's velocity is the displacement over the last
    # step, close to the fluid velocity where each agent ended.
    dt, T = 0.01, 1.0
    envir = _rotation_envir()
    working = _quiet(envir.calculate_FTLE, grid_dim=(5, 5), T=T, dt=dt)[0]
    live = ~ma.getmaskarray(working.positions[:, 0])
    end = np.asarray(working.positions)[live]
    u_end = np.column_stack((-_W*(end[:, 1] - _C), _W*(end[:, 0] - _C)))
    start = np.asarray(working.pos_history[0])[live]
    u_start = np.column_stack((-_W*(start[:, 1] - _C), _W*(start[:, 0] - _C)))
    assert np.abs(np.asarray(working.velocities)[live] - u_end).max() < 0.05
    assert np.abs(u_start - u_end).max() > 1.0


# --------------------------------------------------------------------------- #
#               _ibc._admissible_velocity: the projection                     #
# --------------------------------------------------------------------------- #

def _admissible(v, normals, speeds=None):
    normals = np.atleast_2d(np.asarray(normals, float))
    normals = normals/np.linalg.norm(normals, axis=1, keepdims=True)
    if speeds is None:
        speeds = np.zeros_like(normals)
    return _ibc._admissible_velocity(np.asarray(v, float), normals, speeds)


def test_one_contact_removes_only_a_normal_part_pressing_in():
    assert np.allclose(_admissible([1., -2.], [[0., 1.]]), [1., 0.], rtol=0, atol=1e-15)
    assert np.allclose(_admissible([1., 2.], [[0., 1.]]), [1., 2.], rtol=0, atol=1e-15)
    # A slanted contact: v = (2, -2) against n = (-1, 3)/sqrt(10) keeps its
    #   part along the tangent (3, 1)/sqrt(10).
    assert np.allclose(_admissible([2., -2.], [[-1., 3.]]), [1.2, 0.4], rtol=0, atol=1e-14)


def test_a_static_2D_corner_pressed_into_gives_zero():
    corner = [[0., 1.], [1., 0.]]
    assert np.allclose(_admissible([-1., -3.], corner), [0., 0.], rtol=0, atol=1e-15)
    # Pressing into one wall of the corner only: slide along that wall.
    assert np.allclose(_admissible([-1., 3.], corner), [0., 3.], rtol=0, atol=1e-15)
    # The concave corner of a V with arms at 45 degrees.
    V = [[1., 1.], [-1., 1.]]
    assert np.allclose(_admissible([0.5, -4.], V), [0., 0.], rtol=0, atol=1e-15)


def test_a_3D_fold_keeps_the_part_along_the_fold_line():
    # Two planes meeting along the x axis, as a valley.
    fold = [[0., -1., 1.], [0., 1., 1.]]
    assert np.allclose(_admissible([3., 0., -2.], fold), [3., 0., 0.], rtol=0, atol=1e-14)
    assert np.allclose(_admissible([3., 0.5, -2.], fold), [3., 0., 0.], rtol=0, atol=1e-14)
    # A 3D vertex of three planes pressed into: nothing is left.
    vertex = [[1., 0., 1.], [-1., 0., 1.], [0., 1., 1.]]
    assert np.allclose(_admissible([0., -1., -5.], vertex), [0., 0., 0.], rtol=0, atol=1e-14)


def test_a_moving_contact_uses_the_relative_velocity():
    # A floor rising at 0.5: an agent at rest is carried up with it, and one
    #   rising faster leaves it.
    n, u = [[0., 1.]], [[0., 0.5]]
    assert np.allclose(_admissible([1., 0.], n, u), [1., 0.5], rtol=0, atol=1e-15)
    assert np.allclose(_admissible([1., 1.], n, u), [1., 1.], rtol=0, atol=1e-15)
    # A wall moving sideways along its own plane does not drag the agent.
    assert np.allclose(_admissible([1., -1.], n, [[3., 0.]]), [1., 0.], rtol=0, atol=1e-15)


@pytest.mark.parametrize('D', [2, 3])
def test_the_projection_is_admissible_and_nearest(D):
    # Random contacts sharing an admissible point x0, so the admissible set is
    #   not empty. No admissible velocity sampled at random is closer to v than
    #   the result.
    rng = np.random.default_rng(20261214 + D)
    for _ in range(200):
        k = rng.integers(1, D + 1)
        N = rng.normal(size=(k, D))
        N /= np.linalg.norm(N, axis=1, keepdims=True)
        x0 = rng.normal(size=D)
        U = rng.normal(size=(k, D))
        # Shift each u_c along n_c so that (x0 - u_c).n_c >= 0.
        U += (np.einsum('ij,ij->i', U - x0, N) + rng.uniform(0, 1, k))[:, None]*N
        v = rng.normal(scale=3, size=D)
        x = _ibc._admissible_velocity(v, N, U)
        slack = np.einsum('ij,ij->i', x - U, N)
        assert slack.min() >= -1e-9
        # Samples near x, near x0, and x0 itself, which is admissible.
        samples = np.concatenate((x + rng.normal(scale=0.3, size=(2000, D)),
                                  x0 + rng.normal(scale=1.0, size=(2000, D)),
                                  x0[None, :]))
        ok = np.all(np.einsum('sj,ij->si', samples, N)
                    - np.einsum('ij,ij->i', U, N) >= 0, axis=1)
        assert np.linalg.norm(samples[ok] - v, axis=1).min() >= np.linalg.norm(x - v) - 1e-12


# --------------------------------------------------------------------------- #
#                  the velocity at a boundary: exact values                   #
# --------------------------------------------------------------------------- #
# One agent with a constant drift takes one step of length 1, so the model's
#   end velocity v* is the drift.

class _DriftSwarm(planktos.Swarm):
    '''A swarm moved by a constant drift, set per agent in self.drift.'''
    def apply_agent_model(self, dt):
        return self.positions + self.drift*dt


def _drift_swarm(init, drift, mesh=None, times=None, bndry=None, L=10.0):
    init = np.atleast_2d(np.asarray(init, float))
    D = init.shape[1]
    bndry = bndry or ['noflux']*D
    kw = dict(Lx=L, Ly=L, x_bndry=bndry[0], y_bndry=bndry[1])
    if D == 3:
        kw.update(Lz=L, z_bndry=bndry[2])
    envir = planktos.Environment(**kw)
    if mesh is not None:
        mesh = np.asarray(mesh, float)
        envir.ibmesh = mesh
        if times is not None:
            envir.ibmesh_times = np.asarray(times, float)
        envir.max_meshpt_dist = float(np.linalg.norm(
            np.roll(mesh, -1, axis=-2) - mesh, axis=-1).max())
    swrm = _DriftSwarm(swarm_size=len(init), envir=envir, init=init, seed=1)
    swrm.drift = np.atleast_2d(np.asarray(drift, float))
    return swrm


def _step(swrm, ib='sliding', dt=1.0):
    '''One move of length dt. Returns the position, velocity and
    ib_collision_idx of agent 0, and checks the acceleration.'''
    v_prev = swrm.velocities.copy()
    swrm.move(dt, ib_collisions=ib, silent=True)
    assert_acceleration_is_velocity_change(swrm, v_prev, dt)
    return (np.asarray(swrm.positions[0]), np.asarray(swrm.velocities[0]),
            int(swrm.ib_collision_idx[0]))


_FLOOR = [[[2., 5.], [8., 5.]]]


def test_a_sticky_hit_on_a_static_element_records_zero():
    pos, vel, idx = _step(_drift_swarm([5., 7.], [1., -4.], _FLOOR), 'sticky')
    assert np.allclose(pos, [5.5, 5.], atol=POS_ATOL)
    assert np.array_equal(vel, [0., 0.])
    assert idx == 0


def test_a_sticky_hit_on_a_moving_element_records_its_material_velocity():
    # The floor's left end rises at 0.5 and its right end at 1.5, so its
    #   midpoint rises at 1. The agent meets the midpoint at t = 0.6, at
    #   y = 5.6, and rides it to y = 6.
    mesh = [_FLOOR, [[[2., 5.5], [8., 6.5]]]]
    pos, vel, idx = _step(_drift_swarm([5., 8.], [0., -4.], mesh, [0., 1.]), 'sticky')
    assert np.allclose(pos, [5., 6.], atol=POS_ATOL)
    assert np.allclose(vel, [0., 1.], rtol=0, atol=1e-4)
    assert idx == 0


def test_a_slide_ending_on_a_static_element_loses_the_normal_part():
    # The element's normal is (-1, 3)/sqrt(10). The agent meets it at
    #   (5.75, 5.25) at t = 0.875 and slides to (5.9, 5.3); the drift (2, -2)
    #   keeps its tangential part (1.2, 0.4).
    mesh = [[[2., 4.], [8., 6.]]]
    pos, vel, idx = _step(_drift_swarm([4., 7.], [2., -2.], mesh))
    assert np.allclose(pos, [5.9, 5.3], atol=POS_ATOL)
    assert np.allclose(vel, [1.2, 0.4], rtol=0, atol=1e-12)
    assert idx == 0


def test_a_slide_on_a_moving_element_keeps_the_velocity_relative_to_it():
    # A floor of 16 elements, listed in shuffled order, rises and tilts: the
    #   point at x moves straight up at u(x) = 0.5 + (x - 2)/6, from y = 5 to
    #   y = 5 + u(x). Each agent lands on it and slides, ending on the floor
    #   with the part of its drift relative to the floor's local velocity
    #   that presses into it removed. u differs from element to element, so
    #   the element each contact names decides the answer.
    xs = np.linspace(2., 8., 17)
    rise = 0.5 + (xs - 2)/6
    start = np.stack((np.column_stack((xs[:-1], np.full(16, 5.))),
                      np.column_stack((xs[1:], np.full(16, 5.)))), axis=1)
    end = np.stack((np.column_stack((xs[:-1], 5 + rise[:-1])),
                    np.column_stack((xs[1:], 5 + rise[1:]))), axis=1)
    order = np.random.default_rng(1).permutation(16)
    swrm = _drift_swarm([[3.1, 7.], [6.2, 8.], [4.3, 8.]],
                        [[1., -4.], [-1., -4.], [0.5, -4.]],
                        np.stack([start[order], end[order]]), [0., 1.])
    v_prev = swrm.velocities.copy()
    swrm.move(1.0, ib_collisions='sliding', silent=True)
    assert_acceleration_is_velocity_change(swrm, v_prev, 1.0)
    n = np.array([-1/6, 1.])/np.hypot(1/6, 1.)
    for k in range(3):
        x, y = np.asarray(swrm.positions[k])
        assert 0 <= y - (5 + 0.5 + (x - 2)/6) < 10*POS_ATOL
        u = np.array([0., 0.5 + (x - 2)/6])
        v_rel = swrm.drift[k] - u
        expected = u + v_rel - min(0., np.dot(v_rel, n))*n
        assert np.allclose(np.asarray(swrm.velocities[k]), expected, rtol=0, atol=1e-6)


def test_a_slide_off_an_element_end_keeps_the_drift():
    # The agent meets the short floor at x = 11/3, slides off its end at
    #   x = 4 and leaves along its drift.
    pos, vel, idx = _step(_drift_swarm([3., 6.], [2., -3.], [[[2., 5.], [4., 5.]]]))
    assert pos[1] < 5 and pos[0] > 4
    assert np.array_equal(vel, [2., -3.])
    assert idx == 0


def test_a_slide_into_a_concave_corner_records_zero():
    V = [[[3., 7.], [5., 5.]], [[5., 5.], [7., 7.]]]
    pos, vel, idx = _step(_drift_swarm([4.6, 6.5], [0.5, -4.], V))
    assert np.allclose(pos, [5., 5.], atol=10*POS_ATOL)
    assert np.allclose(vel, [0., 0.], rtol=0, atol=1e-12)
    assert idx == 0


def test_an_agent_at_a_noflux_wall_keeps_the_tangential_part():
    swrm = _drift_swarm([5., 1.], [1., -2.])
    # The impact step, and a step pressing on into the wall.
    for x in [6., 7.]:
        pos, vel, _ = _step(swrm)
        assert np.allclose(pos, [x, 0.], rtol=0, atol=1e-12)
        assert np.array_equal(vel, [1., 0.])
    # Leaving the wall.
    swrm.drift[:] = [1., 2.]
    pos, vel, _ = _step(swrm)
    assert np.allclose(pos, [8., 2.], rtol=0, atol=1e-12)
    assert np.array_equal(vel, [1., 2.])


def test_an_agent_stopped_between_an_element_and_a_noflux_floor_records_zero():
    # A post standing on the floor at x = 5. The agent passes under its foot,
    #   is clamped to the floor, and is stopped by the post.
    post = [[[5., 0.], [5., 3.]]]
    pos, vel, idx = _step(_drift_swarm([3., 0.5], [3., -1.], post))
    assert pos[0] <= 5 and np.allclose(pos, [5., 0.], atol=POS_ATOL)
    assert np.array_equal(vel, [0., 0.])
    assert idx == 0


@pytest.mark.parametrize('ib', ['sliding', 'sticky'])
def test_an_agent_reaching_a_ramp_foot_along_a_noflux_floor(ib):
    # A ramp rising at 30 degrees from its foot at (5, 0) on the floor. The
    #   agent passes under the ramp's line, reaches the floor at x = 4.5 and
    #   moves along it to the foot, with 1 of its travel along the floor left.
    #   Under sliding collisions it slides up the ramp by cos(30) of that and
    #   keeps its drift's part along the ramp; under sticky collisions it is
    #   stuck to the static ramp at the foot.
    th = np.pi/6
    tang = np.array([np.cos(th), np.sin(th)])
    ramp = [[[5., 0.], [5 + 2*np.cos(th), 2*np.sin(th)]]]
    drift = np.array([3., -1.])
    pos, vel, idx = _step(_drift_swarm([3., 0.5], drift, ramp), ib)
    if ib == 'sliding':
        assert np.allclose(pos, [5., 0.] + np.cos(th)*tang, atol=POS_ATOL)
    else:
        assert np.allclose(pos, [5., 0.], atol=POS_ATOL)
    expected = np.dot(drift, tang)*tang if ib == 'sliding' else [0., 0.]
    assert np.allclose(vel, expected, rtol=0, atol=1e-9)
    assert idx == 0


def test_an_agent_stopped_under_an_overhang_on_a_noflux_floor_records_zero():
    # A segment leaning over the agent from its foot at (5, 0) on the floor.
    #   The agent moves parallel to the floor, slides down the segment to the
    #   corner where it meets the floor, and stops there against both.
    overhang = [[[5., 0.], [4.5, 2.]]]
    pos, vel, idx = _step(_drift_swarm([3., 0.5], [4., 0.], overhang))
    assert np.allclose(pos, [5., 0.], atol=POS_ATOL)
    assert pos[1] >= 0 and 2*(pos[0] - 5) + 0.5*pos[1] <= 0
    assert np.array_equal(vel, [0., 0.])
    assert idx == 0


def test_a_contact_after_a_periodic_wrap_is_recorded():
    # The agent wraps through x = 10, re-enters at (0, 4.75) and meets the
    #   floor y = 4.6 at x = 0.6, then slides to x = 1.
    floor = [[[0.2, 4.6], [3., 4.6]]]
    pos, vel, idx = _step(_drift_swarm([9., 5.], [2., -0.5], floor,
                                       bndry=['periodic', 'noflux']))
    assert np.allclose(pos, [1., 4.6], atol=POS_ATOL)
    assert np.allclose(vel, [2., 0.], rtol=0, atol=1e-12)
    assert idx == 0


def test_a_wrap_after_a_contact_keeps_the_drift():
    # The agent meets a slanted element at (9.4, 5), slides off its top end at
    #   (9.6, 5.1) and wraps, ending clear of everything.
    slant = [[[9.2, 4.9], [9.6, 5.1]]]
    pos, vel, idx = _step(_drift_swarm([9., 5.], [2., 0.], slant,
                                       bndry=['periodic', 'noflux']))
    assert np.allclose(pos, [0.95, 5.1], atol=POS_ATOL)
    assert np.array_equal(vel, [2., 0.])
    assert idx == 0


def test_a_3D_slide_into_a_fold_keeps_the_part_along_the_fold():
    # A valley along the line y = z = 5. The agent meets the plane z = y at
    #   (4, 5.5, 5.5) and slides down it into the fold at (4.5, 5, 5), at most
    #   as far along the fold as x = 5. It rests against both planes.
    A = [[1., 5., 5.], [9., 5., 5.], [9., 7., 7.], [1., 7., 7.]]
    B = [[1., 3., 7.], [9., 3., 7.], [9., 5., 5.], [1., 5., 5.]]
    mesh = [[A[0], A[1], A[2]], [A[0], A[2], A[3]],
            [B[0], B[1], B[2]], [B[0], B[2], B[3]]]
    pos, vel, idx = _step(_drift_swarm([3., 5.5, 7.5], [2., 0., -4.], mesh))
    assert np.allclose(pos[1:], [5., 5.], atol=10*POS_ATOL)
    assert 4.5 - POS_ATOL <= pos[0] <= 5. + POS_ATOL
    assert np.allclose(vel, [2., 0., 0.], rtol=0, atol=1e-9)
    assert idx in (0, 1)


# --------------------------------------------------------------------------- #
#                  a slide converges to the frictionless path                 #
# --------------------------------------------------------------------------- #

def test_a_slide_down_an_incline_converges_at_first_order():
    # dv/dt = (0, -g) - k*v, sliding without friction down a static incline at
    #   30 degrees from rest. Linear drag acts on each component separately, so
    #   along the incline the motion is dv/dt = g*sin(30) - k*v exactly:
    #   v(t) = (a/k)(1 - exp(-kt)) and s(t) = (a/k)(t - (1 - exp(-kt))/k),
    #   with a = g*sin(30). The recorded velocity is an explicit Euler
    #   solution, so its error at T halves with dt, and so does the position's.
    g, k, T = 2.0, 1.0, 1.0
    th = np.pi/6
    tang = np.array([np.cos(th), -np.sin(th)])
    nrm = np.array([np.sin(th), np.cos(th)])
    top = np.array([1., 1. + 8*np.tan(th)])
    incline = [[top, [9., 1.]]]
    start = top + tang/np.cos(th) + 1e-6*nrm
    a = g*np.sin(th)
    v_exact = a/k*(1 - np.exp(-k*T))*tang
    x_exact = start + a/k*(T - (1 - np.exp(-k*T))/k)*tang
    ode = _second_order(lambda x, v: np.array([0., -g]) - k*v)
    errs = []
    for dt in [0.1, 0.05, 0.025, 0.0125]:
        swrm = _drift_swarm(start, [0., 0.], incline)
        swrm.__class__ = _OdeSwarm
        swrm.ode = ode
        swrm.velocities[:] = 0.0
        for _ in range(int(round(T/dt))):
            _step(swrm, dt=dt)
        errs.append(max(np.abs(np.asarray(swrm.velocities[0]) - v_exact).max(),
                        np.abs(np.asarray(swrm.positions[0]) - x_exact).max()))
    ratios = np.array(errs[:-1])/np.array(errs[1:])
    assert np.all((ratios > 1.8) & (ratios < 2.2)), (errs, ratios)
    assert errs[-1] < 0.01


# --------------------------------------------------------------------------- #
#             acceleration is the change in velocity, every step              #
# --------------------------------------------------------------------------- #

def _w_and_triangle_mesh():
    '''A static mesh with concave and convex joints: a W across the middle
    of the domain and a closed triangle above it.'''
    W = np.array([[1.5, 6.], [3., 4.], [5., 5.5], [7., 4.], [8.5, 6.]])
    tri = np.array([[4., 7.], [6., 7.], [5., 8.5], [4., 7.]])
    segs = [np.stack((p[:-1], p[1:]), axis=1) for p in (W, tri)]
    return np.concatenate(segs)


@pytest.mark.parametrize('bndry', ['noflux', 'periodic', 'zero'])
@pytest.mark.parametrize('ib', ['sliding', 'sticky'])
@pytest.mark.parametrize('moving', [False, True])
def test_acceleration_is_the_velocity_change_through_collisions(moving, ib, bndry):
    # Brownian agents with a downward drift through a W-shaped polyline and a
    #   triangle, static or translating and rotating, with every edge type.
    mesh = _w_and_triangle_mesh()
    times = None
    if moving:
        th = 0.15
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        mesh = np.stack([mesh, (mesh - 5.) @ R.T + 5. + [0.3, 0.4]])
        times = [0., 2.]
    envir = planktos.Environment(Lx=10, Ly=10, x_bndry=bndry, y_bndry=bndry,
                                 flow=[np.zeros((5, 5)), np.zeros((5, 5))])
    envir.ibmesh = mesh
    if times is not None:
        envir.ibmesh_times = np.array(times)
    envir.max_meshpt_dist = float(np.linalg.norm(
        mesh[..., 1, :] - mesh[..., 0, :], axis=-1).max())
    rng = np.random.default_rng(3)
    init = np.column_stack((rng.uniform(0.5, 9.5, 40), rng.uniform(0.5, 9.5, 40)))
    swrm = planktos.Swarm(swarm_size=40, envir=envir, init=init, seed=4)
    swrm.shared_props['mu'] = np.array([0.5, -2.0])
    swrm.shared_props['cov'] = 0.5*np.eye(2)
    hits = 0
    for _ in range(10):
        v_prev = swrm.velocities.copy()
        swrm.move(0.2, ib_collisions=ib, silent=True)
        assert_acceleration_is_velocity_change(swrm, v_prev, 0.2)
        hits += int(np.sum(np.asarray(swrm.ib_collision_idx) >= 0))
    assert hits > 0


# --------------------------------------------------------------------------- #
#                         the calculate_FTLE paths                            #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize('path', ['tracer', 'ode_gen', 'swrm'])
def test_FTLE_sets_accelerations_every_step(monkeypatch, path):
    # Wrap apply_boundary_conditions, which ends every FTLE step: before it,
    #   accelerations are poisoned with NaN; after it, they are the change in
    #   velocity from the step's start, which both FTLE loops append to
    #   vel_history first. No agent has a contact here, so the velocity the
    #   integrator recorded is kept.
    checked = []
    original = planktos.Swarm.apply_boundary_conditions

    def wrapped(self, dt, *args, **kwargs):
        self.accelerations[:, :] = np.nan
        v_star = np.asarray(ma.getdata(self.velocities)).copy()
        original(self, dt, *args, **kwargs)
        live = ~ma.getmaskarray(self.positions[:, 0])
        assert np.array_equal(np.asarray(ma.getdata(self.velocities))[live], v_star[live])
        assert_acceleration_is_velocity_change(self, self.vel_history[-1], dt)
        checked.append(dt)

    monkeypatch.setattr(planktos.Swarm, 'apply_boundary_conditions', wrapped)
    envir = _rotation_envir()
    if path == 'tracer':
        _quiet(envir.calculate_FTLE, grid_dim=(5, 5), T=0.5, dt=0.1)
    elif path == 'ode_gen':
        _quiet(envir.calculate_FTLE, grid_dim=(5, 5), T=0.5, dt=0.1,
               ode_gen=motion.inertial_particles, props=_INERTIAL)
    else:
        swrm = _InertialSwarm(swarm_size=1, envir=envir, seed=1)
        swrm.shared_props.update(_INERTIAL)
        _quiet(envir.calculate_FTLE, grid_dim=(5, 5), T=0.5, dt=0.1, swrm=swrm)
    assert len(checked) == 5
