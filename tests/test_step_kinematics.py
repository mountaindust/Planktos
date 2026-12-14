'''The velocity a step records: the end-of-step velocity of the agent model.

A second-order model stepped by motion.Euler_brownian_motion with an ode takes
the Taylor step x0 + dt*v0 + dt**2/2*a0. Swarm.move records that step's end
velocity v0 + dt*a0, which the next step starts from, so the recorded velocity
integrates dv/dt = a. The defect these tests pin: move recorded the step's mean
velocity (x1 - x0)/dt = v0 + dt/2*a0 instead, so velocity grew at half the rate
the ODE gives, by an error that does not shrink with dt; and a swarm drift mu,
added to dx/dt, was handed back to the ODE inside its velocity state and grew
by mu every step.

Every setup here has zero diffusion and an exact or converging answer.
'''

import contextlib
import io
import warnings

import numpy as np
import numpy.ma as ma
import pytest

import planktos
from planktos import motion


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
