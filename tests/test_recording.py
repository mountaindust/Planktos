'''Tests for Environment.record and the capture hooks, and for what a recording
makes possible afterwards: the checkpoint, restoring, resuming and appending.

Where test_run_archive.py drives the writer with synthetic arrays, these drive
real runs and check that what lands on disk is what the run actually did.

The headline is test_recording_costs_no_extra_fluid_loads: recording a
dynamically-loaded run must cost *identically* many loader calls as the same run
without it. That single assertion is the property the whole design exists for --
an archive that re-streamed the fluid to write itself would be worse than no
archive at all.
'''

import hashlib
import json
import shutil
import warnings
from pathlib import Path

import numpy as np
import numpy.ma as ma
import pytest

import planktos
from planktos import _archive_format, _frames, fluid

FIXTURES = Path(__file__).parent / 'fixtures'


# --------------------------------------------------------------------------- #
#                                  helpers                                     #
# --------------------------------------------------------------------------- #

def _envir(L=10.0):
    '''A still 2D environment; no flow interpolation, no RNG surprises.'''
    return planktos.Environment(Lx=L, Ly=L,
                                flow=[np.zeros((3, 3)), np.zeros((3, 3))])


def _swarm(envir, n=4, mu=(1.0, 0.0), seed=1):
    swrm = planktos.Swarm(swarm_size=n, envir=envir, seed=seed,
                          init=np.full((n, 2), 2.0))
    swrm.shared_props['cov'] = np.zeros((2, 2))
    swrm.shared_props['mu'] = np.array(mu, float)
    return swrm


def _chunks(agent_dir, pattern):
    '''Concatenate a swarm's chunk files back into one array, in index order.'''
    files = sorted(agent_dir.glob(pattern), key=_archive_format._chunk_index_of)
    return np.concatenate([np.load(f, allow_pickle=False) for f in files])


def _stack(history):
    return np.stack([np.ma.getdata(entry) for entry in history])


# --------------------------------------------------------------------------- #
#              the headline: recording must not re-stream the fluid            #
# --------------------------------------------------------------------------- #

class _CountingSource(fluid.FluidData):
    '''A windowed FluidData whose "disk" is an in-memory array, counting loads.

    Mirrors tests/test_dynamic_loading.py's _InMemorySource. Kept here rather
    than imported so this module states its own premise.
    '''

    def __init__(self, full_flow, flow_points, flow_times, INUM):
        self._full = [np.asarray(f) for f in full_flow]
        self.load_calls = []
        self.d_start = 0
        self.d_finish = len(flow_times) - 1
        self.loaded_dump_bnds = (0, INUM)
        self.loaded_idx_bnds = (0, INUM)
        window = self.load_dumpfiles(0, INUM)
        super().__init__(window, flow_points, flow_times, INUM)

    def load_dumpfiles(self, d_start, d_finish):
        self.load_calls.append((d_start, d_finish))
        return [f[d_start:d_finish + 1].copy() for f in self._full]


def _streaming_envir(INUM=4, nt=21):
    t = np.linspace(0.0, 2.0, nt)
    x = np.linspace(0.0, 10.0, 6)
    y = np.linspace(0.0, 8.0, 5)
    X, Y = np.meshgrid(x, y, indexing='ij')
    u = np.stack([np.sin(tt) * X for tt in t])
    v = np.stack([tt ** 2 * Y for tt in t])
    envir = planktos.Environment(Lx=10.0, Ly=8.0)
    envir.flow = _CountingSource([u, v], (x, y), t, INUM)
    return envir


def _drive(envir, steps=15, dt=0.1):
    swrm = planktos.Swarm(swarm_size=6, envir=envir, seed=3,
                          init=np.full((6, 2), 4.0))
    swrm.shared_props['cov'] = np.zeros((2, 2))
    for _ in range(steps):
        swrm.move(dt, silent=True)
    return swrm


def test_recording_costs_no_extra_fluid_loads(tmp_path):
    # The property the whole design exists for. An archive that re-streamed the
    # fluid in order to write itself would be worse than no archive.
    plain = _streaming_envir()
    _drive(plain)
    without = list(plain.flow.load_calls)

    recorded = _streaming_envir()
    with recorded.record(tmp_path / 'run'):
        _drive(recorded)
    with_recording = list(recorded.flow.load_calls)

    assert with_recording == without, (
        'recording changed the fluid loading pattern: {} loads while recording '
        'against {} without'.format(len(with_recording), len(without)))
    assert len(without) > 1, 'the window never slid; the test proves nothing'


def test_record_refuses_once_the_fluid_window_has_moved(tmp_path):
    # Dumps the window has passed are gone and are never re-reported, so a
    # recording started here would have holes in its fluid series -- refused now
    # rather than at render time, i.e. before the run instead of after it.
    envir = _streaming_envir()
    _drive(envir)
    assert envir.flow.loaded_idx_bnds[0] != 0, 'the window did not slide'
    with pytest.raises(RuntimeError, match='moved past the first dump'):
        envir.record(tmp_path / 'run')


def test_record_is_allowed_when_everything_is_in_memory(tmp_path):
    # With INUM=None there is no window to have moved, so a mid-run start is
    # permitted -- nothing about the fluid series can be missing.
    envir = _envir()
    swrm = _swarm(envir)
    for _ in range(3):
        swrm.move(0.1, silent=True)
    with envir.record(tmp_path / 'run') as rec:
        swrm.move(0.1, silent=True)
    assert len(_chunks(rec.path / 'agents', 'times_*.npy')) == 2


# --------------------------------------------------------------------------- #
#                    what lands on disk is what the run did                    #
# --------------------------------------------------------------------------- #

def test_the_archive_reproduces_the_histories_exactly(tmp_path):
    # Capture j is exactly full_pos_history[j] at (time_history + [time])[j] --
    # the same index convention the renderer already uses, so nothing has to be
    # translated at render time.
    envir = _envir()
    swrm = _swarm(envir)
    with envir.record(tmp_path / 'run', chunk_size=3,
                      store=('positions', 'velocities')) as rec:
        for _ in range(7):
            swrm.move(0.05, silent=True)

    agents = rec.path / 'agents'
    assert np.allclose(_chunks(agents, 'times_*.npy'),
                       envir.time_history + [envir.time])
    assert np.allclose(_chunks(agents, 'swarm00_pos_*.npy'),
                       _stack(swrm.full_pos_history))
    assert np.allclose(_chunks(agents, 'swarm00_vel_*.npy'),
                       _stack(swrm.full_vel_history))


def test_a_plain_move_captures_exactly_one_state_per_step(tmp_path):
    envir = _envir()
    swrm = _swarm(envir)
    with envir.record(tmp_path / 'run') as rec:
        for _ in range(5):
            swrm.move(0.1, silent=True)
    # capture 0 covers t0, then one per step
    assert len(_chunks(rec.path / 'agents', 'times_*.npy')) == 6


def test_move_swarms_captures_once_per_step_not_once_per_swarm(tmp_path):
    # A hook on Swarm.move would fire once per swarm, at a time that has not
    # advanced, with later swarms not yet moved. The trigger is the environment
    # time step.
    envir = _envir()
    a, b = _swarm(envir, seed=1), _swarm(envir, seed=2)
    with envir.record(tmp_path / 'run') as rec:
        for _ in range(4):
            envir.move_swarms(0.1, silent=True)
    agents = rec.path / 'agents'
    assert len(_chunks(agents, 'times_*.npy')) == 5
    for prefix in ('swarm00', 'swarm01'):
        assert len(_chunks(agents, prefix + '_pos_*.npy')) == 5


def test_a_masked_agent_is_recorded_as_masked(tmp_path):
    envir = _envir(L=3.0)
    swrm = _swarm(envir, n=3, mu=(2.0, 0.0))
    swrm.positions[0] = [2.95, 0.5]
    with envir.record(tmp_path / 'run') as rec:
        for _ in range(2):
            swrm.move(0.1, silent=True)
    mask = _chunks(rec.path / 'agents', 'swarm00_mask_*.npy')
    assert not mask[0].any(), 'nobody had left at t0'
    assert mask[-1].tolist() == [True, False, False]


def test_the_fingerprint_matches_the_environment_that_wrote_it(tmp_path):
    envir = _envir()
    _swarm(envir)
    with envir.record(tmp_path / 'run') as rec:
        pass
    stored = dict(np.load(rec.path / 'grid.npz', allow_pickle=False))
    assert _archive_format.compare_fingerprints(
        stored, _archive_format.fingerprint_of(envir)) == []
    # and it would refuse a differently-gridded environment, naming the field
    other = planktos.Environment(Lx=99.0, Ly=10.0,
                                 flow=[np.zeros((3, 3)), np.zeros((3, 3))])
    problems = _archive_format.compare_fingerprints(
        stored, _archive_format.fingerprint_of(other))
    assert any('L' in p for p in problems)


def test_a_flow_free_environment_records_without_a_fluid(tmp_path):
    envir = planktos.Environment(Lx=10, Ly=10)
    swrm = _swarm(envir)
    with envir.record(tmp_path / 'run') as rec:
        swrm.move(0.1, silent=True)
    grid = dict(np.load(rec.path / 'grid.npz', allow_pickle=False))
    assert set(grid) == {'dimension', 'L', 'periodic_dim'}
    assert len(_chunks(rec.path / 'agents', 'times_*.npy')) == 2


def test_the_provenance_of_the_run_is_recorded(tmp_path):
    envir = planktos.Environment()
    envir.read_IB2d_fluid_data(str(FIXTURES / 'ib2d_fluid_min'), dt=0.01,
                               print_dump=10)
    _swarm(envir)
    with envir.record(tmp_path / 'run') as rec:
        pass
    prov = json.loads((rec.path / 'meta.json').read_text())['provenance']
    assert prov['fluid']['loader'] == 'read_IB2d_fluid_data'
    assert prov['planktos_version'] == planktos.__version__
    assert prov['environment']['L'] == [float(v) for v in envir.L]
    assert prov['ibmesh'] is None


def test_the_environment_scalars_a_restart_needs_are_recorded(tmp_path):
    # A rebuilt Environment has to match the original attribute for attribute.
    # char_L and U are the ones that bite: motion.inertial_particles asserts
    # both, so an inertial run without them raises before it moves.
    envir = planktos.Environment(rho=1000, mu=0.001, char_L=0.5, U=0.2,
                                 ibmesh_color='firebrick')
    _swarm(envir)
    with envir.record(tmp_path / 'run') as rec:
        pass
    env = json.loads((rec.path / 'meta.json').read_text())['provenance']['environment']
    for name in ('rho', 'mu', 'nu', 'char_L', 'U'):
        assert env[name] == pytest.approx(getattr(envir, name)), name
    assert env['ibmesh_color'] == 'firebrick'


def test_a_kinematic_only_environment_still_records_nu(tmp_path):
    # Environment(nu=...) alone leaves rho and mu None, so nu is the only one
    # of the three there is: recording rho and mu alone would lose it silently.
    envir = planktos.Environment(nu=1e-6)
    _swarm(envir)
    with envir.record(tmp_path / 'run') as rec:
        pass
    env = json.loads((rec.path / 'meta.json').read_text())['provenance']['environment']
    assert env['rho'] is None and env['mu'] is None
    assert env['nu'] == pytest.approx(1e-6)


def test_the_default_ibmesh_color_is_recorded_as_resolved(tmp_path):
    # Recorded as resolved rather than as given, so a rebuilt mesh draws the
    # same in either dimension without the reader repeating the default.
    for kwargs, expected in ((dict(), 'k'), (dict(Lz=10), 'dimgrey')):
        envir = planktos.Environment(**kwargs)
        with envir.record(tmp_path / ('run_' + expected)) as rec:
            pass
        env = json.loads(
            (rec.path / 'meta.json').read_text())['provenance']['environment']
        assert env['ibmesh_color'] == expected


# --------------------------------------------------------------------------- #
#                                  lifecycle                                   #
# --------------------------------------------------------------------------- #

def test_recording_starts_immediately_without_a_with_block(tmp_path):
    # If the work happened in __enter__, a bare envir.record(path) would
    # silently record nothing -- a very expensive thing to discover after a
    # twelve-hour run.
    envir = _envir()
    swrm = _swarm(envir)
    rec = envir.record(tmp_path / 'run')
    for _ in range(3):
        swrm.move(0.1, silent=True)
    envir.stop_recording()
    assert len(_chunks(rec.path / 'agents', 'times_*.npy')) == 4


def test_flush_writes_without_ending_the_recording(tmp_path):
    # A mid-run notebook plot needs this: stopping instead would make the next
    # record() refuse the now-non-empty directory.
    envir = _envir()
    swrm = _swarm(envir)
    rec = envir.record(tmp_path / 'run', chunk_size=100)
    for _ in range(3):
        swrm.move(0.1, silent=True)
    envir.flush_recording()
    assert len(_chunks(rec.path / 'agents', 'times_*.npy')) == 4
    assert envir._recorder is rec, 'flush must not stop the recording'
    for _ in range(2):
        swrm.move(0.1, silent=True)
    envir.stop_recording()
    assert len(_chunks(rec.path / 'agents', 'times_*.npy')) == 6


def test_stop_recording_is_idempotent_and_safe_when_nothing_is_recording(tmp_path):
    envir = _envir()
    _swarm(envir)
    envir.stop_recording()                       # nothing recording: a no-op
    envir.record(tmp_path / 'run')
    envir.stop_recording()
    envir.stop_recording()
    assert envir._recorder is None


def test_a_non_empty_directory_redirects_and_the_handle_says_where(tmp_path):
    # The run has moved on since the archive's last capture, so a second
    # recording is a second run rather than a continuation of the first.
    envir = _envir()
    swrm = _swarm(envir)
    target = tmp_path / 'run'
    with envir.record(target) as first:
        swrm.move(0.1, silent=True)
    swrm.move(0.1, silent=True)
    with pytest.warns(UserWarning, match='already holds data'):
        second = envir.record(target)
    envir.stop_recording()
    assert second.path != first.path
    assert first.path == target


def test_a_directory_that_is_not_an_archive_still_redirects(tmp_path):
    envir = _envir()
    _swarm(envir)
    target = tmp_path / 'run'
    target.mkdir()
    (target / 'notes.txt').write_text('not an archive')
    with pytest.warns(UserWarning, match='already holds data'):
        rec = envir.record(target)
    envir.stop_recording()
    assert rec.path != target


def test_a_raise_mid_run_leaves_a_readable_archive(tmp_path):
    # plot_all has never had a concept of a finished run, and neither does this:
    # a run that stopped at step 3 is a run of 3 steps.
    class _Exploding(planktos.Swarm):
        def apply_agent_model(self, dt):
            if len(self.pos_history) >= 3:
                raise ValueError('boom')
            return super().apply_agent_model(dt)

    envir = _envir()
    swrm = _Exploding(swarm_size=3, envir=envir, seed=1,
                      init=np.full((3, 2), 2.0))
    swrm.shared_props['cov'] = np.zeros((2, 2))
    rec = envir.record(tmp_path / 'run', chunk_size=2)
    with pytest.raises(ValueError, match='boom'):
        for _ in range(6):
            swrm.move(0.1, silent=True)
    envir.stop_recording()

    times = _chunks(rec.path / 'agents', 'times_*.npy')
    assert len(times) == 4                       # t0 plus the three good steps
    assert json.loads((rec.path / 'meta.json').read_text())['version'] == \
        _archive_format.FORMAT_VERSION


# --------------------------------------------------------------------------- #
#                       a swarm that joins mid-recording                       #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize('spelling', ['constructor', 'add_swarm'])
def test_a_swarm_joining_mid_recording_is_captured_from_that_point(tmp_path, spelling):
    # Both spellings must work. A hook on Environment.add_swarm would miss the
    # constructor -- which is what every example and most of this suite uses --
    # and record nothing for it, silently. The hook is on the two sites where a
    # Swarm appends itself to envir.swarms.
    envir = _envir()
    first = _swarm(envir, seed=1)
    with envir.record(tmp_path / 'run', chunk_size=100) as rec:
        for _ in range(4):
            first.move(0.1, silent=True)
        if spelling == 'constructor':
            late = planktos.Swarm(swarm_size=2, envir=envir, seed=9,
                                  init=np.full((2, 2), 3.0))
        else:
            late = envir.add_swarm(swarm_size=2, seed=9,
                                   init=np.full((2, 2), 3.0))
        late.shared_props['cov'] = np.zeros((2, 2))
        for _ in range(3):
            envir.move_swarms(0.1, silent=True)

    agents = rec.path / 'agents'
    entry = json.loads((agents / 'swarm01.json').read_text())
    assert entry['first_capture'] == 5, 'the late swarm should start after 5 captures'
    assert entry['N'] == 2
    # 8 captures overall; the late swarm contributes only the last 3
    assert len(_chunks(agents, 'times_*.npy')) == 8
    assert len(_chunks(agents, 'swarm00_pos_*.npy')) == 8
    assert len(_chunks(agents, 'swarm01_pos_*.npy')) == 3


# --------------------------------------------------------------------------- #
#                                 the refusals                                 #
# --------------------------------------------------------------------------- #

def test_a_second_record_on_a_recording_environment_raises(tmp_path):
    # There is one recorder per Environment by construction: the time-advance
    # hook finds it through a single reference, so a second could only replace
    # the first or run beside it, neither of which the hook can express.
    envir = _envir()
    _swarm(envir)
    envir.record(tmp_path / 'a')
    with pytest.raises(RuntimeError, match='already recording'):
        envir.record(tmp_path / 'b')
    envir.stop_recording()
    envir.record(tmp_path / 'b')                 # fine once the first has stopped
    envir.stop_recording()


def test_reset_while_recording_raises(tmp_path):
    envir = _envir()
    swrm = _swarm(envir)
    with envir.record(tmp_path / 'run'):
        swrm.move(0.1, silent=True)
        with pytest.raises(RuntimeError, match='not allowed while recording'):
            envir.reset()
    envir.reset()                                # fine once stopped


@pytest.mark.parametrize('load', [
    lambda e: e.set_brinkman_flow(alpha=3, h_p=0.5, U=1, dpdx=1, res=11),
    lambda e: e.set_two_layer_channel_flow(a=0.5, h_p=0.5, Cd=1, S=1, res=11),
    lambda e: e.set_canopy_flow(h=0.5, a=1, u_star=1, res=11),
    lambda e: e.read_IB2d_fluid_data(str(FIXTURES / 'ib2d_fluid_min'), dt=0.01,
                                     print_dump=10),
    lambda e: e.read_IBAMR3d_vtk_data(str(FIXTURES / 'vtk3d_min')),
])
def test_loading_new_fluid_while_recording_raises(tmp_path, load):
    # Every loader reassigns flow_points, flow_times and L, which would leave
    # the fingerprint already on disk describing a grid the run stopped using.
    envir = planktos.Environment(Lx=10, Ly=10, rho=1000, mu=1000,
                                 flow=[np.zeros((3, 3)), np.zeros((3, 3))])
    _swarm(envir)
    with envir.record(tmp_path / 'run'):
        with pytest.raises(RuntimeError, match='not allowed while recording'):
            load(envir)


def test_a_hand_rolled_time_advance_warns_while_recording(tmp_path):
    # update_time=False exists for move_swarms to call. Reached any other way it
    # means the caller intends to advance the clock by hand, and a hand-rolled
    # advance fires no hook -- so the step happens but the archive never sees it.
    envir = _envir()
    swrm = _swarm(envir)
    with envir.record(tmp_path / 'run') as rec:
        with pytest.warns(UserWarning, match='will not be captured'):
            swrm.move(0.1, update_time=False, silent=True)
        envir.time += 0.1
    assert len(_chunks(rec.path / 'agents', 'times_*.npy')) == 1


def test_move_swarms_does_not_trip_the_hand_rolled_warning(tmp_path):
    envir = _envir()
    _swarm(envir, seed=1)
    _swarm(envir, seed=2)
    with envir.record(tmp_path / 'run'):
        with warnings.catch_warnings():
            warnings.simplefilter('error')       # any warning fails the test
            envir.move_swarms(0.1, silent=True)


def test_the_default_stores_positions_only(tmp_path):
    # Velocities are opt-in.
    envir = _envir()
    swrm = _swarm(envir)
    rec = envir.record(tmp_path / 'run')
    swrm.move(0.1, silent=True)
    envir.stop_recording()
    agents = rec.path / 'agents'
    assert list(agents.glob('swarm00_vel_*.npy')) == []
    assert len(_chunks(agents, 'swarm00_pos_*.npy')) == 2
    assert json.loads((rec.path / 'meta.json').read_text())['store'] == ['positions']



def test_accelerations_can_be_stored_too(tmp_path):
    # The third and last of the storable arrays. It was labelled a reserved
    # slot long after record() began accepting it, and nothing exercised it.
    envir = _envir()
    swrm = _swarm(envir)
    with envir.record(tmp_path / 'run',
                      store=('positions', 'velocities', 'accelerations')) as rec:
        for _ in range(3):
            swrm.move(0.1, silent=True)

    run = planktos.load_run(rec.path)
    try:
        assert run.store == ('positions', 'velocities', 'accelerations')
        series = run.array('accelerations', 0)
        np.testing.assert_array_equal(
            ma.getdata(series[len(run.times) - 1]),
            ma.getdata(swrm.accelerations))
    finally:
        run.close()


def test_an_unknown_array_name_is_refused_naming_the_valid_ones(tmp_path):
    envir = _envir()
    _swarm(envir)
    with pytest.raises(ValueError, match='what can be stored is'):
        envir.record(tmp_path / 'run', store=('positions', 'nonsense'))
    assert envir._recorder is None


def test_recording_without_positions_raises(tmp_path):
    envir = _envir()
    _swarm(envir)
    with pytest.raises(ValueError, match='positions must be stored'):
        envir.record(tmp_path / 'run', store=('velocities',))


def test_restricting_which_swarms_are_captured(tmp_path):
    envir = _envir()
    a = _swarm(envir, seed=1)
    _swarm(envir, seed=2)
    with envir.record(tmp_path / 'run', swarms=[a]) as rec:
        envir.move_swarms(0.1, silent=True)
    agents = rec.path / 'agents'
    assert (agents / 'swarm00.json').is_file()
    assert not (agents / 'swarm01.json').exists()


def test_ftle_does_not_fire_captures(tmp_path):
    # calculate_FTLE inlines its own move loop rather than calling move(), so it
    # cannot fire the hook -- which is what is wanted, since it would otherwise
    # write FTLE probe trajectories into the archive.
    L, a, n = 10.0, 0.4, 21
    x = np.linspace(0, L, n)
    X, Y = np.meshgrid(x, x, indexing='ij')
    envir = planktos.Environment(Lx=L, Ly=L, flow=[a * (X - L / 2), -a * (Y - L / 2)])
    swrm = _swarm(envir)
    with envir.record(tmp_path / 'run') as rec:
        swrm.move(0.1, silent=True)
        envir.calculate_FTLE(grid_dim=(6, 6), T=0.3, dt=0.05)
    assert len(_chunks(rec.path / 'agents', 'times_*.npy')) == 2


def test_every_fluid_setter_guards_against_loading_while_recording():
    # The failure this catches is a guard that is present in the source but is
    # not a statement -- e.g. sitting inside a docstring, where it reads exactly
    # like working code and does nothing. Several of these methods open their
    # docstring with a bare ''' on its own line, which is what made that
    # possible. Checked by parsing rather than by grepping, for the same reason.
    import ast
    import inspect

    guarded = set()
    tree = ast.parse(inspect.getsource(planktos._environment))
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        for stmt in node.body:
            if (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                    and getattr(stmt.value.func, 'attr', '')
                    == '_refuse_while_recording'):
                guarded.add(node.name)

    expected = {'set_brinkman_flow', 'set_two_layer_channel_flow',
                'set_canopy_flow', 'read_IB2d_fluid_data',
                'read_IBAMR3d_vtk_data', 'read_openfoam_vtk_data',
                'read_comsol_vtu_data', 'read_NetCDF_flow',
                'read_vtkxml_fluid_data', 'reset'}
    assert expected <= guarded, \
        'unguarded: {}'.format(sorted(expected - guarded))


def test_assigning_flow_directly_while_recording_raises(tmp_path):
    # The flow setter is the one place every fluid entry point passes through,
    # including a FluidData assigned by hand.
    envir = _envir()
    _swarm(envir)
    replacement = fluid.FluidData(
        [np.ones((3, 3)), np.zeros((3, 3))],
        (np.linspace(0, 10, 3), np.linspace(0, 10, 3)), None)
    with envir.record(tmp_path / 'run'):
        with pytest.raises(RuntimeError, match='not allowed while recording'):
            envir.flow = replacement
    envir.flow = replacement                     # fine once stopped


def _assign_mesh(envir):
    envir.ibmesh = np.array([[[1., 1.], [2., 2.]]])
    envir.max_meshpt_dist = np.sqrt(2)


@pytest.mark.parametrize('change, named', [
    (lambda e: e.read_IB2d_mesh_data(str(FIXTURES / 'mesh_min' / 'box.vertex')),
     'ibmesh'),
    (_assign_mesh, 'ibmesh'),
    (lambda e: e.set_boundary_conditions('periodic', 'periodic'), 'bndry'),
    (lambda e: setattr(e, 'U', 2.0), 'U'),
    (lambda e: setattr(e, 'L', [12.0, 10.0]), 'L'),
])
def test_changing_the_environment_while_recording_warns_at_stop(
        tmp_path, change, named):
    # restore() rebuilds the Environment from what meta.json recorded when
    # recording started, so a change made afterwards would be silently lost.
    envir = _envir()
    swrm = _swarm(envir)
    with pytest.warns(UserWarning, match=r'changed while recording.*\b{}\b'
                      .format(named)):
        with envir.record(tmp_path / 'run'):
            swrm.move(0.1, silent=True)
            change(envir)
            swrm.move(0.1, silent=True)


def test_editing_a_mesh_in_place_while_recording_warns_at_stop(tmp_path):
    # In-place edits leave every provenance record as it was; the digest of
    # the mesh arrays is what notices.
    envir = _envir()
    _assign_mesh(envir)
    swrm = _swarm(envir)
    with pytest.warns(UserWarning, match='changed while recording.*ibmesh'):
        with envir.record(tmp_path / 'run'):
            swrm.move(0.1, silent=True)
            envir.ibmesh[0, 0, 0] = 1.5


def test_an_unchanged_environment_stops_without_warning(tmp_path):
    envir = planktos.Environment(Lx=10, Ly=10, rho=1000, mu=1000)
    envir.set_brinkman_flow(alpha=3, h_p=0.5, U=1, dpdx=1, res=11)
    envir.read_IB2d_mesh_data(str(FIXTURES / 'mesh_min' / 'box.vertex'))
    swrm = _swarm(envir)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with envir.record(tmp_path / 'run'):
            for _ in range(3):
                swrm.move(0.1, silent=True)
    assert not [w for w in caught if 'changed while recording' in str(w.message)]


def test_record_names_the_directory_it_actually_records_to(tmp_path, capsys):
    # A non-empty directory redirects to a timestamped sibling; the printed
    # notice has to name the sibling, as the handle does.
    (tmp_path / 'run').mkdir()
    (tmp_path / 'run' / 'occupied.txt').write_text('x')
    envir = _envir()
    _swarm(envir)
    capsys.readouterr()
    with pytest.warns(UserWarning):
        rec = envir.record(tmp_path / 'run')
    rec.stop()
    printed = capsys.readouterr().out
    assert 'Recording positions to {}.'.format(rec.path) in printed
    assert rec.path != tmp_path / 'run'


# --------------------------------------------------------------------------- #
#                             the capture schedule                             #
# --------------------------------------------------------------------------- #
# capture_interval=k keeps state every k-th step, in the archive AND in
# time_history / pos_history / vel_history -- the same set of states, from one
# predicate, so there is no second notion of "a recorded state" anywhere.

def _wall_envir(span=(0.5, 9.5)):
    """A vertical wall at x=5 over the given y-span, finely meshed.

    Two spans are used below. A wall crossing the whole domain forces head-on
    collisions; a short one lets agents travel around its end over several
    steps, which is the case a stale movement start point turns into a chord
    straight through the wall.
    """
    envir = planktos.Environment(Lx=10, Ly=10, x_bndry='noflux', y_bndry='noflux',
                                 flow=[np.zeros((5, 5)), np.zeros((5, 5))])
    y = np.linspace(span[0], span[1], 9)
    mesh = np.zeros((len(y) - 1, 2, 2))
    mesh[:, 0, 0] = mesh[:, 1, 0] = 5.0
    mesh[:, 0, 1], mesh[:, 1, 1] = y[:-1], y[1:]
    envir.ibmesh = mesh
    envir.max_meshpt_dist = float(
        np.linalg.norm(mesh[:, 0, :] - mesh[:, 1, :], axis=1).max())
    return envir


GEOMETRY = {
    # span,          initial positions,                     drift
    'across': ((0.5, 9.5), [[4., 3.], [4., 7.], [2., 5.], [4.5, 4.]], (1.0, 0.2)),
    'around': ((4.0, 6.0), [[4., 3.], [4., 5.], [4.2, 3.5], [3., 2.]], (0.9, 0.9)),
}


def _drive_into_wall(tmp_path, capture_interval, geometry, steps=6, name='run'):
    """Deterministic run against a wall, returning positions and collisions.

    The trajectory is collected from the live positions attribute rather than
    from history -- which capture_interval decimates, and which is exactly what
    must not be allowed to matter.
    """
    span, init, mu = GEOMETRY[geometry]
    envir = _wall_envir(span)
    swrm = planktos.Swarm(swarm_size=len(init), envir=envir, seed=1,
                          init=np.array(init, float))
    swrm.shared_props['cov'] = np.zeros((2, 2))
    swrm.shared_props['mu'] = np.array(mu, float)

    traj, hits = [np.ma.filled(swrm.positions, np.nan)], []
    with envir.record(tmp_path / name, capture_interval=capture_interval):
        for _ in range(steps):
            swrm.move(1.0, silent=True)
            traj.append(np.ma.filled(swrm.positions, np.nan))
            hits.append(np.asarray(swrm.ib_collision_idx).copy())
    return np.stack(traj), np.stack(hits)


@pytest.mark.parametrize('geometry', ['across', 'around'])
@pytest.mark.parametrize('k', [2, 3, 5])
def test_a_capture_schedule_does_not_change_what_happens(k, geometry, tmp_path):
    # What is recorded must not change the physics --
    # and the collision path is where it could, since the movement start point
    # used to be read straight out of pos_history.
    every_step, every_hit = _drive_into_wall(tmp_path, 1, geometry, name='every')
    coarse, coarse_hit = _drive_into_wall(tmp_path, k, geometry, name='coarse')

    assert np.array_equal(every_step, coarse), (
        'capture_interval={} changed the {} trajectory; what is recorded must '
        'not change what happens'.format(k, geometry))
    assert np.array_equal(every_hit, coarse_hit)
    assert (every_hit >= 0).any(), 'no collision occurred; the test proves nothing'
    if geometry == 'across':
        # the wall spans the domain, so nothing may reach the far side. (The
        # 'around' wall is short on purpose -- passing its end is the legitimate
        # multi-step path a stale start point would chord straight through.)
        assert (every_step[-1, :, 0] < 5.0 + 1e-12).all(),             'an agent got through the wall'


@pytest.mark.parametrize('steps, k', [(6, 1), (6, 3), (7, 3), (10, 5), (9, 4)])
def test_the_histories_hold_exactly_the_captured_states(steps, k, tmp_path):
    envir = _envir()
    swrm = _swarm(envir)
    with envir.record(tmp_path / 'run', capture_interval=k) as rec:
        for _ in range(steps):
            swrm.move(0.1, silent=True)

    times = _chunks(rec.path / 'agents', 'times_*.npy')
    # every history is the same length, and holds only captured states
    assert len(envir.time_history) == len(swrm.pos_history) == len(swrm.vel_history)
    assert len(times) == steps // k + 1
    # capture j is exactly full_pos_history[j] -- no index translation anywhere
    full = _stack(swrm.full_pos_history)
    assert np.allclose(_chunks(rec.path / 'agents', 'swarm00_pos_*.npy'),
                       full[:len(times)])
    assert np.allclose(times, (envir.time_history + [envir.time])[:len(times)])


def test_time_history_holds_only_the_captured_times(tmp_path):
    envir = _envir()
    swrm = _swarm(envir)
    with envir.record(tmp_path / 'run', capture_interval=3):
        for _ in range(9):
            swrm.move(0.5, silent=True)
    # t0, t3, t6 -- the run reached t=4.5, and t9 is the live state
    assert np.allclose(envir.time_history, [0.0, 1.5, 3.0])


def test_a_coarse_schedule_looks_like_a_run_at_a_larger_dt(tmp_path):
    # The framing capture_interval is specified under: the archive should look
    # exactly like the same run performed at k*dt.
    envir = _envir()
    swrm = _swarm(envir)
    with envir.record(tmp_path / 'run', capture_interval=4) as rec:
        for _ in range(12):
            swrm.move(0.25, silent=True)
    times = _chunks(rec.path / 'agents', 'times_*.npy')
    assert np.allclose(np.diff(times), 1.0), 'captures should be 4*dt apart'


def test_move_swarms_keeps_every_swarm_in_step_under_a_schedule(tmp_path):
    envir = _envir()
    a, b = _swarm(envir, seed=1), _swarm(envir, seed=2)
    with envir.record(tmp_path / 'run', capture_interval=3) as rec:
        for _ in range(9):
            envir.move_swarms(0.1, silent=True)
    for swrm in (a, b):
        assert len(swrm.pos_history) == len(swrm.vel_history) \
            == len(envir.time_history)
    agents = rec.path / 'agents'
    assert len(_chunks(agents, 'times_*.npy')) == 4
    for prefix in ('swarm00', 'swarm01'):
        assert len(_chunks(agents, prefix + '_pos_*.npy')) == 4


def test_a_failed_step_under_a_schedule_leaves_the_histories_consistent(tmp_path):
    # move()'s failure handler appends envir.time to close the histories off
    # together. Under a schedule it must append only when the failed step was
    # one that appended to pos_history, or it does the opposite of its job.
    class _Exploding(planktos.Swarm):
        def apply_agent_model(self, dt):
            if self.envir._step_count == 4:
                raise ValueError('boom')
            return super().apply_agent_model(dt)

    envir = _envir()
    swrm = _Exploding(swarm_size=3, envir=envir, seed=1,
                      init=np.full((3, 2), 2.0))
    swrm.shared_props['cov'] = np.zeros((2, 2))
    with envir.record(tmp_path / 'run', capture_interval=3):
        with pytest.raises(ValueError, match='boom'):
            for _ in range(9):
                swrm.move(0.1, silent=True)
    assert len(envir.time_history) == len(swrm.pos_history) == len(swrm.vel_history)


def test_the_histories_go_back_to_every_step_once_recording_stops(tmp_path):
    envir = _envir()
    swrm = _swarm(envir)
    with envir.record(tmp_path / 'run', capture_interval=4):
        for _ in range(8):
            swrm.move(0.1, silent=True)
    assert len(swrm.pos_history) == 2
    for _ in range(3):
        swrm.move(0.1, silent=True)
    assert len(swrm.pos_history) == 5, 'gating outlived the recording'
    assert len(envir.time_history) == len(swrm.pos_history)


def test_captures_are_evenly_spaced_when_recording_starts_mid_run(tmp_path):
    # Counted from the step recording began at, not from step zero, so the
    # spacing is k*dt throughout rather than short at the front.
    envir = _envir()
    swrm = _swarm(envir)
    for _ in range(2):
        swrm.move(0.5, silent=True)
    with envir.record(tmp_path / 'run', capture_interval=3) as rec:
        for _ in range(6):
            swrm.move(0.5, silent=True)
    times = _chunks(rec.path / 'agents', 'times_*.npy')
    assert np.allclose(times, [1.0, 2.5, 4.0])


def test_a_capture_interval_below_one_is_refused(tmp_path):
    envir = _envir()
    _swarm(envir)
    with pytest.raises(ValueError, match='capture_interval'):
        envir.record(tmp_path / 'run', capture_interval=0)
    assert envir._recorder is None
    assert envir._capture_interval == 1
    with pytest.raises(ValueError, match='capture_interval'):
        envir.record(tmp_path / 'run', capture_interval=0.5)
    assert envir._recorder is None


def test_a_fractional_capture_interval_warns_and_truncates(tmp_path):
    envir = _envir()
    swrm = _swarm(envir)
    with pytest.warns(UserWarning, match=r'capture_interval=2\.5.*every 2 steps'):
        rec = envir.record(tmp_path / 'run', capture_interval=2.5)
    with rec:
        for _ in range(4):
            swrm.move(0.1, silent=True)
    assert envir.time_history == pytest.approx([0.0, 0.2])


def test_a_whole_capture_interval_does_not_warn(tmp_path):
    envir = _envir()
    _swarm(envir)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        envir.record(tmp_path / 'run', capture_interval=np.int64(3))
    envir.stop_recording()


# --------------------------------------------------------------------------- #
#                                the checkpoint                                #
# --------------------------------------------------------------------------- #
# Where the chunk files are append-only history, a checkpoint is the one latest
# state plus everything history cannot give you. These drive real runs.

def _checkpointed_run(tmp_path, steps=5, chunk_size=3, n=6):
    '''A recorded run whose swarm carries one prop of every awkward kind.'''

    envir = _envir()
    swrm = _swarm(envir, n=n)
    swrm.add_prop('sensitivity', np.linspace(0.1, 0.9, n))
    swrm.add_prop('tag', ['a', 'b', 'c'] * (n // 3))
    # A column of matrices: 03_ind_var.py gives every agent its own covariance
    # this way, and Swarm.get_prop is built on np.stack for it.
    swrm.add_prop('percov', [np.eye(2) * 0.01 * (i + 1) for i in range(n)])
    with envir.record(tmp_path / 'run', chunk_size=chunk_size) as rec:
        for _ in range(steps):
            swrm.move(0.1, silent=True)
    return rec, envir, swrm


def test_the_checkpoint_carries_every_piece_of_swarm_state(tmp_path):
    # Restoring exactly this list gives a bit-identical resume, so what is
    # pinned here is that all of it survives the round trip.
    rec, envir, swrm = _checkpointed_run(tmp_path)
    run = planktos.load_run(rec.path)
    try:
        cp = run.checkpoint(0)
        assert cp['time'] == pytest.approx(envir.time)
        assert cp['capture'] == len(envir.time_history)
        assert cp['ib_condition'] == swrm.ib_condition
        assert cp['swarm_class'] == 'planktos._swarm.Swarm'
        for name in ('positions', 'velocities', 'accelerations'):
            np.testing.assert_array_equal(ma.getdata(cp[name]),
                                          ma.getdata(getattr(swrm, name)))
        np.testing.assert_array_equal(cp['ib_collision_idx'],
                                      swrm.ib_collision_idx)
        # Exactly, not approximately: pandas' default csv writer emits the
        # shortest representation that reads back bit for bit.
        np.testing.assert_array_equal(cp['props']['sensitivity'].to_numpy(),
                                      swrm.props['sensitivity'].to_numpy())
        assert list(cp['props']['tag']) == list(swrm.props['tag'])
        np.testing.assert_array_equal(cp['shared_props']['cov'],
                                      swrm.shared_props['cov'])
        assert cp['shared_props']['name'] == swrm.shared_props['name']
        # The generator state is what makes a restart reproducible at all.
        restored = np.random.default_rng()
        restored.bit_generator.state = cp['rndState']
        np.testing.assert_array_equal(restored.normal(size=5),
                                      swrm.rndState.normal(size=5))
    finally:
        run.close()


def test_a_props_column_of_arrays_survives_the_checkpoint(tmp_path):
    # Such a column renders to csv as a broken multi-line row, so it goes to the
    # npz instead. 03_ind_var.py's per-agent covariance is this case.
    rec, envir, swrm = _checkpointed_run(tmp_path)
    manifest = json.loads(
        (rec.path / 'agents' / 'checkpoint00_meta.json').read_text())
    assert manifest['props_npz'] == ['percov']
    assert set(manifest['props_csv']) == {'sensitivity', 'tag'}
    run = planktos.load_run(rec.path)
    try:
        np.testing.assert_array_equal(
            np.stack(run.checkpoint(0)['props']['percov']),
            np.stack(swrm.props['percov'].array))
    finally:
        run.close()


def test_the_masked_rows_of_a_checkpoint_come_back_masked(tmp_path):
    envir = _envir()
    swrm = _swarm(envir)
    for name in ('positions', 'velocities', 'accelerations'):
        getattr(swrm, name)[1] = ma.masked
    with envir.record(tmp_path / 'run') as rec:
        pass
    run = planktos.load_run(rec.path)
    try:
        cp = run.checkpoint(0)
        assert ma.getmaskarray(cp['positions'])[1].all()
        assert not ma.getmaskarray(cp['positions'])[0].any()
    finally:
        run.close()


def test_a_checkpoint_exists_before_the_first_chunk_is_written(tmp_path):
    # A run killed early is still rebootable: the checkpoint is written when
    # recording starts, not only when a chunk fills.
    envir = _envir()
    swrm = _swarm(envir)
    rec = envir.record(tmp_path / 'run', chunk_size=100)
    try:
        assert (rec.path / 'agents' / 'checkpoint00_meta.json').is_file()
    finally:
        envir.stop_recording()


def test_the_checkpoint_is_never_staler_than_one_chunk(tmp_path):
    # It rides the chunk cadence, so what a hard kill costs the checkpoint is
    # what it costs the captures anyway -- no more.
    envir = _envir()
    swrm = _swarm(envir)
    rec = envir.record(tmp_path / 'run', chunk_size=3)
    seen = []
    try:
        for _ in range(7):
            swrm.move(0.1, silent=True)
            seen.append(json.loads(
                (rec.path / 'agents' / 'checkpoint00_meta.json').read_text())['capture'])
    finally:
        envir.stop_recording()
    # capture 0 at record(), then rewritten as each chunk of 3 fills.
    assert seen == [0, 2, 2, 2, 5, 5, 5]
    final = json.loads(
        (rec.path / 'agents' / 'checkpoint00_meta.json').read_text())
    assert final['capture'] == 7, 'stop() must checkpoint the last state'


def test_every_recorded_swarm_gets_its_own_checkpoint(tmp_path):
    envir = _envir()
    a, b = _swarm(envir, seed=1), _swarm(envir, seed=2)
    with envir.record(tmp_path / 'run') as rec:
        envir.move_swarms(0.1, silent=True)
    run = planktos.load_run(rec.path)
    try:
        assert run.checkpoint(0)['rndState'] != run.checkpoint(1)['rndState']
    finally:
        run.close()


def test_checkpoint_files_are_not_mistaken_for_the_swarm_roster(tmp_path):
    # Regression: the roster is assembled by globbing agents/swarm*.json, so a
    # checkpoint named swarmNN_state.json was read as a swarm sidecar and the
    # archive failed to open at all.
    rec, envir, swrm = _checkpointed_run(tmp_path)
    run = planktos.load_run(rec.path)
    try:
        assert run.swarms == [('organism', 0)]
    finally:
        run.close()


def test_a_props_column_that_cannot_be_stored_warns_and_is_skipped(tmp_path):
    # Object dtype cannot be written without pickle, and reading with pickle is
    # arbitrary code execution on a file the user may not have produced.
    envir = _envir()
    swrm = _swarm(envir)
    swrm.add_prop('ragged', [np.zeros(i + 1) for i in range(swrm.N)])
    with pytest.warns(UserWarning, match='ragged'):
        with envir.record(tmp_path / 'run') as rec:
            pass
    run = planktos.load_run(rec.path)
    try:
        assert 'ragged' not in run.checkpoint(0)['props'].columns
    finally:
        run.close()


def test_writing_a_checkpoint_leaves_nothing_partial_behind(tmp_path):
    rec, envir, swrm = _checkpointed_run(tmp_path)
    partial = [p.name for p in rec.path.rglob('*' + _archive_format.TMP_SUFFIX)]
    assert partial == []


# --------------------------------------------------------------------------- #
#                               restoring a run                                #
# --------------------------------------------------------------------------- #
# RunArchive.restore turns a directory back into an Environment and its Swarms.
# The three failure modes are meant to read differently: a fluid that cannot be
# replayed is an error, an unimportable Swarm class is an error, and a lost
# plot_structs is a warning.

@pytest.mark.parametrize('capture', [None, -1])
@pytest.mark.filterwarnings('error::UserWarning')
def test_restore_does_not_warn_about_agents_that_left_the_domain(tmp_path, capture):
    envir = planktos.Environment(Lx=3., Ly=3.)
    swrm = _swarm(envir, n=1, mu=(2., 0.))
    with envir.record(tmp_path / 'run') as rec:
        swrm.move(1., silent=True)
    assert ma.getmaskarray(swrm.positions).all()
    with planktos.load_run(rec.path) as run:
        rebuilt, (restored,) = run.restore(capture=capture)
    assert ma.getmaskarray(restored.positions).all()
    with pytest.warns(UserWarning, match='outside the domain'):
        rebuilt.add_swarm(2, init=(4., 0.))


def test_restore_rebuilds_the_environment_from_provenance(tmp_path):
    envir = planktos.Environment(Lx=8.0, Ly=6.0, rho=1000, mu=0.001,
                                 char_L=0.5, U=0.2, x_bndry=['periodic', 'periodic'],
                                 y_bndry=['noflux', 'zero'])
    envir.read_IB2d_fluid_data(str(FIXTURES / 'ib2d_fluid_min'), dt=0.01,
                               print_dump=10)
    _swarm(envir)
    with envir.record(tmp_path / 'run') as rec:
        pass
    run = planktos.load_run(rec.path)
    try:
        rebuilt, swarms = run.restore()
    finally:
        run.close()
    assert list(rebuilt.L) == list(envir.L)
    # The pair, not one end: a domain periodic on one side only would come back
    # wrong if only bndry[axis][0] were replayed.
    assert [list(b) for b in rebuilt.bndry] == [list(b) for b in envir.bndry]
    for name in ('rho', 'mu', 'nu', 'char_L', 'U'):
        assert getattr(rebuilt, name) == pytest.approx(getattr(envir, name))
    np.testing.assert_array_equal(rebuilt.flow.flow_times, envir.flow.flow_times)
    assert len(swarms) == 1 and swarms[0].envir is rebuilt


@pytest.mark.parametrize('source', ['vtk3d', 'brinkman', 'comsol'])
def test_restore_rebuilds_a_fluid_given_periodic_dim_per_axis(tmp_path, source):
    # Regression: provenance stores the loader call as JSON, so a periodic_dim
    # tuple came back as a list. FluidData read a list as one flag repeated per
    # axis -- every axis periodic -- and restore() then raised building the
    # fingerprint. IB2d passes a bool, which is why the test above never hit it.
    # The COMSOL export is 2D, so its three flags must also lose the one for z,
    # or the fingerprint refuses them at record time.
    envir = planktos.Environment(Lx=10.0, Ly=10.0, rho=1000, mu=0.001)
    if source == 'vtk3d':
        envir.read_IBAMR3d_vtk_data(str(FIXTURES / 'vtk3d_min'), d_start=0)
        planktos.Swarm(swarm_size=4, envir=envir, seed=1)
    elif source == 'comsol':
        envir.read_comsol_vtu_data(str(FIXTURES / 'comsol_vtu_min' / 'flow.vtu'),
                                   res=9, periodic_dim=(True, False, False))
        planktos.Swarm(swarm_size=4, envir=envir, seed=1)
    else:
        envir.set_brinkman_flow(alpha=66, h_p=1.5, U=1, dpdx=1, res=21,
                                periodic_dim=(True, False))
        _swarm(envir)
    with envir.record(tmp_path / 'run') as rec:
        pass
    run = planktos.load_run(rec.path)
    try:
        rebuilt, _ = run.restore()
    finally:
        run.close()
    assert rebuilt.flow.periodic_dim == envir.flow.periodic_dim
    assert any(envir.flow.periodic_dim) and not all(envir.flow.periodic_dim)


def test_restore_replays_the_mesh_loader_and_its_modifiers(tmp_path):
    envir = _envir()
    envir.read_IB2d_mesh_data(str(FIXTURES / 'mesh_min' / 'box.vertex'),
                              method='adjacent')
    _swarm(envir)
    with envir.record(tmp_path / 'run') as rec:
        pass
    run = planktos.load_run(rec.path)
    try:
        rebuilt, _ = run.restore()
    finally:
        run.close()
    np.testing.assert_array_equal(rebuilt.ibmesh, envir.ibmesh)


@pytest.mark.parametrize('mesh_first', [True, False])
def test_restore_puts_the_mesh_where_it_was_whichever_loaded_first(tmp_path,
                                                                     mesh_first):
    # The defect this pins: restore always replayed the fluid before the mesh,
    # so a mesh loaded first came back from its loader already shifted by the
    # fluid's LLC, and the recorded shift_ibmesh_to_match_LLC then shifted it a
    # second time. vtixml_min's LLC is (-1, 0.5), so the error is visible.
    mesh = str(FIXTURES / 'mesh_min' / 'box.vertex')
    envir = planktos.Environment()
    if mesh_first:
        envir.read_IB2d_mesh_data(mesh, method='adjacent')
        envir.read_vtkxml_fluid_data(str(FIXTURES / 'vtixml_min'))
        envir.shift_ibmesh_to_match_LLC()
    else:
        envir.read_vtkxml_fluid_data(str(FIXTURES / 'vtixml_min'))
        envir.read_IB2d_mesh_data(mesh, method='adjacent')
    assert any(envir.flow.fluid_domain_LLC)
    planktos.Swarm(swarm_size=2, envir=envir, init=np.full((2, 2), 0.5))
    with envir.record(tmp_path / 'run') as rec:
        pass
    run = planktos.load_run(rec.path)
    try:
        rebuilt, _ = run.restore()
    finally:
        run.close()
    np.testing.assert_array_equal(rebuilt.ibmesh, envir.ibmesh)
    assert rebuilt._ibmesh_provenance == envir._ibmesh_provenance


def test_restore_replays_center_cell_regrid_with_its_arguments(tmp_path):
    # center_cell_regrid is the one modifier that takes an argument, so its
    # provenance entry carries it and restore must pass it back.
    from test_io_loaders import GRID3, _write_comsol_grid
    path = tmp_path / 'grid.vtu'
    _write_comsol_grid(path, GRID3[:2])
    envir = planktos.Environment()
    envir.read_comsol_vtu_data(str(path))
    envir.center_cell_regrid(periodic_dim=(True, False))
    assert envir._fluid_provenance['modified_by'] == [
        {'modifier': 'center_cell_regrid',
         'kwargs': {'periodic_dim': [True, False]}}]
    planktos.Swarm(swarm_size=2, envir=envir, init=np.full((2, 2), 0.5))
    with envir.record(tmp_path / 'run') as rec:
        pass
    run = planktos.load_run(rec.path)
    try:
        rebuilt, _ = run.restore()
    finally:
        run.close()
    assert rebuilt.flow.periodic_dim == (True, False)
    np.testing.assert_array_equal(rebuilt.L, envir.L)
    np.testing.assert_array_equal(rebuilt.flow.fluid_domain_LLC,
                                  envir.flow.fluid_domain_LLC)
    for d in range(2):
        np.testing.assert_array_equal(rebuilt.flow.flow_points[d],
                                      envir.flow.flow_points[d])
        np.testing.assert_array_equal(rebuilt.flow[d], envir.flow[d])


def test_restore_reflattens_an_stl_loaded_before_a_2d_fluid(tmp_path):
    # The mesh is 3D until the fluid arrives and flattens it, so the restore
    # has to replay the three calls in the order they were made.
    stlmesh = pytest.importorskip('stl.mesh')
    import _ib_harness as H
    tris = H.extruded_polygon([(0.25, 0.25), (1.5, 0.25), (1.5, 0.75)], 0, 1)
    data = np.zeros(len(tris), dtype=stlmesh.Mesh.dtype)
    data['vectors'] = tris
    stl = tmp_path / 'tri.stl'
    stlmesh.Mesh(data).save(str(stl))

    envir = planktos.Environment()
    envir.read_stl_mesh_data(str(stl))
    envir.read_vtkxml_fluid_data(str(FIXTURES / 'vtixml_min'))
    envir.shift_ibmesh_to_match_LLC()
    planktos.Swarm(swarm_size=2, envir=envir, init=np.full((2, 2), 0.5))
    with envir.record(tmp_path / 'run') as rec:
        pass
    run = planktos.load_run(rec.path)
    try:
        rebuilt, _ = run.restore()
    finally:
        run.close()
    assert rebuilt.ibmesh.shape == (3, 2, 2)
    np.testing.assert_array_equal(rebuilt.ibmesh, envir.ibmesh)
    assert rebuilt.max_meshpt_dist == envir.max_meshpt_dist


def test_a_fluid_load_refused_while_recording_keeps_the_fluid_record(tmp_path):
    # The refusal changes nothing, so the record must still describe the fluid
    # in place -- a later recording writes it into meta.json.
    envir = planktos.Environment()
    envir.read_IB2d_fluid_data(str(FIXTURES / 'ib2d_fluid_min'), dt=0.01,
                               print_dump=10)
    before = envir._fluid_provenance
    _swarm(envir)
    with envir.record(tmp_path / 'run'):
        with pytest.raises(RuntimeError, match='not allowed while recording'):
            envir.read_IB2d_fluid_data(str(FIXTURES / 'ib2d_fluid_min'),
                                       dt=0.01, print_dump=10)
    assert envir._fluid_provenance == before


def test_restore_refuses_a_swarm_class_it_cannot_import(tmp_path):
    # apply_agent_model IS the behavior of the run, so quietly restoring a plain
    # Swarm in its place would be a different simulation.
    envir = _envir()
    _swarm(envir)
    with envir.record(tmp_path / 'run') as rec:
        pass
    meta_file = rec.path / 'agents' / 'checkpoint00_meta.json'
    state = json.loads(meta_file.read_text())
    state['swarm_class'] = 'nowhere.at.all.MySwarm'
    meta_file.write_text(json.dumps(state))
    run = planktos.load_run(rec.path)
    try:
        with pytest.raises(ValueError, match='cannot be imported'):
            run.restore()
    finally:
        run.close()


def test_restore_refuses_a_fluid_whose_files_have_moved(tmp_path):
    # A missing fluid file is an error: the provenance record points at data
    # that has to still be where it was.
    src = tmp_path / 'fluid'
    shutil.copytree(FIXTURES / 'ib2d_fluid_min', src)
    envir = planktos.Environment()
    envir.read_IB2d_fluid_data(str(src), dt=0.01, print_dump=10)
    _swarm(envir)
    with envir.record(tmp_path / 'run') as rec:
        pass
    shutil.rmtree(src)
    run = planktos.load_run(rec.path)
    try:
        with pytest.raises(ValueError, match='cannot be replayed'):
            run.restore()
    finally:
        run.close()


def test_restore_refuses_a_loader_call_that_took_an_array(tmp_path):
    # jsonable records an ndarray's shape and dtype, not its contents -- so the
    # call cannot be replayed, and saying so beats replaying it with a default.
    envir = planktos.Environment(rho=1000, mu=0.001)
    envir.set_brinkman_flow(alpha=66, h_p=1.5, U=np.linspace(1.0, 2.0, 3),
                            dpdx=np.ones(3) * 0.22, res=10, tspan=[0.0, 10.0])
    _swarm(envir)
    with envir.record(tmp_path / 'run') as rec:
        pass
    run = planktos.load_run(rec.path)
    try:
        with pytest.raises(ValueError, match='cannot be replayed'):
            run.restore()
    finally:
        run.close()


def test_restore_warns_when_the_fluid_was_handed_over_as_arrays(tmp_path):
    # Environment(flow=[...]) has no loader call to replay. The record says so
    # honestly rather than naming a loader that was never used.
    envir = _envir()
    _swarm(envir)
    with envir.record(tmp_path / 'run') as rec:
        pass
    run = planktos.load_run(rec.path)
    try:
        with pytest.warns(UserWarning, match='no loader call to replay'):
            rebuilt, _ = run.restore()
    finally:
        run.close()
    assert rebuilt.flow is None


def test_restore_warns_that_plot_structs_are_gone(tmp_path):
    # They are function handles, so they cannot be recorded. Whether there were
    # any is recorded, which is what makes this warning truthful rather than
    # boilerplate on every restore.
    envir = _envir()
    envir.plot_structs.append(lambda ax: None)
    envir.plot_structs_args.append(None)
    _swarm(envir)
    with envir.record(tmp_path / 'run') as rec:
        pass
    run = planktos.load_run(rec.path)
    try:
        with pytest.warns(UserWarning, match='plot_structs'):
            run.restore()
    finally:
        run.close()


def test_restore_does_not_mention_plot_structs_when_there_were_none(tmp_path):
    envir = _envir()
    _swarm(envir)
    with envir.record(tmp_path / 'run') as rec:
        pass
    run = planktos.load_run(rec.path)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            run.restore()
        assert not any('plot_structs' in str(w.message) for w in caught)
    finally:
        run.close()


def test_restore_refuses_an_archive_with_no_checkpoint(tmp_path):
    # Archives written before checkpoints existed stay readable; they are just
    # not restartable, and the message has to say which.
    envir = _envir()
    _swarm(envir)
    with envir.record(tmp_path / 'run') as rec:
        pass
    for leftover in (rec.path / 'agents').glob('checkpoint00*'):
        leftover.unlink()
    run = planktos.load_run(rec.path)
    try:
        with pytest.raises(ValueError, match='no checkpoint'):
            run.restore()
    finally:
        run.close()


def test_a_restored_run_appends_to_the_archive_it_came_from(tmp_path):
    # Restoring leaves the clock exactly at the archive's last capture, which
    # is what says this recording continues that one rather than starting a
    # second archive beside it.
    envir = planktos.Environment()
    envir.read_IB2d_fluid_data(str(FIXTURES / 'ib2d_fluid_min'), dt=0.01,
                               print_dump=10)
    swrm = _swarm(envir)
    with envir.record(tmp_path / 'run') as rec:
        for _ in range(2):
            swrm.move(0.1, silent=True)
    run = planktos.load_run(rec.path)
    try:
        assert len(run.times) == 3
        rebuilt, (resumed,) = run.restore()
    finally:
        run.close()

    with rebuilt.record(rec.path) as second:
        for _ in range(2):
            resumed.move(0.1, silent=True)
    assert second.path == rec.path
    assert second.appending

    run = planktos.load_run(rec.path)
    try:
        # One continuous series, not two archives and not a hole.
        assert len(run.times) == 5
        np.testing.assert_allclose(run.times, [0.0, 0.1, 0.2, 0.3, 0.4])
    finally:
        run.close()


def test_a_restored_run_plots_from_its_own_archive(tmp_path):
    # Without this a restored run re-reads the fluid dataset to draw a picture
    # of it -- the exact cost the archive exists to remove -- and does it
    # silently, since with no archive linked there is nothing to warn about.
    envir = planktos.Environment()
    envir.read_IB2d_fluid_data(str(FIXTURES / 'ib2d_fluid_min'), dt=0.01,
                               print_dump=10)
    swrm = _swarm(envir)
    with envir.record(tmp_path / 'run', fluid='vort') as rec:
        for _ in range(3):
            swrm.move(0.01, silent=True)

    run = planktos.load_run(rec.path)
    try:
        rebuilt, (resumed,) = run.restore()
    finally:
        run.close()

    assert Path(rebuilt._archive_path) == Path(rec.path)
    source = _frames.FrameSource(resumed, fluid='vort')
    try:
        assert source.run is not None, (
            'the restored run is not reading its own archive')
    finally:
        if source.run is not None:
            source.run.close()


# --------------------------------------------------------------------------- #
#                            the derived quantities                            #
# --------------------------------------------------------------------------- #
# An archive that does not store velocities still has to be able to draw what
# velocities were needed for: the agent-speed statistics a plot prints, and the
# 2D heading markers. Both are derived at capture time, when the velocity is in
# hand, and neither is recoverable from stored positions.

def _derived_run(tmp_path, steps=6, chunk_size=3, n=5, D=2):
    envir = _envir() if D == 2 else planktos.Environment(
        Lz=10.0, flow=[np.zeros((3, 3, 3))] * 3)
    if D == 2:
        swrm = _swarm(envir, n=n)
        swrm.shared_props['cov'] = np.eye(2) * 0.01
    else:
        swrm = planktos.Swarm(swarm_size=n, envir=envir, seed=1)
        swrm.shared_props['cov'] = np.eye(3) * 0.01
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with envir.record(tmp_path / 'run', store=('positions',),
                          chunk_size=chunk_size) as rec:
            for _ in range(steps):
                swrm.move(0.1, silent=True)
    return rec, envir, swrm


def test_speed_statistics_are_recorded_when_velocities_are_not(tmp_path):
    rec, envir, swrm = _derived_run(tmp_path)
    run = planktos.load_run(rec.path)
    try:
        stats = run.agent_stats(0)
        assert stats['avg_spd'].shape == (len(run.times),)
        assert stats['avg_vel'].shape == (len(run.times), 2)
        # The last capture is the present state, so it can be checked against
        # the live computation the plot would otherwise have done.
        live = swrm._calc_basic_stats(DIM3=False)
        n = len(run.times) - 1
        assert stats['avg_spd'][n] == pytest.approx(live[4])
        assert stats['std_spd'][n] == pytest.approx(live[5])
        np.testing.assert_allclose(stats['avg_vel'][n], live[3])
    finally:
        run.close()


def test_heading_angles_are_recorded_when_velocities_are_not(tmp_path):
    rec, envir, swrm = _derived_run(tmp_path)
    run = planktos.load_run(rec.path)
    try:
        angles = run.angles(0)
        assert angles.shape == (len(run.times), swrm.N)
        v = ma.getdata(swrm.velocities)
        np.testing.assert_allclose(ma.getdata(angles[len(run.times) - 1]),
                                   np.arctan2(v[:, 1], v[:, 0]), atol=1e-6)
    finally:
        run.close()


def test_neither_is_recorded_when_velocities_are(tmp_path):
    # Storing velocities makes both derivable at render time, so writing them
    # would be paying for what is already there.
    envir = _envir()
    swrm = _swarm(envir)
    with envir.record(tmp_path / 'run',
                      store=('positions', 'velocities')) as rec:
        swrm.move(0.1, silent=True)
    run = planktos.load_run(rec.path)
    try:
        assert run.agent_stats(0) is None
        assert run.angles(0) is None
    finally:
        run.close()


def test_no_heading_angles_in_3d(tmp_path):
    # A 3D frame draws no heading markers, so there is no angle to record --
    # but the speed statistics are still printed and still needed.
    rec, envir, swrm = _derived_run(tmp_path, D=3)
    run = planktos.load_run(rec.path)
    try:
        assert run.angles(0) is None
        assert run.agent_stats(0) is not None
    finally:
        run.close()


def test_the_statistics_ignore_agents_that_have_left(tmp_path):
    # Only agents still in the domain contribute, which is what
    # _calc_basic_stats does with the same numbers.
    envir = _envir()
    swrm = _swarm(envir, n=4)
    swrm.shared_props['cov'] = np.eye(2) * 0.01
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rec = envir.record(tmp_path / 'run', store=('positions',))
        swrm.move(0.1, silent=True)
        for name in ('positions', 'velocities', 'accelerations'):
            getattr(swrm, name)[0] = ma.masked
        swrm.move(0.1, silent=True)
        envir.stop_recording()

    run = planktos.load_run(rec.path)
    try:
        stats = run.agent_stats(0)
        live = swrm._calc_basic_stats(DIM3=False)
        assert stats['avg_spd'][-1] == pytest.approx(live[4])
    finally:
        run.close()


def test_a_partial_angle_series_is_refused_like_any_other(tmp_path):
    rec, envir, swrm = _derived_run(tmp_path)
    (rec.path / 'agents' / 'swarm00_ang_0001.npy').unlink()
    with pytest.raises(ValueError, match='missing chunk'):
        planktos.load_run(rec.path)


# --------------------------------------------------------------------------- #
#                           the opt-in props series                            #
# --------------------------------------------------------------------------- #
# store=(..., 'props') keeps the whole DataFrame per capture rather than only
# the checkpoint's latest copy. Opt-in because it is the one thing here that
# scales with run length as well as with swarm size.

class _Ageing(planktos.Swarm):
    '''Increments a prop inside the move, which is where a model does it.'''

    def after_move(self, dt):
        self.props['stage'] = self.props['stage'] + 1


def _props_run(tmp_path, steps=5, chunk_size=2, n=4, cls=None):
    envir = _envir()
    swrm = (cls or planktos.Swarm)(swarm_size=n, envir=envir, seed=1,
                                   init=np.full((n, 2), 2.0),
                                   store_prop_history=True)
    swrm.shared_props['cov'] = np.eye(2) * 0.01
    swrm.add_prop('stage', np.arange(n))
    swrm.add_prop('tag', ['a', 'b', 'c', 'd'][:n])
    swrm.add_prop('percov', [np.eye(2) * 0.01 * (i + 1) for i in range(n)])
    with envir.record(tmp_path / 'run', store=('positions', 'props'),
                      chunk_size=chunk_size) as rec:
        for _ in range(steps):
            swrm.move(0.1, silent=True)
    return rec, envir, swrm


def test_the_props_series_matches_the_history_it_mirrors(tmp_path):
    # Capture j is full_props_history[j], the same convention positions use.
    rec, envir, swrm = _props_run(tmp_path, cls=_Ageing)
    run = planktos.load_run(rec.path)
    try:
        frames = run.props(0)
        live = list(swrm.props_history) + [swrm.props]
        assert len(frames) == len(run.times) == len(live)
        for got, want in zip(frames, live):
            assert got['stage'].tolist() == want['stage'].tolist()
            assert list(got['tag']) == list(want['tag'])
            np.testing.assert_array_equal(np.stack(got['percov']),
                                          np.stack(want['percov'].array))
    finally:
        run.close()


def test_a_props_column_of_arrays_spills_out_of_the_csv(tmp_path):
    # Such a column renders to csv as a broken multi-line row, so it goes to a
    # .npy beside it -- the same split the checkpoint makes.
    rec, envir, swrm = _props_run(tmp_path)
    agents = rec.path / 'agents'
    header = (agents / 'swarm00_props_0000.csv').read_text().splitlines()[0]
    assert header == 'capture,agent,stage,tag'
    assert sorted(p.name for p in agents.glob('swarm00_prop-*.npy')) == [
        'swarm00_prop-percov_0000.npy', 'swarm00_prop-percov_0001.npy',
        'swarm00_prop-percov_0002.npy']


def test_the_props_csv_is_readable_and_indexed_by_capture_and_agent(tmp_path):
    rec, envir, swrm = _props_run(tmp_path, cls=_Ageing)
    lines = (rec.path / 'agents' /
             'swarm00_props_0000.csv').read_text().splitlines()
    # chunk 0 holds chunk_size captures, one row per agent in each
    assert len(lines) - 1 == 2 * swrm.N
    assert lines[1].startswith('0,0,')
    assert lines[1 + swrm.N].startswith('1,0,')


def test_a_props_series_edited_in_place_is_not_rewritten_by_later_captures(
        tmp_path):
    # The buffer outlives the capture, so holding a reference to the live frame
    # would let an in-place edit rewrite every capture still waiting to flush.
    rec, envir, swrm = _props_run(tmp_path, cls=_Ageing, chunk_size=100)
    run = planktos.load_run(rec.path)
    try:
        stages = [f['stage'].tolist() for f in run.props(0)]
        assert stages[0] != stages[-1], 'every capture holds the same frame'
        assert stages[0] == list(range(swrm.N))
    finally:
        run.close()


def test_props_are_not_stored_unless_asked_for(tmp_path):
    rec, envir, swrm = _derived_run(tmp_path)
    run = planktos.load_run(rec.path)
    try:
        assert run.props(0) is None
    finally:
        run.close()


def test_a_restored_run_gets_its_props_history_back(tmp_path):
    rec, envir, swrm = _props_run(tmp_path, cls=_Ageing)
    run = planktos.load_run(rec.path)
    try:
        rebuilt, (resumed,) = run.restore()
    finally:
        run.close()
    assert len(resumed.props_history) == len(swrm.props_history)
    for got, want in zip(resumed.props_history, swrm.props_history):
        assert got['stage'].tolist() == want['stage'].tolist()
    # A list rather than None is what store_prop_history means, so the resumed
    # run goes on keeping a history as the original did.
    resumed.props['stage'] = resumed.props['stage']
    resumed.move(0.1, silent=True)
    assert len(resumed.props_history) == len(swrm.props_history) + 1
# --------------------------------------------------------------------------- #
#                      resuming from an arbitrary capture                      #
# --------------------------------------------------------------------------- #
# restore(capture=j) rebuilds at capture j rather than at the end of the run.
# Only the per-capture series can come from j; everything else is the run's
# final state, and the printed notice is what says which is which.

def test_restore_at_a_capture_winds_the_state_back_to_it(tmp_path):
    envir = _envir()
    swrm = _swarm(envir)
    with envir.record(tmp_path / 'run') as rec:
        for _ in range(5):
            swrm.move(0.1, silent=True)
    full = _stack([*swrm.pos_history, swrm.positions])

    run = planktos.load_run(rec.path)
    try:
        rebuilt, (resumed,) = run.restore(capture=2)
    finally:
        run.close()
    np.testing.assert_allclose(ma.getdata(resumed.positions), full[2])
    assert rebuilt.time == pytest.approx(0.2)
    assert len(rebuilt.time_history) == 2
    # pos_history and time_history must come out the same length or every frame
    # a plot draws is misaligned.
    assert len(resumed.pos_history) == len(rebuilt.time_history)
    np.testing.assert_allclose(_stack(resumed.pos_history), full[:2])


def test_restore_at_the_last_capture_is_the_default_restore(tmp_path):
    envir = _envir()
    swrm = _swarm(envir)
    with envir.record(tmp_path / 'run') as rec:
        for _ in range(4):
            swrm.move(0.1, silent=True)
    run = planktos.load_run(rec.path)
    try:
        plain, (a,) = run.restore()
        at_end, (b,) = run.restore(capture=-1)
    finally:
        run.close()
    assert plain.time == at_end.time
    np.testing.assert_array_equal(ma.getdata(a.positions),
                                  ma.getdata(b.positions))
    assert len(a.pos_history) == len(b.pos_history)


def test_a_capture_outside_the_archive_is_refused(tmp_path):
    envir = _envir()
    _swarm(envir)
    with envir.record(tmp_path / 'run') as rec:
        pass
    run = planktos.load_run(rec.path)
    try:
        with pytest.raises(IndexError, match='outside'):
            run.restore(capture=7)
    finally:
        run.close()


def test_a_resumed_run_carries_on_from_the_capture_it_was_given(tmp_path):
    # The point of the feature: five more steps from capture j, finite and in
    # the domain, with the history joining up rather than jumping.
    envir = _envir()
    swrm = _swarm(envir)
    swrm.shared_props['cov'] = np.eye(2) * 0.01
    with envir.record(tmp_path / 'run') as rec:
        for _ in range(6):
            swrm.move(0.1, silent=True)
    run = planktos.load_run(rec.path)
    try:
        rebuilt, (resumed,) = run.restore(capture=3)
    finally:
        run.close()
    for _ in range(5):
        resumed.move(0.1, silent=True)
    assert rebuilt.time == pytest.approx(0.8)
    assert len(resumed.pos_history) == len(rebuilt.time_history) == 8
    assert np.all(np.isfinite(ma.getdata(resumed.positions)))


def test_restore_at_a_capture_says_what_it_could_not_take_from_there(capsys,
                                                                     tmp_path):
    envir = _envir()
    swrm = _swarm(envir)
    with envir.record(tmp_path / 'run') as rec:
        for _ in range(3):
            swrm.move(0.1, silent=True)
    run = planktos.load_run(rec.path)
    capsys.readouterr()      # record()'s own store= notice
    try:
        run.restore()
        assert capsys.readouterr().out == '', 'the default restore is quiet'
        run.restore(capture=1)
        out = capsys.readouterr().out
        run.restore(capture=3)
        at_end = capsys.readouterr().out
    finally:
        run.close()
    assert 'Restoring at capture 1 of 0-3 (t=0.1)' in out
    # The default store keeps none of these, so all come from the end state.
    assert ('taking velocities, props, shared_props from the end of the run'
            in out)
    # Nothing is substituted at the last capture: the checkpoint is that state.
    assert 'velocities' not in at_end and 'shared_props' not in at_end


def test_a_stored_series_is_taken_from_the_capture_not_the_end(tmp_path):
    envir = _envir()
    swrm = planktos.Swarm(swarm_size=4, envir=envir, seed=1,
                          init=np.full((4, 2), 2.0))
    swrm.shared_props['cov'] = np.eye(2) * 0.01
    with envir.record(tmp_path / 'run',
                      store=('positions', 'velocities')) as rec:
        for _ in range(5):
            swrm.move(0.1, silent=True)
    full_vel = _stack([*swrm.vel_history, swrm.velocities])

    run = planktos.load_run(rec.path)
    try:
        _, (resumed,) = run.restore(capture=2)
    finally:
        run.close()
    np.testing.assert_allclose(ma.getdata(resumed.velocities), full_vel[2])
    assert not np.allclose(full_vel[2], full_vel[-1]), (
        'the velocities never varied, so this proves nothing')


def test_the_props_series_is_taken_from_the_capture_too(tmp_path):
    rec, envir, swrm = _props_run(tmp_path, cls=_Ageing, steps=5)
    live = [*swrm.props_history, swrm.props]
    run = planktos.load_run(rec.path)
    try:
        _, (resumed,) = run.restore(capture=2)
    finally:
        run.close()
    assert resumed.props['stage'].tolist() == live[2]['stage'].tolist()
    assert resumed.props['stage'].tolist() != live[-1]['stage'].tolist()
    assert len(resumed.props_history) == 2
    assert resumed.props_history[0]['stage'].tolist() ==         live[0]['stage'].tolist()


def test_a_swarm_that_had_not_joined_yet_is_not_restored(tmp_path):
    # Restoring it would hand back a swarm whose every agent is masked, which
    # reads as "they all left the domain" rather than "they were not there".
    envir = _envir()
    first = _swarm(envir, seed=1)
    with envir.record(tmp_path / 'run') as rec:
        for _ in range(4):
            first.move(0.1, silent=True)
        late = envir.add_swarm(swarm_size=2, seed=9, init=np.full((2, 2), 3.0))
        late.shared_props['cov'] = np.zeros((2, 2))
        for _ in range(3):
            envir.move_swarms(0.1, silent=True)

    run = planktos.load_run(rec.path)
    try:
        with pytest.warns(UserWarning, match='did not exist yet'):
            rebuilt, swarms = run.restore(capture=2)
        _, both = run.restore(capture=6)
    finally:
        run.close()
    assert len(swarms) == 1 and rebuilt.swarms == swarms
    assert len(both) == 2
# --------------------------------------------------------------------------- #
#                        the opt-in shared_props series                        #
# --------------------------------------------------------------------------- #
# store=(..., 'shared_props') keeps the shared_props dict per capture, folded
# into the per-swarm sidecar the speed statistics already write on the same
# cadence. O(T) whatever the swarm size, and its own token because that has
# nothing to do with whether the O(N.T) per-agent DataFrame was wanted.

class _Ramping(planktos.Swarm):
    '''Ramps a shared prop, and adds then drops another partway through.'''

    def after_move(self, dt):
        self.shared_props['mu'] = self.shared_props['mu'] + np.array([0.5, 0.0])
        step = len(self.envir.time_history)
        if step == 2:
            self.shared_props['late'] = 3.0
        elif step == 4:
            del self.shared_props['late']


def _shared_run(tmp_path, steps=6, store=('positions', 'shared_props'),
                cls=_Ramping, chunk_size=100):
    envir = _envir()
    swrm = cls(swarm_size=3, envir=envir, seed=1, init=np.full((3, 2), 2.0))
    swrm.shared_props['cov'] = np.zeros((2, 2))
    swrm.shared_props['mu'] = np.array([1.0, 0.0])
    with envir.record(tmp_path / 'run', store=store,
                      chunk_size=chunk_size) as rec:
        for _ in range(steps):
            swrm.move(0.1, silent=True)
    return rec, envir, swrm


def test_the_shared_props_series_follows_a_ramping_value(tmp_path):
    rec, envir, swrm = _shared_run(tmp_path)
    run = planktos.load_run(rec.path)
    try:
        mu = run.shared_props(0)['mu']
        assert len(mu) == len(run.times)
        np.testing.assert_allclose(
            ma.getdata(mu)[:, 0], 1.0 + 0.5 * np.arange(len(run.times)))
    finally:
        run.close()


def test_a_shared_prop_edited_in_place_is_not_rewritten_by_later_captures(
        tmp_path):
    # np.asarray hands back the caller's own buffer for an ndarray, so without
    # a copy an in-place edit rewrites every capture already recorded.
    class _InPlace(planktos.Swarm):
        def after_move(self, dt):
            self.shared_props['cov'][0, 0] += 1.0

    rec, envir, swrm = _shared_run(tmp_path, cls=_InPlace)
    run = planktos.load_run(rec.path)
    try:
        cov = ma.getdata(run.shared_props(0)['cov'])
        np.testing.assert_allclose(cov[:, 0, 0], np.arange(len(run.times)))
    finally:
        run.close()


def test_a_key_that_appears_and_vanishes_is_masked_where_it_was_not_there(
        tmp_path):
    rec, envir, swrm = _shared_run(tmp_path)
    run = planktos.load_run(rec.path)
    try:
        late = run.shared_props(0)['late']
        assert list(ma.getmaskarray(late)) == [True, True, True, False, False,
                                               True, True]
        assert late[3] == pytest.approx(3.0)
        # A key that was there at every capture carries no mask at all.
        assert not ma.getmaskarray(run.shared_props(0)['mu']).any()
    finally:
        run.close()


def test_a_shared_prop_that_changes_shape_is_refused_by_name(tmp_path):
    # It cannot be stacked into a series at all, so it is refused rather than
    # written in a form that will not read back.
    class _Reshaping(planktos.Swarm):
        def after_move(self, dt):
            if len(self.envir.time_history) == 2:
                self.shared_props['cov'] = np.zeros((3, 3))

    with pytest.raises(ValueError, match="'cov' changed shape"):
        _shared_run(tmp_path, cls=_Reshaping)


def test_a_shared_prop_that_needs_pickle_is_dropped_by_name(tmp_path):
    # Dropped rather than fatal, as the checkpoint drops the same value, and
    # warned once per key rather than once per capture.
    class _Opaque(planktos.Swarm):
        def after_move(self, dt):
            self.shared_props['thing'] = object()

    with pytest.warns(UserWarning) as caught:
        rec, envir, swrm = _shared_run(tmp_path, cls=_Opaque)
    series = [w for w in caught
              if "shared_props 'thing'" in str(w.message)
              and 'series' in str(w.message)]
    assert len(series) == 1, 'warned once per capture rather than once per key'
    run = planktos.load_run(rec.path)
    try:
        assert 'thing' not in run.shared_props(0)
        assert 'mu' in run.shared_props(0)
    finally:
        run.close()


def test_shared_props_are_not_stored_unless_asked_for(tmp_path):
    rec, envir, swrm = _shared_run(tmp_path, store=('positions',))
    run = planktos.load_run(rec.path)
    try:
        assert run.shared_props(0) is None
        # The sidecar still holds the statistics; it is one file for both.
        assert run.agent_stats(0) is not None
    finally:
        run.close()


def test_the_series_rides_beside_velocities_rather_than_needing_their_absence(
        tmp_path):
    # The sidecar was written only when velocities were absent, so gating the
    # series on 'props' would have left this combination nowhere to write.
    rec, envir, swrm = _shared_run(
        tmp_path, store=('positions', 'velocities', 'shared_props'))
    run = planktos.load_run(rec.path)
    try:
        assert run.agent_stats(0) is None, 'velocities were stored'
        assert run.shared_props(0) is not None
    finally:
        run.close()


def test_restore_at_a_capture_takes_shared_props_from_there(tmp_path):
    rec, envir, swrm = _shared_run(tmp_path)
    run = planktos.load_run(rec.path)
    try:
        _, (resumed,) = run.restore(capture=3)
    finally:
        run.close()
    np.testing.assert_allclose(resumed.shared_props['mu'], [2.5, 0.0])
    assert resumed.shared_props['late'] == pytest.approx(3.0)
    assert not np.allclose(swrm.shared_props['mu'], [2.5, 0.0]), (
        'mu never ramped, so this proves nothing')


def test_a_key_gone_by_the_capture_does_not_come_back_from_the_checkpoint(
        tmp_path):
    # The checkpoint holds the run's final dict, so a merge rather than a
    # replacement would resurrect a key the run had deleted.
    rec, envir, swrm = _shared_run(tmp_path)
    assert 'late' not in swrm.shared_props
    run = planktos.load_run(rec.path)
    try:
        _, (before,) = run.restore(capture=1)
        _, (after,) = run.restore(capture=5)
    finally:
        run.close()
    assert 'late' not in before.shared_props
    assert 'late' not in after.shared_props


def test_the_notice_stops_substituting_what_the_series_now_records(capsys,
                                                                   tmp_path):
    rec, envir, swrm = _shared_run(tmp_path)
    run = planktos.load_run(rec.path)
    capsys.readouterr()      # record()'s own store= notice
    try:
        run.restore(capture=2)
    finally:
        run.close()
    out = capsys.readouterr().out
    assert 'taking velocities, props from the end of the run' in out
    assert 'shared_props' not in out
def test_the_series_sidecar_lands_on_the_chunk_boundary(tmp_path):
    # A regression lock: the sidecar was written only by flush() and close(),
    # so a hard kill lost the whole of it while every chunk file survived --
    # and restore(capture=j) then fell back to the end-of-run shared_props
    # while the notice said it had taken them from j.
    envir = _envir()
    swrm = _Ramping(swarm_size=3, envir=envir, seed=1,
                    init=np.full((3, 2), 2.0))
    swrm.shared_props['cov'] = np.zeros((2, 2))
    swrm.shared_props['mu'] = np.array([1.0, 0.0])
    rec = envir.record(tmp_path / 'run', store=('positions', 'shared_props'),
                       chunk_size=2)
    for _ in range(5):
        swrm.move(0.1, silent=True)
    # No stop(): this is what a hard kill leaves on disk.
    sidecar = rec.path / 'agents' / 'swarm00_series.npz'
    assert sidecar.is_file(), 'the sidecar did not survive the chunk boundary'

    # And it covers exactly the captures the chunks do, so the two cannot
    # disagree about how long the run was.
    run = planktos.load_run(rec.path)
    try:
        assert len(run.shared_props(0)['mu']) == len(run.times)
        assert len(run.agent_stats(0)['avg_spd']) == len(run.times)
    finally:
        run.close()
    rec.stop()


def test_a_short_series_sidecar_is_refused_like_a_short_chunk(tmp_path):
    rec, envir, swrm = _shared_run(tmp_path)
    path = rec.path / 'agents' / 'swarm00_series.npz'
    with np.load(path, allow_pickle=False) as data:
        truncated = {k: data[k][:-1] for k in data.files}
    np.savez(path, **truncated)
    with pytest.raises(ValueError, match='series'):
        planktos.load_run(rec.path)


def test_restore_says_so_when_a_promised_series_is_missing(tmp_path):
    # store= claims one, so its absence contradicts the notice already printed
    # and cannot be a silent fallback to the end of the run.
    rec, envir, swrm = _shared_run(tmp_path)
    (rec.path / 'agents' / 'swarm00_series.npz').unlink()
    run = planktos.load_run(rec.path)
    try:
        with pytest.warns(UserWarning, match='no shared_props series'):
            _, (resumed,) = run.restore(capture=2)
    finally:
        run.close()
    np.testing.assert_allclose(resumed.shared_props['mu'],
                               swrm.shared_props['mu'])
# --------------------------------------------------------------------------- #
#               appending to the archive a run was restored from               #
# --------------------------------------------------------------------------- #
# A resumed run used to write a second archive beside the first, since record()
# met the non-empty-directory rule and redirected. It continues the first now,
# and the trigger is a checkable fact rather than a remembered one: the
# archive's last capture is exactly where the Environment is, and the recording
# is being made the same way.
#
# The headline is test_an_appended_run_is_byte_identical_to_one_recorded_whole.
# If that holds, every consumer is automatically correct and nothing else about
# the feature needs arguing.

class _Ageing2(planktos.Swarm):
    '''Moves a prop and a shared prop every step, so every series varies.'''

    def after_move(self, dt):
        self.props['stage'] = self.props['stage'] + 1
        self.shared_props['mu'] = self.shared_props['mu'] + np.array([0.01, 0.])


def _fluid_source(tmp_path, with_vorticity=False):
    '''A writable copy of the fluid fixture, shared by the runs of one test.

    Never the committed fixture directory itself: under ``INUM`` the field is
    windowed, and a recording then writes per-dump vorticity **beside the
    source's own dumps**, which would both dirty the repository and make the
    regime depend on whether an earlier test had already written there.

    ``with_vorticity`` picks the fixture that already ships an ``Omega`` series.
    Two runs compared byte for byte have to see the same source in the same
    state, and a windowed run that writes vorticity changes that state for
    whoever records next -- correctly, since a source that ships the field is
    read rather than written.
    '''

    name = 'ib2d_fluid_vort_min' if with_vorticity else 'ib2d_fluid_min'
    dest = tmp_path / 'fluid_src'
    dest.mkdir(parents=True, exist_ok=True)
    for f in sorted((FIXTURES / name).glob('*.vtk')):
        shutil.copy(f, dest)
    return dest


def _fluid_envir(tmp_path, INUM=None, src=None):
    envir = planktos.Environment()
    envir.read_IB2d_fluid_data(str(src or _fluid_source(tmp_path)), dt=0.01,
                               print_dump=10, INUM=INUM)
    return envir


def _seeded_swarm(envir):
    swrm = _Ageing2(swarm_size=5, envir=envir, seed=7, store_prop_history=True)
    swrm.shared_props['cov'] = np.eye(2) * 1e-4
    swrm.shared_props['mu'] = np.array([0.1, 0.0])
    swrm.add_prop('stage', np.arange(5))
    swrm.add_prop('percov', [np.eye(2) * 0.01 * (i + 1) for i in range(5)])
    return swrm


def _record_run(path, steps, split=None, INUM=None, src=None, **kwargs):
    '''One run of ``steps`` steps, optionally stopped and resumed at ``split``.

    ``src`` is the fluid directory, which two runs being compared must share --
    the loader call is recorded in the provenance, path and all.
    '''

    envir = _fluid_envir(path.parent, INUM=INUM, src=src)
    swrm = _seeded_swarm(envir)
    if split is None:
        with envir.record(path, **kwargs) as rec:
            for _ in range(steps):
                swrm.move(0.01, silent=True)
        return rec.path
    with envir.record(path, **kwargs) as rec:
        for _ in range(split):
            swrm.move(0.01, silent=True)
    run = planktos.load_run(rec.path)
    try:
        rebuilt, (resumed,) = run.restore()
    finally:
        run.close()
    with rebuilt.record(path, **kwargs) as second:
        for _ in range(steps - split):
            resumed.move(0.01, silent=True)
    return second.path


def _tree(root):
    '''Every file under ``root``, by relative path, with its bytes hashed.'''

    return {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(root.rglob('*')) if f.is_file()}


ALL_SERIES = ('positions', 'velocities', 'props', 'shared_props')


@pytest.mark.parametrize('label,split,kwargs', [
    ('mid-chunk', 4, dict(chunk_size=3)),
    ('on a chunk boundary', 5, dict(chunk_size=3)),
    ('a chunk per capture', 3, dict(chunk_size=1)),
    ('every series stored', 4, dict(chunk_size=3, store=ALL_SERIES)),
    ('every series, on a boundary', 5, dict(chunk_size=3, store=ALL_SERIES)),
    ('a coarse capture schedule', 4, dict(chunk_size=3, capture_interval=2)),
    ('a quiver backdrop', 4, dict(chunk_size=3, fluid='quiver')),
    ('no fluid recorded', 4, dict(chunk_size=3, fluid=None)),
])
def test_an_appended_run_is_byte_identical_to_one_recorded_whole(
        label, split, kwargs, tmp_path):
    steps = 8 if kwargs.get('chunk_size', 100) > 1 else 6
    src = _fluid_source(tmp_path)
    whole = _tree(_record_run(tmp_path / 'whole', steps, src=src, **kwargs))
    joined = _tree(_record_run(tmp_path / 'joined', steps, split=split, src=src,
                               **kwargs))
    assert sorted(whole) == sorted(joined), 'the two archives hold different files'
    differ = [name for name in sorted(whole) if whole[name] != joined[name]]
    assert not differ, 'these differ between the two archives: {}'.format(differ)


@pytest.mark.parametrize('INUM', [4, None])
def test_a_windowed_run_appends_byte_identically_too(INUM, tmp_path):
    # The fluid half: per-dump vorticity already on disk must not be written
    # again, and the per-dump means must be seeded rather than left NaN for
    # every dump the appended stretch did not itself load.
    src = _fluid_source(tmp_path, with_vorticity=INUM is not None)
    whole = _tree(_record_run(tmp_path / 'whole', 8, INUM=INUM, src=src,
                              chunk_size=3))
    joined = _tree(_record_run(tmp_path / 'joined', 8, split=4, INUM=INUM,
                               src=src, chunk_size=3))
    assert sorted(whole) == sorted(joined)
    assert not [n for n in sorted(whole) if whole[n] != joined[n]]


def test_an_append_does_not_rewrite_vorticity_already_on_disk(tmp_path):
    # The byte-identical tests hold the source fixed by starting from a fixture
    # that already ships an Omega series, so they never exercise the regime that
    # WRITES one. This does: a windowed run over a source with no vorticity,
    # split across a restore. _written is seeded from the non-NaN rows of the
    # stored means, so the appended stretch re-derives nothing the first wrote.
    src = _fluid_source(tmp_path)
    assert not list(src.glob('Omega.*.vtk')), 'the fixture already ships one'

    path = _record_run(tmp_path / 'run', 8, split=4, INUM=4, src=src,
                       chunk_size=3)
    written = sorted(f.name for f in src.glob('Omega.*.vtk'))
    assert written, 'the windowed regime wrote no vorticity at all'
    # One per dump reached, none duplicated, and none left half-written.
    assert len(written) == len(set(written))
    assert not list(src.glob('*' + _archive_format.TMP_SUFFIX))
    assert not list(src.glob(_archive_format.TMP_DIRNAME))

    run = planktos.load_run(path)
    try:
        assert len(run.times) == 9
        means = run.dump_stats()['means']
        # Every dump whose vorticity is on disk was seen by the recording, so
        # its mean is there too -- the two halves of the fluid sidecar cannot
        # disagree about which dumps the run reached.
        covered = ~np.isnan(means).all(axis=1)
        assert covered.sum() >= len(written)
    finally:
        run.close()


def test_the_seam_holds_no_duplicate_capture(tmp_path):
    # RunRecorder takes capture 0 on construction, which on an append would
    # repeat the archive's last capture at the same timestamp.
    path = _record_run(tmp_path / 'run', 6, split=3, chunk_size=100)
    run = planktos.load_run(path)
    try:
        assert len(run.times) == 7
        assert np.all(np.diff(run.times) > 0), 'the seam repeated a capture'
    finally:
        run.close()


def test_the_tail_chunk_is_refilled_rather_than_restarted(tmp_path):
    # _validate_chunks refuses a short chunk in the middle of a series, so the
    # existing rows have to be read back into the buffer and carried on from.
    path = _record_run(tmp_path / 'run', 8, split=4, chunk_size=3)
    agents = path / 'agents'
    rows = [len(np.load(f, mmap_mode='r'))
            for f in sorted(agents.glob('swarm00_pos_*.npy'),
                            key=_archive_format._chunk_index_of)]
    assert rows == [3, 3, 3]
    # And load_run validates it rather than taking our word for it.
    planktos.load_run(path).close()


def test_the_metadata_is_not_rewritten_by_an_append(tmp_path):
    envir = _fluid_envir(tmp_path)
    swrm = _seeded_swarm(envir)
    with envir.record(tmp_path / 'run', chunk_size=3) as rec:
        for _ in range(4):
            swrm.move(0.01, silent=True)
    before = (rec.path / 'meta.json').read_bytes()
    grid_before = (rec.path / 'grid.npz').read_bytes()

    run = planktos.load_run(rec.path)
    try:
        rebuilt, (resumed,) = run.restore()
    finally:
        run.close()
    with rebuilt.record(rec.path, chunk_size=3):
        for _ in range(4):
            resumed.move(0.01, silent=True)
    assert (rec.path / 'meta.json').read_bytes() == before
    assert (rec.path / 'grid.npz').read_bytes() == grid_before


def test_the_capture_schedule_is_recorded_so_an_append_can_check_it(tmp_path):
    envir = _envir()
    _swarm(envir)
    with envir.record(tmp_path / 'run', capture_interval=3) as rec:
        pass
    meta = json.loads((rec.path / 'meta.json').read_text())
    assert meta['capture_interval'] == 3


def test_the_series_sidecar_is_seeded_rather_than_restarted(tmp_path):
    # It is rewritten whole from an in-memory accumulator, so an append that
    # does not read it back first leaves an archive whose statistics cover the
    # appended stretch only -- silently, since the file is well formed either
    # way. The same shape of silent loss on the fluid side is below.
    path = _record_run(tmp_path / 'run', 8, split=4, chunk_size=3,
                       store=('positions', 'shared_props'))
    run = planktos.load_run(path)
    try:
        assert len(run.times) == 9
        assert len(run.agent_stats(0)['avg_spd']) == 9
        mu = run.shared_props(0)['mu']
        assert len(mu) == 9
        # It ramps by 0.01 a step across the seam, with no flat stretch where
        # the earlier recording values would have been dropped.
        np.testing.assert_allclose(ma.getdata(mu)[:, 0],
                                   0.1 + 0.01 * np.arange(9))
    finally:
        run.close()


def test_the_fluid_statistics_are_seeded_rather_than_restarted(tmp_path):
    # The means are the one fluid array still kept per dump, so a dump the
    # appended stretch never loaded has to keep the mean taken of it the first
    # time round. NaN there means the dump was never reached, which is a fact
    # about the run rather than about the append -- so the check is that the
    # two archives agree, not that nothing is NaN.
    src = _fluid_source(tmp_path, with_vorticity=True)
    whole = _record_run(tmp_path / 'whole', 8, INUM=4, src=src, chunk_size=3)
    joined = _record_run(tmp_path / 'joined', 8, split=4, INUM=4, src=src,
                         chunk_size=3)
    a, b = planktos.load_run(whole), planktos.load_run(joined)
    try:
        means = a.dump_stats()['means']
        assert not np.isnan(means).all(), 'no dump was recorded at all'
        np.testing.assert_array_equal(means, b.dump_stats()['means'])
        for name in ('vmax', 'vort_absmax'):
            np.testing.assert_array_equal(a.dump_stats()[name],
                                          b.dump_stats()[name])
    finally:
        a.close()
        b.close()


def test_the_notebook_workflow_makes_one_continuous_archive(tmp_path):
    # stop_recording(), a look at the data, and a second record() -- with no
    # restore anywhere. The trigger is the clock, not a remembered restore.
    envir = _fluid_envir(tmp_path)
    swrm = _seeded_swarm(envir)
    rec = envir.record(tmp_path / 'run', chunk_size=3)
    for _ in range(3):
        swrm.move(0.01, silent=True)
    envir.stop_recording()
    planktos.load_run(rec.path).close()          # the look at the data
    second = envir.record(tmp_path / 'run', chunk_size=3)
    for _ in range(3):
        swrm.move(0.01, silent=True)
    envir.stop_recording()

    assert second.path == rec.path
    run = planktos.load_run(rec.path)
    try:
        assert len(run.times) == 7
        np.testing.assert_allclose(run.times, 0.01 * np.arange(7))
    finally:
        run.close()


@pytest.mark.parametrize('kwargs,expected', [
    (dict(store=('positions', 'velocities')), 'store'),
    (dict(chunk_size=7), 'chunk_size'),
    (dict(capture_interval=2), 'capture_interval'),
    (dict(fluid='quiver'), 'fluid'),
])
def test_a_recording_made_differently_is_refused_not_redirected(
        kwargs, expected, tmp_path):
    # Quietly starting a second archive when the clock says the user is
    # continuing this one is the confusing outcome.
    envir = _fluid_envir(tmp_path)
    swrm = _seeded_swarm(envir)
    with envir.record(tmp_path / 'run', chunk_size=3) as rec:
        for _ in range(3):
            swrm.move(0.01, silent=True)
    with pytest.raises(ValueError, match=expected):
        envir.record(rec.path, **kwargs)


def test_an_archive_of_a_different_world_is_left_alone_not_continued(tmp_path):
    # The clock lines up, but the archive does not describe this Environment --
    # so it is not a continuation of that run at all, and the non-empty
    # directory rule applies as it always did.
    envir = _fluid_envir(tmp_path)
    swrm = _seeded_swarm(envir)
    with envir.record(tmp_path / 'run', chunk_size=3) as rec:
        for _ in range(3):
            swrm.move(0.01, silent=True)
    grid = dict(np.load(rec.path / 'grid.npz'))
    grid['L'] = grid['L'] * 2
    np.savez(rec.path / 'grid.npz', **grid)

    with pytest.warns(UserWarning, match='does not describe this Environment'):
        second = envir.record(rec.path, chunk_size=3)
    envir.stop_recording()
    assert second.path != rec.path


def test_a_swarm_not_at_the_last_capture_starts_a_new_archive(tmp_path):
    # The chunk files are written at a fixed shape, and a swarm that is not
    # where the archive left it is a different run: either way the archive is
    # left alone and the recording goes to a timestamped sibling.
    envir = _fluid_envir(tmp_path)
    swrm = _seeded_swarm(envir)
    with envir.record(tmp_path / 'run', chunk_size=3) as rec:
        for _ in range(3):
            swrm.move(0.01, silent=True)
    for replacement in (np.full((4, 2), 1.0),           # a different size
                        None):                          # same size, moved
        run = planktos.load_run(rec.path)
        try:
            rebuilt, (resumed,) = run.restore()
        finally:
            run.close()
        if replacement is None:
            replacement = ma.getdata(resumed.positions) + 1e-3
        resumed.positions = ma.masked_array(replacement)
        with pytest.warns(UserWarning, match='already holds data'):
            second = rebuilt.record(rec.path, chunk_size=3)
        second.stop()
        assert not second.appending and second.path != rec.path


class _Arrivals(planktos.Swarm):
    '''From after_move: retires any agent past x=4, then releases the lowest
    held-back row at (1, 2.5). A fixed-size pool with arrivals and departures.'''

    def after_move(self, dt):
        held = ma.getmaskarray(self.positions).all(axis=1)
        far = np.flatnonzero(~held & (ma.getdata(self.positions)[:, 0] > 4))
        if len(far):
            self.retire(far)
        held = ma.getmaskarray(self.positions).all(axis=1)
        if held.any():
            self.release(np.flatnonzero(held)[0], [1.0, 2.5])


def _arrivals_run(tmp_path, name, steps, src):
    # A fluid loaded from disk, since restore() replays the loader.
    envir = _fluid_envir(tmp_path, src=src)
    swrm = _Arrivals(swarm_size=5, envir=envir, seed=1,
                     init=np.full((5, 2), 1.0))
    swrm.shared_props['cov'] = np.zeros((2, 2))
    swrm.shared_props['mu'] = np.array([20.0, 0.0])    # one unit per step
    swrm.retire(slice(1, None))
    rec = envir.record(tmp_path / name, store=('positions', 'velocities'),
                       chunk_size=3)
    for _ in range(steps):
        swrm.move(0.05, silent=True)
    rec.stop()
    return rec, envir, swrm


def test_a_pool_with_arrivals_records_restores_and_appends(tmp_path):
    # Released and retired from after_move, a pool's archive holds exactly the
    # states the histories do, and a restored run continued into the same
    # archive matches one recorded whole -- with no change to the format.
    src = _fluid_source(tmp_path)
    rec, envir, swrm = _arrivals_run(tmp_path, 'run', 8, src)
    # agents both arrived and departed, so rows were reused
    assert ma.getmaskarray(ma.stack(swrm.full_pos_history)).any()
    assert not ma.getmaskarray(swrm.positions)[0].any()
    with planktos.load_run(rec.path) as run:
        np.testing.assert_array_equal(
            ma.filled(run.positions(0).asarray(), np.nan),
            ma.filled(ma.stack(swrm.full_pos_history), np.nan))
        np.testing.assert_array_equal(
            ma.filled(run.velocities(0).asarray(), np.nan),
            ma.filled(ma.stack(swrm.full_vel_history), np.nan))
        rebuilt, (resumed,) = run.restore()
    assert type(resumed) is _Arrivals
    with rebuilt.record(rec.path, store=('positions', 'velocities'),
                        chunk_size=3) as again:
        assert again.appending
        for _ in range(4):
            resumed.move(0.05, silent=True)

    whole, _, _ = _arrivals_run(tmp_path, 'whole', 12, src)
    with planktos.load_run(rec.path) as a, planktos.load_run(whole.path) as b:
        for series in ('positions', 'velocities'):
            np.testing.assert_array_equal(
                ma.filled(a.array(series).asarray(), np.nan),
                ma.filled(b.array(series).asarray(), np.nan))
    # Every state of the restored pool resolves for a plot, without drawing.
    source = _frames.FrameSource(resumed)
    for n in range(source.n_states):
        source.positions(n)
        source.stats(n, DIM3=False)


def test_a_fresh_run_is_not_appended_to_one_that_died_at_its_start(tmp_path):
    # A run that failed before its first step leaves an archive holding one
    # capture at t=0. A fresh run starting at t=0 in the same world matched the
    # time and fingerprint, was appended to it, and its capture 0 was the dead
    # run's starting positions.
    envir = _envir()
    planktos.Swarm(swarm_size=4, envir=envir, seed=1)
    with pytest.raises(RuntimeError):
        with envir.record(tmp_path / 'run'):
            raise RuntimeError('the model failed on its first step')

    envir = _envir()
    swrm = planktos.Swarm(swarm_size=4, envir=envir, seed=2)
    start = swrm.positions.copy()
    with pytest.warns(UserWarning, match='already holds data'):
        rec = envir.record(tmp_path / 'run')
    try:
        assert not rec.appending
        assert rec.path != tmp_path / 'run'
        for _ in range(2):
            swrm.move(0.1, silent=True)
    finally:
        rec.stop()
    with planktos.load_run(rec.path) as run:
        np.testing.assert_array_equal(run.positions(0)[0], start)


def test_a_second_append_continues_the_first(tmp_path):
    # Nothing about the step is once-only: each stretch seeds from whatever the
    # archive holds by then, including a tail chunk an earlier append grew.
    src = _fluid_source(tmp_path)
    envir = _fluid_envir(tmp_path, src=src)
    swrm = _seeded_swarm(envir)
    path = tmp_path / 'run'
    with envir.record(path, chunk_size=3):
        for _ in range(3):
            swrm.move(0.01, silent=True)
    for _ in range(2):
        run = planktos.load_run(path)
        try:
            envir, (swrm,) = run.restore()
        finally:
            run.close()
        with envir.record(path, chunk_size=3):
            for _ in range(3):
                swrm.move(0.01, silent=True)

    whole = _tree(_record_run(tmp_path / 'whole', 9, src=src, chunk_size=3))
    joined = _tree(path)
    assert sorted(whole) == sorted(joined)
    assert not [n for n in sorted(whole) if whole[n] != joined[n]]


def test_a_swarm_the_archive_holds_cannot_be_dropped_from_an_append(tmp_path):
    # A series that stops part way is a refusal rather than a silent gap, and
    # saying so at record() beats the writer complaining about mismatched swarm
    # sets at the first step after it.
    envir = _fluid_envir(tmp_path)
    first = _seeded_swarm(envir)
    second = planktos.Swarm(swarm_size=2, envir=envir, seed=6,
                            init=np.full((2, 2), 1.0))
    second.shared_props['cov'] = np.zeros((2, 2))
    with envir.record(tmp_path / 'run', chunk_size=100) as rec:
        for _ in range(2):
            envir.move_swarms(0.01, silent=True)
    run = planktos.load_run(rec.path)
    try:
        rebuilt, swarms = run.restore()
    finally:
        run.close()
    rebuilt.swarms = [swarms[0]]
    with pytest.raises(ValueError, match='not being recorded now'):
        rebuilt.record(rec.path, chunk_size=100)


def test_a_swarm_joining_the_appended_stretch_is_an_ordinary_late_swarm(
        tmp_path):
    envir = _fluid_envir(tmp_path)
    swrm = _seeded_swarm(envir)
    with envir.record(tmp_path / 'run', chunk_size=100) as rec:
        for _ in range(3):
            envir.move_swarms(0.01, silent=True)
    run = planktos.load_run(rec.path)
    try:
        rebuilt, (resumed,) = run.restore()
    finally:
        run.close()
    with rebuilt.record(rec.path, chunk_size=100):
        late = rebuilt.add_swarm(swarm_size=2, seed=9,
                                 init=np.full((2, 2), 1.0))
        late.shared_props['cov'] = np.zeros((2, 2))
        for _ in range(3):
            rebuilt.move_swarms(0.01, silent=True)

    run = planktos.load_run(rec.path)
    try:
        assert len(run.swarms) == 2
        assert run.first_capture(1) == 4
        assert len(run.times) == 7
    finally:
        run.close()
