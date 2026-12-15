'''
Swarm class of Planktos.

Created on Tues Jan 24 2017

Author: Christopher Strickland

Email: cstric12@utk.edu
'''

import sys, os, warnings
from pathlib import Path
import numpy as np
import numpy.ma as ma
from scipy import stats
import pandas as pd
if sys.platform == 'darwin': # OSX backend does not support blitting
    import matplotlib
    matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
from matplotlib import animation, colors
from matplotlib.path import Path as mPath

from ._environment import Environment
from . import _dataio, _frames, _geom, _ibc, motion

__author__ = "Christopher Strickland"
__email__ = "cstric12@utk.edu"
__copyright__ = "Copyright 2017, Christopher Strickland"


_ANGLE_FALLBACK = ("Using velocity for heading markers at past times: the props "
                   "'angle' column only describes the present unless a "
                   "property history is kept (store_prop_history=True).")


def _headings(source, n, velocities, sel=slice(None)):
    '''Heading angles for state n: those a recording stored in place of
    velocities, or else the angle of the given velocities.'''

    stored = source.angles(n)
    if stored is not None:
        return stored[sel]
    # Defined even at (0,0) by convention.
    return np.arctan2(velocities[sel, 1], velocities[sel, 0])


def _heading_angles(swarm, source, n, props, velocities, sel=None):
    '''Heading angles for state n (None for the present), and whether a props
    'angle' column was passed over for them.

    The 'angle' column gives the headings where it describes state n: at the
    present, or at any state when a property history is kept. Otherwise they
    come from _headings, and the second return value is True if there was an
    'angle' column, so that the caller can warn.

    Parameters
    ----------
    swarm : Swarm
    source : _frames.FrameSource
    n : int or None
        the state's index, as for source.positions
    props : pandas DataFrame
        the props for state n, from source.props
    velocities : ndarray
        the velocities for state n
    sel : iterable of int, optional
        the agents to return headings for; all of them if None
    '''

    present = n is None or n >= len(swarm.pos_history)
    if 'angle' in props and (present or swarm.props_history is not None):
        column = props['angle'] if sel is None else props.loc[sel, 'angle']
        return column, False
    angles = _headings(source, n, velocities,
                       slice(None) if sel is None else sel)
    return angles, 'angle' in props


def _vorticity_norm(vort, clip=None, norm=None):
    '''Colour limits for the RdBu vorticity backdrop, symmetric about zero.

    With ``clip``, the limits are (-clip, clip) and values beyond them are
    clipped. Otherwise they are plus and minus the largest finite ``|vort|``, or
    (-1, 1) for a field that is zero everywhere. A ``norm`` passed in is grown
    in place to those limits, and left as it is if it already spans them.

    Parameters
    ----------
    vort : ndarray
        the vorticity field being drawn
    clip : float, optional
        symmetric pseudocolor limit; overrides everything else
    norm : matplotlib Normalize, optional
        the norm in use, to be grown rather than replaced

    Returns
    -------
    matplotlib Normalize
    '''

    # RdBu is white at its midpoint, so symmetric limits keep a still fluid
    #   white. Growing the norm handed back each frame, rather than rescaling to
    #   the frame, holds the colours of a movie steady once a scale is reached.
    if clip is not None:
        return colors.Normalize(-abs(clip), abs(clip), clip=True)
    finite = np.abs(np.asarray(vort)[np.isfinite(vort)])
    vmax = float(finite.max()) if finite.size > 0 else 0.
    if vmax == 0.:
        # A uniformly zero field should read as uniformly white. Limits of
        # (0, 0) would instead send every cell to the bottom of the colormap.
        vmax = 1.
    if norm is None:
        return colors.Normalize(-vmax, vmax)
    if norm.vmax is None or vmax > norm.vmax:
        norm.vmin, norm.vmax = -vmax, vmax
    return norm


def _settle_steps(envir, steps, dt, keep_state):
    '''Stage 3 of a time step: apply boundary conditions to every Swarm, then
    run every after_move.

    Parameters
    ----------
    envir : Environment
    steps : list of (Swarm, dict)
        each Swarm with the step Swarm._propose_step returned for it, already
        committed
    dt : float
    keep_state : bool
        whether this step's starting state went into the histories

    Raises
    ------
    RuntimeError
        if a boundary condition or after_move raises, after marking the
        Environment's time None; a KeyboardInterrupt is re-raised as itself
    '''

    # Decided before any boundary condition runs, so that a swarm the step
    #   carries entirely out of the domain still gets its after_move.
    moving = [(s, step) for s, step in steps if not np.all(s.positions.mask)]
    try:
        for s, step in moving:
            s.apply_boundary_conditions(dt, ib_collisions=step['ib_collisions'])
        for s, _ in moving:
            s.after_move(dt)
    except BaseException as err:
        # Boundary conditions are applied one agent at a time, so the step now
        #   holds for some agents and not others; that state is left for
        #   inspection. Every swarm's histories were appended at commit, before
        #   anything here ran, so time_history gets the step's start time to
        #   match them, and envir.time becomes None, which move() and
        #   move_swarms() refuse to run on.
        # BaseException, so a Ctrl-C marks the state too. An interrupt is
        #   re-raised as itself, an error as a RuntimeError.
        if keep_state:
            envir.time_history.append(envir.time)
        envir.time = None
        if not isinstance(err, Exception):
            print("\nInterrupted partway through applying boundary "
                  "conditions or after_move, after agent positions had "
                  "already been updated. The step was applied to some "
                  "agents and not others, so positions, velocities, "
                  "accelerations and ib_collision_idx are all "
                  "unreliable and agents may be sitting inside an "
                  "immersed boundary. They are left as they are so the "
                  "state can be inspected.\n"
                  "envir.time has been set to None to mark this, and "
                  "no further moves are permitted until it is restored. "
                  "The histories were closed off consistently. To back "
                  "the step out and carry on:\n"
                  "    envir.time = envir.time_history.pop()\n"
                  "    swrm.positions = swrm.pos_history.pop()\n"
                  "    swrm.velocities = swrm.vel_history.pop()")
            raise
        raise RuntimeError(
            "Boundary conditions or after_move raised partway through this time "
            "step, after agent positions had already been updated. "
            "The step was applied to some agents and not others, so "
            "positions, velocities, accelerations and "
            "ib_collision_idx are all unreliable and agents may be "
            "sitting inside an immersed boundary. They are left as "
            "they are so the failure can be inspected.\n"
            "envir.time has been set to None to mark this state, and "
            "no further moves are permitted until it is restored. The "
            "histories were closed off consistently: time_history now "
            "matches pos_history, both ending with the state as it "
            "was when this step began. To back the step out and carry "
            "on, pop the last entry off each:\n"
            "    envir.time = envir.time_history.pop()\n"
            "    swrm.positions = swrm.pos_history.pop()\n"
            "    swrm.velocities = swrm.vel_history.pop()") from err


class _StepContacts:
    '''The boundaries each agent of a Swarm rests against at the end of the
    step Swarm.apply_boundary_conditions is settling.

    Attributes
    ----------
    mesh : dict
        mesh[n] is agent n's contacts with immersed mesh elements, a list of
        (element index, unit normal pointing toward the agent) pairs; an agent
        with none has no key. Swarm._apply_ib_result replaces the entry each
        time an IB check places the agent, so it is the last check's.
    walls : (N, D) int8 ndarray
        walls[n, dim] is the sign of the inward normal of a noflux wall that
        agent n rests against this step: 1 for the wall at x[dim] = 0, -1 for
        the wall at x[dim] = L[dim], and 0 for neither. An agent rests against
        a wall when clamped to it, or when a slide stops it where an element
        meets the wall. Each time a contact moves agent n,
        Swarm._apply_ib_result keeps the walls it still lies exactly on and
        adds those the check reports.
    stuck : (N,) bool ndarray
        True where a sticky collision stopped the agent, with mesh[n] the one
        element struck.
    '''

    def __init__(self, N, D):
        self.mesh = {}
        self.walls = np.zeros((N, D), dtype=np.int8)
        self.stuck = np.zeros(N, dtype=bool)


class Swarm:
    '''
    Fundamental Planktos object describing a group of similar agents.

    The Swarm class (alongside the Environment class) provides the main agent 
    functionality of Planktos. Each Swarm object should be thought of as a group 
    of similar (though not necessarily identical) agents. Planktos implements 
    agents in this way rather than as individual objects for speed purposes; it 
    is easier to vectorize a swarm of agents than individual agent objects, and 
    also much easier to plot them all, get data on them all, etc.

    The Swarm object contains all information on the agents' positions, 
    properties, and movement algorithm. It also handles plotting of the agents 
    and saving of agent data to file for further analysis.

    Initial agent velocities will be set as the local fluid velocity if present,
    otherwise zero. Assignment to the velocities attribute can be made directly 
    for other initial conditions.

    NOTE: To customize agent behavior, subclass this class and re-implement the
    method apply_agent_model (do not change the call signature).

    Parameters
    ----------
    swarm_size : int, default=100
        Number of agents in the Swarm. ignored when using the 'grid' init method. 
    envir : Environment object, optional
        Environment for the Swarm to exist in. Defaults to a newly initialized 
        Environment with all of the defaults.
    init : {'random', 'grid', ndarray}, default='random'
        Method for initializing agent positions.

        * 'random': Uniform random distribution throughout the domain
        * 'grid': Uniform grid on interior of the domain, including capability
          to leave out closed immersed structures. In this case, swarm_size 
          is ignored since it is determined by the grid dimensions.
          Requires the additional keyword parameters grid_dim and testdir.
        * 1D array: All positions set to a single point given by the x,y,[z] 
          coordinates of this array
        * 2D array: All positions as specified. Shape of array should be NxD, 
          where N is the number of agents and D is spatial dimension. In this 
          case, swarm_size is ignored.
    ib_condition : {None, 'sliding' (default), 'sticky'}
        Boundary condition for immersed boundaries

        * None: Will turn off all interactions with immersed boundaries
        * 'sliding': (default) No flux in the direction normal to the boundary; 
          any movement across the boundary will be subject to vector projection 
          onto the boundary within a given time step
        * 'sticky': The velocity at the boundary is zero - anything that hits 
          the boundary stops for the remainder of the time step.
    seed : int, optional
        Seed for random number generator
    shared_props : dictionary, optional
        dictionary of properties shared by all agents as name-value pairs. If 
        none are provided, four default properties will be created, 'mu' and 'cov', 
        corresponding to intrinsic mean drift and a covariance matrix for 
        brownian motion respectively, and 'name' and 'color corresponding to the 
        name of the swarm and its default color for plotting. 'mu' will be set 
        to an array of zeros with length matching the spatial dimension, and 
        'cov' will be set to an identity matrix of appropriate size according to 
        the spatial dimension. This allows the default agent behavior to be 
        unbiased brownian motion.

        Examples:

        * diam: diameter of the particles
        * m: mass of the particles
        * Cd: drag coefficient of the particles
        * cross_sec: cross-sectional area of the particles
        * R: density ratio
    props : Pandas dataframe of individual agent properties, optional
        Pandas dataframe of individual agent properties that vary between agents. 
        This is the method by which individual variation among the agents should 
        be specified. The number of rows in the dataframe should match the 
        number of agents. If no dataframe is supplied, an empty one will be 
        created. A column named 'angle' sets the 2D heading markers in plots:
        at the present, and at past times too when store_prop_history is True
        (otherwise past headings come from velocity).
    store_prop_history : bool
        Whether or not to keep a history of props at all time points
    name : string, optional
        Name of this swarm. Stored in shared_props.
    color : matplotlib color format 
        Default plotting color for swarm 
        (see https://matplotlib.org/stable/tutorials/colors/colors.html).
        Stored in shared_props. Can be overridden by supplying individual (and
        even time varying!) agent colors in a 'color' column of the props
        DataFrame.
    pool : object with a .map method, optional
        Worker pool used to parallelize per-agent immersed-boundary collision
        detection (the main runtime bottleneck when immersed meshes are present).
        Any object exposing ``.map(func, iterable)`` works, including
        ``multiprocessing.Pool``, ``concurrent.futures.ProcessPoolExecutor``, and
        ``concurrent.futures.ThreadPoolExecutor``; choose threads (shares memory,
        no pickling) or processes (true multi-core) just by which one you attach.
        Defaults to None, which runs serially and reproduces the unparallelized
        behavior exactly. The pool is created and owned by the user (Planktos does
        not shut it down). A process-based pool (e.g. ProcessPoolExecutor) is
        recommended and is mainly beneficial for the expensive moving-boundary
        case; for cheap static-mesh collisions, or for thread-based pools, the
        per-agent dispatch overhead can outweigh the work and reduce performance,
        so benchmark before relying on it. The pool is also accessible as
        ``self.pool``
        inside apply_agent_model for user subclasses, but the default agent model
        does not use it; note that parallelizing a custom stochastic agent model
        requires independent per-worker RNG streams (e.g.
        ``np.random.SeedSequence().spawn()``) to avoid shared-RNG contention.
    **kwargs : dict, optional
        keyword arguments to be used in the 'grid' initialization method or
        values to be set as a Swarm object property. In the latter case, these 
        values can be floats, ndarrays, or iterables, but keep in mind that
        problems will result with parsing if the number of agents is
        equal to the spatial dimension - this is to be avoided. This method of 
        specifying agent properties is deprecated: use the shared_props
        dictionary instead.

    Other Parameters
    ----------------
    grid_dim : tuple of int (x, y, [z])
        number of grid points in x, y, [and z] directions for 'grid' initialization
    testdir : {'x0', 'x1', 'y0', 'y1', ['z0'], ['z1']}, optional
        two character string for testing if grid points are in the interior of 
        an immersed structure and if so, masking them in the grid initialization. 
        The first char is x,y, or z denoting the dimensional direction of the 
        search ray, the second is either 0 or 1 denoting the direction 
        (backward vs. forward) along that direction. See documentation of 
        Swarm.grid_init for more information.

    Attributes
    ----------
    envir : Environment object
        Environment that this Swarm belongs to
    positions : masked array, shape Nx2 (2D) or Nx3 (3D)
        spatial location of all the agents in the swarm. the mask is False for 
        any row corresponding to an agent that is within the spatial boundaries 
        of the environment, otherwise the mask for the row is set to True and 
        the position of that agent is no longer updated
    N : read only property, int
        The current number of agents in the swarm, based on positions.shape[0]
    pos_history : list of masked arrays
        all previous position arrays are stored here. to get their corresponding 
        times, check the time_history attribute of the Swarm's Environment.
    full_pos_history : list of masked arrays
        same as pos_history, but also includes the positions attribute as the 
        last entry in the list
    velocities : masked array, shape Nx2 (2D) or Nx3 (3D)
        velocity of all the agents in the swarm. same masking properties as 
        positions
    vel_history : list of masked arrays
        all previous velocity arrays are stored here. to get their corresponding 
        times, check the time_history attribute of the Swarm's Environment.
    full_vel_history : list of masked arrays
        same as vel_history, but also includes the velocities attribute as the 
        last entry in the list
    accelerations : masked array, shape Nx2 (2D) or Nx3 (3D)
        accelerations of all the agents in the swarm. same masking properties as 
        positions
    ib_collision_idx : 1D array of int with length equal to the swarm size
        For each agent, the index of the mesh element that the agent collided with
        in the most recent time it moved. -1 if no collision.
    props : pandas DataFrame
        Pandas dataframe of individual agent properties that vary between agents. 
        This is the method by which individual variation among the agents should 
        be specified. A column named 'angle' sets the 2D heading markers in
        plots, as described for the props parameter.
    props_history : List of past Pandas DataFrames or None
        If not None, this list records individual agent attributes at all 
        previous points in time corresponding to the time_history attribute of 
        the Swarm's Environment.
    full_props_history : List of Pandas DataFrames or None
        props_history plus the current time version of props
    shared_props : dictionary
        dictionary of properties shared by all agents as name-value pairs. Must 
        include 'name' and 'color' indicating the name of the swarm and its 
        default color for plotting. 'mu' and 'cov' are required for Brownian 
        motion, and other properties may be required for other physics.
    rndState : numpy Generator object
        random number generator for this Swarm, seeded by the "seed" parameter
    pool : object with a .map method or None
        Worker pool used to parallelize per-agent immersed-boundary collision
        detection, as supplied by the "pool" parameter. None (the default) runs
        serially. See the parameter documentation above for guidance on choosing
        a pool; it is also accessible as self.pool inside apply_agent_model.

    Notes
    -----
    If the agent behavior you are looking for is simply brownian motion with 
    fluid advection, all you need to do is change the 'cov' entry in the 
    shared_props dictionary to a covariance matrix that matches the amount of 
    jitter you are looking for. You can also add fixed directional bias by 
    editing the 'mu' shared_props entry. This default behavior is then 
    accomplished by solving the relevant SDE using Euler steps, where the step 
    size is the dt argument of the move method which you call in a loop, e.g.::
    
        for ii in range(50):
            swm.move(0.1)

    In order to accommodate general, user-defined behavior algorithms, all other 
    agent behaviors should be explicitly specified by subclassing this Swarm 
    class and overriding the apply_agent_model method. This is easy, and takes the 
    following form: ::

        class myagents(planktos.Swarm):
            
            def apply_agent_model(self, dt):
                #
                # Put any calculations here that are necessary to determine
                #   where the agents should end up after a time step of length 
                #   dt assuming they don't run into a boundary of any sort. 
                #   Boundary conditions, mesh crossings, etc. will be handled 
                #   automatically by Planktos after this function returns. The
                #   new positions you return should be an ndarray of shape NxD
                #   where N is the number of agents in the swarm and D is the 
                #   spatial dimension of the system. Note that this method has
                #   full access to all of the Swarm attributes via the "self"
                #   argument. For example, self.positions will return an NxD 
                #   masked array of current agent positions. The one thing this 
                #   method SHOULD NOT do is set the positions, velocities, or 
                #   accelerations attributes of the Swarm. This will be handled 
                #   automatically after this method returns, and after boundary 
                #   conditions have been checked.

                return newpositions

    Then, when you create a Swarm object, create it using::
    
        swrm = myagents() # add Swarm parameters as necessary, as documented above

    This will create a Swarm object, but with your apply_agent_model method
    instead of the default one!

    Examples
    --------
    Create a default Swarm in an Environment with some fluid data loaded and
    tiled three times in x and y.

    >>> envir = planktos.Environment()
    >>> envir.read_IBAMR3d_vtk_data('../tests/IBAMR_test_data', d_start=5, d_finish=None)
    >>> envir.tile_domain(3,3)
    >>> swrm = Swarm(envir=envir)

    '''

    #######################################################################
    #####                        CONSTRUCTION                         #####
    #######################################################################


    def __init_subclass__(cls, **kwargs):
        '''Warn, at class definition, when a subclass overrides move() without
        calling Swarm.move.

        move() records the histories, applies boundary conditions, recomputes
        velocity and acceleration, and advances time. Agent behavior belongs in
        apply_agent_model, and post-step work in after_move. An override that
        calls super().move(...) passes without a warning.
        '''

        super().__init_subclass__(**kwargs)
        move = cls.__dict__.get('move')
        if move is None:
            return
        # An override counts as delegating if its code names super or move. An
        #   unusual spelling can slip past this, which costs only the warning.
        code = getattr(move, '__code__', None)
        if code is not None and ('super' in code.co_names or
                                 'move' in code.co_names):
            return
        warnings.warn(
            "{} overrides Swarm.move without appearing to call it. move() is "
            "the harness that records history, applies boundary conditions, "
            "recomputes velocity and acceleration, and advances time; "
            "replacing it drops all of that silently. Override "
            "apply_agent_model to change how agents move, and after_move to "
            "act on the result. If you meant to extend move(), call "
            "super().move(...) from the override.".format(cls.__name__),
            UserWarning, stacklevel=3)



    def __init__(self, swarm_size=100, envir=None, init='random',
                 ib_condition='sliding', seed=None, shared_props=None,
                 props=None, store_prop_history=False, name='organism',
                 color='darkgreen', pool=None, **kwargs):

        # use a new, 3D default Environment if one was not given. Or infer
        #   dimension from init if possible.
        if envir is None:
            if isinstance(init,str):
                self.envir = Environment(init_swarms=self, Lz=10)
            elif isinstance(init,np.ndarray) and len(init.shape) == 2:
                if init.shape[1] == 2:
                    self.envir = Environment(init_swarms=self)
                else:
                    self.envir = Environment(init_swarms=self, Lz=10)
            else:
                if len(init) == 2:
                    self.envir = Environment(init_swarms=self)
                else:
                    self.envir = Environment(init_swarms=self, Lz=10)
        else:
            try:
                assert envir.__class__.__name__ == 'Environment'
                envir.swarms.append(self)
                self.envir = envir
            except AssertionError as ae:
                print("Error: invalid Environment object.")
                raise ae

        # initialize random number generator
        self.rndState = np.random.default_rng(seed=seed)

        # initialize agent locations
        if isinstance(init,np.ndarray) and len(init.shape) == 2:
            swarm_size = init.shape[0]
        self.positions = ma.zeros((swarm_size, len(self.envir.L)))
        if isinstance(init,str):
            if init == 'random':
                print('Initializing Swarm with uniform random positions...')
                for ii in range(len(self.envir.L)):
                    self.positions[:,ii] = self.rndState.uniform(0, 
                                        self.envir.L[ii], self.N)
            elif init == 'grid':
                assert 'grid_dim' in kwargs, "Required key word argument grid_dim missing for grid init."
                x_num = kwargs['grid_dim'][0]; y_num = kwargs['grid_dim'][1]
                if len(self.envir.L) > 2:
                    z_num = kwargs['grid_dim'][2]
                else:
                    z_num = None
                if 'testdir' in kwargs:
                    testdir = kwargs['testdir']
                else:
                    testdir = None
                print('Initializing Swarm with grid positions...')
                self.positions = self.grid_init(x_num, y_num, z_num, testdir)
                swarm_size = self.N
            else:
                print("Initialization method {} not implemented.".format(init))
                print("Exiting...")
                raise NameError
        else:
            if isinstance(init,np.ndarray) and len(init.shape) == 2:
                assert init.shape[1] == len(self.envir.L),\
                    "Initial location data must be Nx{} to match number of agents.".format(
                    len(self.envir.L))
                self.positions[:,:] = init[:,:]
            else:
                for ii in range(len(self.envir.L)):
                    self.positions[:,ii] = init[ii]

        # Due to overloading of the __setattr__ method below, positions, velocities, 
        #   and accelerations should always have a hard mask automatically.

        # initialize agent velocities
        if self.envir.flow is not None:
            self.velocities = ma.array(self.get_fluid_drift(), mask=self.positions.mask.copy())
        else:
            self.velocities = ma.array(np.zeros((swarm_size, len(self.envir.L))), 
                                       mask=self.positions.mask.copy())

        # initialize agent accelerations
        self.accelerations = ma.array(np.zeros((swarm_size, len(self.envir.L))),
                                      mask=self.positions.mask.copy())

        # Initialize position and velocity history
        self.pos_history = []
        self.vel_history = []

        # Where the agents started the current time step. This is the movement
        #   segment's start point: apply_boundary_conditions tests the line
        #   from here to self.positions against every mesh element to decide
        #   whether an agent crossed a boundary and where to put it if it did.
        #   It is control state for the physics, kept separate from the
        #   recording in pos_history so that what gets recorded, and how often,
        #   cannot change what happens. Set by every loop that moves agents and
        #   then applies boundary conditions -- Swarm.move and the two inlined
        #   loops in Environment.calculate_FTLE. Before the first step the
        #   agents have not moved, so they start where they were constructed.
        #   _prev_velocities is the velocities at the step's start, from which
        #   apply_boundary_conditions sets accelerations, and is set by the
        #   same loops.
        self._prev_positions = self.positions.copy()
        self._prev_velocities = self.velocities.copy()

        # The model's end velocity for the step in progress, set by
        #   motion.Euler_brownian_motion as (returned positions, end velocity,
        #   drift) and consumed by _step_end_velocity. None outside a step.
        self._model_end_velocity = None
        # The drift, (N, D), that the recorded velocities include on top of an
        #   ODE's velocity state: Euler_brownian_motion subtracts it before
        #   handing self.velocities to the ODE. None when the recorded
        #   velocities are the state itself, as before the first step.
        self._velocity_drift = None
        self._warned_end_velocity = False

        # Initialize IB collision detection
        self.ib_collision_idx = np.full(swarm_size, -1) # will be set to mesh index if collision occurs
        self.ib_condition = ib_condition

        # Optional worker pool for parallelizing immersed-boundary collision
        #   detection. Any object exposing a .map(func, iterable) method works
        #   (e.g. multiprocessing.Pool, concurrent.futures.ProcessPoolExecutor,
        #   or ThreadPoolExecutor). None (default) runs serially. See
        #   apply_boundary_conditions. Also accessible as self.pool inside
        #   apply_agent_model for user subclasses, though the default agent model
        #   does not use it.
        self.pool = pool

        # initialize Dataframe of non-shared properties
        if props is None:
            self.props = pd.DataFrame()
            # with random cov
            # self.props = pd.DataFrame(
            #     {'start_pos': [tuple(self.positions[ii,:]) for ii in range(swarm_size)],
            #     'cov': [np.eye(len(self.envir.L))*(0.5+np.random.rand()) for ii in range(swarm_size)]}
            # )
        else:
            self.props = props
        if store_prop_history:
            self.props_history = []
        else:
            self.props_history = None

        # Dictionary of shared properties
        if shared_props is None:
            self.shared_props = {}
        else:
            self.shared_props = shared_props

        # Include necessary default properties if they aren't already set
        if 'mu' not in self.shared_props and 'mu' not in self.props:
            self.shared_props['mu'] = np.zeros(len(self.envir.L))
        if 'cov' not in self.shared_props and 'cov' not in self.props:
            self.shared_props['cov'] = np.eye(len(self.envir.L))
        if 'name' not in self.shared_props:
            self.shared_props['name'] = name
        if 'color' not in self.shared_props:
            self.shared_props['color'] = color

        # Record any kwargs as Swarm parameters
        for name, obj in kwargs.items():
            try:
                if isinstance(obj,np.ndarray) and obj.shape[0] == swarm_size and\
                    obj.shape[0] != len(self.envir.L):
                    self.props[name] = obj
                elif isinstance(obj,np.ndarray):
                    self.shared_props[name] = obj
                elif len(obj) == swarm_size and len(obj) != len(self.envir.L):
                    self.props[name] = obj
                else:
                    # convert iterable to ndarray first
                    self.shared_props[name] = np.array(obj)
            except TypeError:
                # Called len on something that wasn't iterable
                self.shared_props[name] = obj
                    


    # Make sure mask is always hardened for positions, velocities, and accelerations
    def __setattr__(self, name, value):
        if name in ['positions', 'velocities', 'accelerations']:
            assert isinstance(value, np.ndarray), name+" must be an array or masked array."
            if not isinstance(value, ma.masked_array):
                value = ma.masked_array(value)
            value.harden_mask()
        super().__setattr__(name, value)



    def grid_init(self, x_num, y_num, z_num=None, testdir=None):
        '''Return a flattened array which describes a regular grid of locations, 
        except potentially masking any grid points in the interior of a closed, 
        immersed structure. 
        
        The full, unmasked grid will be x_num by y_num [by z_num] on the 
        interior and boundaries of the domain. The output of this method is 
        appropriate for finding FTLE, and that is its main purpose. It will 
        automatically be called by the Environment class's calculate_FTLE method, 
        and if you want to initialize a Swarm with a grid this is possible by 
        passing the init='grid' keyword argument when the Swarm is created. 
        So there is probably no reason to use this method directly.

        Grid list moves in the [Z direction], Y direction, then X direction (due 
        to C order of memory layout).

        Parameters
        ----------
        x_num, y_num, [z_num] : int
            number of grid points in each direction
        testdir : {'x0', 'x1', 'y0', 'y1', ['z0'], ['z1']}, optional
            to check if a point is an interior to an immersed structure, a line 
            will be drawn from the point to a domain boundary. If the number 
            of immersed boundary intersections is odd, the point will be 
            considered interior and masked. This check will not be run at all 
            if testdir is None. Otherwise, specify a direction with one of the 
            following: 'x0','x1','y0','y1','z0','z1' (the last two for 
            3D problems only) denoting the dimension (x,y, or z) and the 
            direction (0 for negative, 1 for positive).

        Notes
        -----
        This algorithm is meant as a heuristic only! It is not guaranteed to mask 
        all interior grid points, and will mask non-interior points if there is 
        not a clear line from the point to one of the boundaries of the domain. 
        If this method fails for your geometry and better accuracy is needed, 
        use this method as a starting point and mask/unmask as necessary.
        '''

        # Form initial grid
        x_pts = np.linspace(0, self.envir.L[0], x_num)
        y_pts = np.linspace(0, self.envir.L[1], y_num)
        if z_num is not None:
            z_pts = np.linspace(0, self.envir.L[2], z_num)
            X1, X2, X3 = np.meshgrid(x_pts, y_pts, z_pts, indexing='ij')
            xidx, yidx, zidx = np.meshgrid(np.arange(x_num), np.arange(y_num), 
                                           np.arange(z_num), indexing='ij')
            DIM = 3
        elif len(self.envir.L) > 2:
            raise RuntimeError("Must specify z_num for 3D problems.")
        else:
            X1, X2 = np.meshgrid(x_pts, y_pts, indexing='ij')
            xidx, yidx = np.meshgrid(np.arange(x_num), np.arange(y_num), 
                                     indexing='ij')
            DIM = 2

        if testdir is None:
            if DIM == 2:
                return ma.array([X1.flatten(), X2.flatten()]).T
            else:
                return ma.array([X1.flatten(), X2.flatten(), X3.flatten]).T
        elif testdir[0] == 'z' and len(self.envir.L) < 3:
            raise RuntimeError("z-direction unavailable in 2D problems.")

        # Translate directional input
        startdim = [0,0]
        if testdir[0] == 'x':
            startdim[0] = 0
            if DIM == 2:
                perp_idx = 1
            else:
                perp_idx = [1,2]
        elif testdir[0] == 'y':
            startdim[0] = 1
            if DIM == 2:
                perp_idx = 0
            else:
                perp_idx = [0,2]
        elif testdir[0] == 'z':
            startdim[0] = 2
            perp_idx = [0,1]
        else:
            raise RuntimeError("Unrecognized value in testdir, {}.".format(testdir))
        try:
            startdim[1] = int(testdir[1]) - 1
        except ValueError:
            raise RuntimeError("Unrecognized value in testdir, {}.".format(testdir))
        
        # Idea: start on opposite side of domain as given direction and take a
            #   full grid on the boundary. See if there are intersections.
            #   If none, none of the points along that ray need to be tested further
            #   Otherwise, we are also given the intersection points. Use to
            #   deduce the rest.

        # startdim gives the dimension and index on which to place a grid
        
        # Convert X1, X2, X3 to masked arrays
        X1 = ma.array(X1)
        X2 = ma.array(X2)
        if DIM == 3:
            X3 = ma.array(X3)
            grids = [X1, X2, X3]
            idx_list = [xidx, yidx, zidx]
        else:
            grids = [X1, X2]
            idx_list = [xidx, yidx]

        # get a list of the gridpoints on correct side of the domain
        firstpts = []
        first_idx_list = []
        for X, idx in zip(grids,idx_list):
            if startdim[0] == 0:
                firstpts.append(X[startdim[1],...])
                first_idx_list.append(idx[startdim[1],...])
            elif startdim[0] == 1:
                firstpts.append(X[:,startdim[1],...])
                first_idx_list.append(idx[:,startdim[1],...])
            else:
                firstpts.append(X[:,:,startdim[1]])
                first_idx_list.append(idx[:,:,startdim[1]])
        firstpts = np.array([X.flatten() for X in firstpts]).T
        idx_vals = np.array([idx.flatten() for idx in first_idx_list]).T

        mesh = self.envir.ibmesh
        meshptlist = mesh.reshape((mesh.shape[0]*mesh.shape[1],mesh.shape[2]))
        for pt, idx in zip(firstpts,idx_vals):
            # for each pt in the grid, get a list of eligibible mesh elements as
            #   those who have a point within a cylinder of diameter envir.max_meshpt_dist
            if DIM == 3:
                pt_bool = np.linalg.norm(meshptlist[:,perp_idx]-pt[perp_idx], 
                    axis=1)<=self.envir.max_meshpt_dist/2
            else:
                pt_bool = np.abs(meshptlist[:,perp_idx]-pt[perp_idx])\
                    <=self.envir.max_meshpt_dist/2
            pt_bool = pt_bool.reshape((mesh.shape[0], mesh.shape[1]))
            close_mesh = mesh[np.any(pt_bool, axis=1)]

            endpt = np.array(pt)
            if startdim[1] == -1:
                endpt[startdim[0]] = 0
            else:
                endpt[startdim[0]] = self.envir.L[startdim[0]]

            # Get intersections
            if DIM == 2:
                intersections = _geom.seg_intersect_2D(pt, endpt,
                    close_mesh[:,0,:], close_mesh[:,1,:], get_all=True)
            else:
                intersections = _geom.seg_intersect_3D_triangles(pt, endpt,
                    close_mesh[:,0,:], close_mesh[:,1,:], close_mesh[:,2,:], get_all=True)

            # For completeness, we should also worry about edge cases where 
            #   intersections are not of mesh facets but of triangle points, but
            #   as a heuristic, we will ignore this. A tweaking of the number of
            #   grid points used could fix this problem in most cases, or it
            #   could be fixed by hand.

            if intersections is not None:
                # Sort the intersections by distance away from pt
                intersections = sorted(intersections, key=lambda x: x[1])

                # get list of all x,y, or z values for points along the ray
                #   (where the dimension matches the direction of the ray)
                if startdim[0] == 0:
                    current_pt_val = pt[0] - 10e-7
                    if DIM == 3:
                        val_list = X1[:,idx[1],idx[2]]
                    else:
                        val_list = X1[:,idx[1]]
                elif startdim[0] == 1:
                    current_pt_val = pt[1] - 10e-7
                    if DIM == 3:
                        val_list = X2[idx[0],:,idx[2]]
                    else:
                        val_list = X2[idx[0],:]
                else:
                    current_pt_val = pt[2] - 10e-7
                    val_list = X3[idx[0],idx[1],:]

                while len(intersections) > 0:
                    n = len(intersections)
                    intersection = intersections.pop(0)
                    if startdim[0] == 0:
                        intersect_val = intersection[0][0]
                    elif startdim[0] == 1:
                        intersect_val = intersection[0][1]
                    else:
                        intersect_val = intersection[0][2]

                    if current_pt_val < intersect_val:
                        pair = [current_pt_val, intersect_val]
                    else:
                        pair = [intersect_val, current_pt_val]
                    
                    # gather all points between current one and intersection
                    #   This will always mask points exactly on a mesh boundary
                    bool_list = np.logical_and(pair[0]<=val_list,val_list<=pair[1])

                    # set mask if number of intersections is odd
                    if n%2 == 1:
                        if startdim[0] == 0:
                            if DIM == 3:
                                X1[bool_list,idx[1],idx[2]] = ma.masked
                                X2[bool_list,idx[1],idx[2]] = ma.masked
                                X3[bool_list,idx[1],idx[2]] = ma.masked
                            else:
                                X1[bool_list,idx[1]] = ma.masked
                                X2[bool_list,idx[1]] = ma.masked
                        elif startdim[0] == 1:
                            if DIM == 3:
                                X1[idx[0],bool_list,idx[2]] = ma.masked
                                X2[idx[0],bool_list,idx[2]] = ma.masked
                                X3[idx[0],bool_list,idx[2]] = ma.masked
                            else:
                                X1[idx[0],bool_list] = ma.masked
                                X2[idx[0],bool_list] = ma.masked
                        else:
                            X1[idx[0],idx[1],bool_list] = ma.masked
                            X2[idx[0],idx[1],bool_list] = ma.masked
                            X3[idx[0],idx[1],bool_list] = ma.masked

                    # Update current_pt_val to latest intersection
                    current_pt_val = intersect_val

        # all points done.
        if DIM == 2:
            return ma.array([X1.flatten(), X2.flatten()]).T
        else:
            return ma.array([X1.flatten(), X2.flatten(), X3.flatten()]).T



    def _change_envir(self, envir):
        '''Manages a change from one Environment to another.

        Reached through Environment.add_swarm when it is handed a Swarm object
        rather than a size, and through Environment(init_swarms=...): that is
        how a Swarm built on its own (and so given a default Environment) is
        moved into the one it belongs in, and how Environment.calculate_FTLE
        adds its working copy.
        '''

        if self.positions.shape[1] != len(envir.L):
            if self.positions.shape[1] > len(envir.L):
                # Project swarm down to 2D
                self.positions = self.positions[:,:2]
                self.velocities = self.velocities[:,:2]
                self.accelerations = self.accelerations[:,:2]
                self._velocity_drift = None
                # Update known properties
                if 'mu' in self.shared_props:
                    self.shared_props['mu'] = self.shared_props['mu'][:2]
                    print('mu has been projected to 2D.')
                if 'mu' in self.props:
                    for n,mu in enumerate(self.props['mu']):
                        self.props['mu'][n] = mu[:2]
                    print('mu has been projected to 2D.')
                if 'cov' in self.shared_props:
                    self.shared_props['cov'] = self.shared_props['cov'][:2,:2]
                    print('cov has been projected to 2D.')
                if 'cov' in self.props:
                    for n,cov in enumerate(self.props['cov']):
                        self.props['cov'][n] = cov[:2,:2]
                    print('cov has been projected to 2D.')
                # warn about others
                other_props = [x for x in self.props if x not in ['mu', 'cov']]
                other_props += [x for x in self.shared_props if x not in ['mu', 'cov']]
                if len(other_props) > 0:
                    print('WARNING: other properties {} were not projected.'.format(other_props))
            else:
                raise RuntimeError("Swarm dimension smaller than new Environment dimension!"+
                    " Cannot scale up!")

        # Leave the old Environment before joining the new one. Without this a
        #   moved swarm stays in both lists: the old environment's move_swarms
        #   would go on moving it, and a recording there would go on capturing
        #   it. Identity, not equality -- Swarm defines no __eq__, and two
        #   swarms are never interchangeable anyway.
        # Nothing is removed when the swarm is not in that list to begin with,
        #   which is the case for calculate_FTLE's working copy: it is a shallow
        #   copy, so it already points at this Environment without being one of
        #   its swarms. That is also why the recording check sits inside the
        #   branch -- an FTLE field computed during a recording adds and drops a
        #   copy without changing which swarms are in the run, and must not be
        #   refused.
        old = self.envir
        if old is not None and any(s is self for s in old.swarms):
            old._refuse_while_recording()
            for n, s in enumerate(old.swarms):
                if s is self:
                    del old.swarms[n]
                    break

        self.envir = envir
        envir.swarms.append(self)


    #######################################################################
    #####                    STATE AND PROPERTIES                     #####
    #######################################################################


    @property
    def full_pos_history(self):
        '''History of self.positions, including present time.'''
        return [*self.pos_history, self.positions]
    


    @property
    def full_vel_history(self):
        '''History of self.velocities, including present time.'''
        return [*self.vel_history, self.velocities]



    @property
    def full_props_history(self):
        '''History of self.props, including present time.'''
        if self.props_history is not None:
            return [*self.props_history, self.props]
        else:
            return None



    @property
    def N(self):
        '''Return the number of agents based on the number of entries in
        self.positions'''
        return self.positions.shape[0]



    def get_prop(self, prop_name):
        '''Return the property requested as either a scalar (if shared) or a 
        numpy array, ready for use in vectorized operations (left-most index
        specifies the agent).
        
        Parameters
        ----------
        prop_name : str
            name of the property to return

        Returns
        -------
        property : float or ndarray
        '''

        if prop_name in self.props:
            if prop_name in self.shared_props:
                warnings.warn('Property {} exists '.format(prop_name)+
                'in both props and shared_props. Using the props version.')
            return np.stack(self.props[prop_name].array, axis=0).squeeze()
        elif prop_name in self.shared_props:
            return self.shared_props[prop_name]
        else:
            raise KeyError('Property {} not found.'.format(prop_name))



    def add_prop(self, prop_name, value, shared=False):
        '''Add a property, removing any property of the same name from the
        other store.

        Parameters
        ----------
        prop_name : str
            name of the property to add
        value : any
            value to set the property at; for a per-agent property, one value
            per agent
        shared : bool, default=False
            if True, value is shared by all agents and goes in shared_props. If
            False, value has one entry per agent and becomes a column of the
            props DataFrame.
        '''
        if shared:
            self.shared_props[prop_name] = value
            if prop_name in self.props:
                del self.props[prop_name]
        else:
            self.props[prop_name] = value
            if prop_name in self.shared_props:
                del self.shared_props[prop_name]


    #######################################################################
    #####                  AGENT MOVING AND MASKING                   #####
    #######################################################################


    def move(self, dt=1.0, ib_collisions='default', 
             update_time=True, silent=False):
        '''Move all organisms in the swarm over one time step of length dt.
        DO NOT override this method when subclassing; override apply_agent_model
        instead!!!

        Performs a lot of utility tasks such as updating the positions and 
        pos_history attributes, checking boundary conditions, and recalculating 
        the current velocities and accelerations attributes. While the
        Environment is recording with a capture_interval k, the histories keep
        only every k-th state.

        Parameters
        ----------
        dt : float
            length of time step to move all agents
        ib_collisions : {None, 'default', 'sliding', 'sticky'}
            Boundary condition for immersed boundaries. If 'default', use the 
            default found in self.ib_condition. If None, turn off all 
            interaction with immersed boundaries. In sliding collisions, 
            conduct recursive vector projection until the length of the original 
            vector is exhausted. In sticky collisions, just return the point of 
            intersection.
        update_time : bool, default=True
            whether or not to update the Environment's time by dt. There is no
            reason for a user to pass False, and while recording it warns,
            since a step that does not advance the time is not captured.
        silent : bool, default=False
            If True, suppress printing the updated time.

        Raises
        ------
        RuntimeError
            if the Environment holds more than one Swarm and update_time is
            True: call Environment.move_swarms instead. Also if an earlier step
            failed partway through, leaving envir.time None; the message says
            how to back that step out.

        See Also
        --------
        apply_agent_model :
            method that returns (but does not assign) the new positions of the
            swarm after the time step dt, which Planktos users override in order
            to specify their own, custom agent behavior.
        Environment.move_swarms :
            moves every Swarm in the Environment and then advances the time.
        '''

        self._refuse_if_failed()
        # Before any state changes, so a refused step leaves the time and every
        #   history as they were.
        self.envir._check_ibmesh_in_domain()

        # One Swarm cannot advance the environment clock while the others
        #   stand still: their histories would fall out of step with
        #   time_history, and with each other.
        if update_time and len(self.envir.swarms) > 1:
            raise RuntimeError(
                "This Environment holds {} Swarms, so no single Swarm can "
                "advance its time. Call\n"
                "    envir.move_swarms(dt)\n"
                "instead, which moves every Swarm and then advances the time "
                "once for all of them.".format(len(self.envir.swarms)))

        # Is the state this step begins from one of the ones kept? Asked once,
        #   here, and used for every history append and for the matching
        #   time_history append at the end.
        keep_state = self.envir._records_this_step()

        # The same three stages Environment.move_swarms runs across all of its
        #   swarms; here there is only the one.
        step = self._propose_step(dt, ib_collisions)
        self._commit_step(step, dt, keep_state)
        _settle_steps(self.envir, [(self, step)], dt, keep_state)

        # Record new time
        if update_time:
            if keep_state:
                self.envir.time_history.append(self.envir.time)
            self.envir.time += dt
            if not silent:
                print('time = {}'.format(np.round(self.envir.time,11)))
            # The environment has advanced one step, with every swarm moved
            #   (there is only one, or this would have raised above).
            self.envir._notify_step_complete()
        elif self.envir._recorder is not None:
            # update_time=False means the caller intends to advance the clock
            #   by hand, and a hand-rolled advance fires no hook -- so the step
            #   happens but the archive never sees it.
            warnings.warn(
                "move(update_time=False) while recording: this step will not "
                "be captured, because nothing here advances the environment "
                "time and the capture hook rides that advance. Use "
                "envir.move_swarms(dt) to move every swarm and advance the "
                "time together.", UserWarning)



    def apply_agent_model(self, dt):
        '''Returns the new agent positions after a time step of dt.

        THIS IS THE METHOD TO OVERRIDE IF YOU WANT DIFFERENT MOVEMENT! Do not 
        change the call signature.

        This method returns the new positions of all agents following a time 
        step of length dt, whether due to behavior, drift, or anything else. It 
        should not set the self.positions attribute. Similarly, self.velocities 
        and self.accelerations will automatically be updated outside of this 
        method using finite differences. The only attributes it should change is 
        if there are any user-defined, time-varying agent properties that should 
        be different after the time step (whether shared among all agents, and 
        thus in self.shared_props, or individual to each agent, and thus in 
        self.props). These can be altered directly or by using the add_prop 
        method of this class.

        In this default implementation, movement is a random walk with drift
        as given by an Euler step solver of the appropriate SDE for this process.
        Drift is the local fluid velocity plus self.get_prop('mu') ('mu' is a 
        shared_prop attribute), and the stochasticity is determined by the 
        covariance matrix self.get_prop('cov') ('cov' is also a shared_prop 
        attribute).

        Parameters
        ----------
        dt : float
            length of time step

        Returns
        -------
        ndarray :
            NxD array of new agent positions after a time step of dt given that 
            the agents started at self.positions. N is the number of agents and 
            D is the spatial dimension of the system.

        Notes
        -----
        When writing code for this method, it can be helpful to make use of the 
        ode generators and solvers in the planktos.motion module. Please see the 
        documentation for the functions of this module for options. 
        
        To access the current positions of each agent, use self.positions. 
        self.positions is a masked, NxD array of agent positions where the mask 
        refers to whether or not the agent has exited the domain. You do not 
        want to accidentally edit self.positions directly, so make sure that you 
        get a value copy of self.positions using self.positions.copy() whenever 
        that copy will be modified. Direct assignment of self.positions is by 
        reference.

        Similarly,self.velocities and self.accelerations will provide initial 
        velocities and accelerations for the time step for each agent 
        respectively. Use .copy() as necessary and do not directly assign to 
        these variables; they will be automatically updated later in the 
        movement process. 
        
        The get_fluid_drift method will return the fluid velocity at each agent 
        location using interpolation. Call it once outside of a loop for speed. 
        Similarly, the get_dudt method will return the time derivative of the 
        fluid velocity at the location of each agent. The get_fluid_mag_gradient 
        method will return the gradient of the magnitude of the fluid velocity 
        at the location of each agent.

        See Also
        --------
        get_prop : 
            given an agent/Swarm property name, return the value(s). When 
            accessing a property in Swarm.props, this can be preferred over 
            accessing the property directly, because instead of returning a
            pandas Series object (for a column in the DataFrame), it
            automatically converts to a numpy array first.
        add_prop : add a new agent/Swarm property or overwrite an old one
        get_fluid_drift : return the fluid velocity at each agent location
        get_dudt : return time derivative of fluid velocity at each agent
        get_fluid_mag_gradient : 
            return the gradient of the magnitude of the fluid velocity at each 
            agent
        '''

        # default behavior for Euler_brownian_motion is dift due to mu property
        #   plus local fluid velocity and diffusion given by cov property
        #   specifying the covariance matrix.
        return motion.Euler_brownian_motion(self, dt)



    def after_move(self, dt):
        '''This method is called after the Swarm's spatial positions have been 
        updated via apply_agent_model, but before the environment time has been 
        updated to the new time (prev time + dt).

        By default it does nothing, but you can override it in order to update 
        agent properties or other things that should be set based on the state 
        of the system at the end of the time step. For instance, you could use 
        it to color agents that satisfy certain criteria, or have them switch 
        state based upon their ending position.

        Parameters
        ----------
        dt : float
            length of time step
        '''
        pass


    ####################   the stages of a time step   ####################
    # move() runs these for one Swarm and Environment.move_swarms runs each
    #   across every Swarm before starting the next, so that every
    #   apply_agent_model sees all swarms as they were at the start of the step
    #   and every after_move sees them all where the step ended.
    # _settle_steps (top of this module) is called as Stage 3: it applies
    #   boundary conditions to every Swarm, immersed-boundary collisions
    #   included, and then runs every after_move.

    def _refuse_if_failed(self):
        '''Raise RuntimeError if an earlier step failed partway through.'''

        # envir.time is None after a step that raised partway through (see
        #   _settle_steps), so the agents hold a half-applied step.
        if self.envir.time is None:
            raise RuntimeError(
                "Cannot move: this Swarm/Environment is in an error state. A "
                "previous time step raised or was interrupted while boundary "
                "conditions were being applied, so agent positions, "
                "velocities, accelerations "
                "and ib_collision_idx hold a step that was applied to some "
                "agents but not others -- some may be inside an immersed "
                "boundary. envir.time was set to None to mark this.\n"
                "The recorded histories are complete and consistent up to and "
                "including the failed step. To back that step out and carry "
                "on, pop the last entry off each:\n"
                "    envir.time = envir.time_history.pop()\n"
                "    swrm.positions = swrm.pos_history.pop()\n"
                "    swrm.velocities = swrm.vel_history.pop()")


    def _propose_step(self, dt, ib_collisions):
        '''Stage 1: run apply_agent_model without assigning its result.

        Returns
        -------
        dict
            the step in progress: the state it starts from, the proposed
            positions (None when every agent is out of the domain), and the
            resolved ib_collisions
        '''

        if ib_collisions == 'default':
            ib_collisions = self.ib_condition

        # Saved to put in the history...
        old_positions = self.positions.copy()
        old_velocities = self.velocities.copy()
        # ...and handed to the boundary stage as this step's movement start
        #   point. It reads this rather than pos_history[-1] so that the
        #   physics does not depend on the recording; see __init__.
        self._prev_positions = old_positions
        self._prev_velocities = old_velocities
        # Copied before the model runs, since apply_agent_model may change props.
        old_props = (self.props.copy() if self.props_history is not None
                     else None)

        new_positions = None
        self._model_end_velocity = None
        if not np.all(self.positions.mask):
            # Marks the model as running, for release() to refuse.
            self._proposing = True
            try:
                new_positions = self.apply_agent_model(dt)
            finally:
                self._proposing = False

        return {'old_positions': old_positions,
                'old_velocities': old_velocities, 'old_props': old_props,
                'new_positions': new_positions, 'ib_collisions': ib_collisions}


    def _commit_step(self, step, dt, keep_state):
        '''Stage 2: assign the proposed positions, append the step's starting
        state to the histories, and set velocities to the model's end
        velocity. apply_boundary_conditions sets accelerations.'''

        if step['new_positions'] is not None:
            # The hardened mask keeps agents that have left out of the domain,
            #   whatever the model returned for them.
            self.positions[:,:] = step['new_positions']

        if keep_state:
            self.pos_history.append(step['old_positions'])
            self.vel_history.append(step['old_velocities'])
            if self.props_history is not None:
                self.props_history.append(step['old_props'])

        self.velocities[:,:] = self._step_end_velocity(
            step['new_positions'], step['old_positions'], dt)


    def _step_end_velocity(self, new_positions, old_positions, dt):
        '''The velocity at the end of the step apply_agent_model just took,
        before boundary conditions.

        This is the end velocity motion.Euler_brownian_motion left in
        self._model_end_velocity when new_positions is the very array it
        returned (an ode or a 2N-row mu, whole swarm stepped). Otherwise it is
        (self.positions - old_positions)/dt, with self.positions already set
        to the step's proposed positions. Consumes _model_end_velocity and
        sets _velocity_drift to match the velocity returned.

        Parameters
        ----------
        new_positions : array or None
            the array apply_agent_model returned, None if it did not run
        old_positions : masked array
            (N, D) positions at the start of the step
        dt : float
            the step's length

        Returns
        -------
        (N, D) array
        '''

        record = self._model_end_velocity
        self._model_end_velocity = None
        if record is not None:
            returned, end_vel, drift = record
            if returned is new_positions:
                self._velocity_drift = drift
                return end_vel
            if not self._warned_end_velocity:
                self._warned_end_velocity = True
                warnings.warn(
                    'apply_agent_model did not return the array '
                    'Euler_brownian_motion returned, so the end-of-step '
                    'velocity it computed was discarded and velocities are '
                    'the displacement over dt. Return that array unchanged '
                    'to keep the end velocity.', RuntimeWarning)
        self._velocity_drift = None
        return (self.positions - old_positions)/dt


    ##################   retiring and releasing agents   ##################

    def retire(self, idx):
        '''Take agents out of the domain, as leaving through a boundary does.

        Masks the agents' positions, velocities and accelerations together, so
        they are no longer moved and count as gone in plots and statistics,
        e.g. agents captured by a structure inside the domain. Agents already
        out of the domain are left as they are. :meth:`release` brings agents
        back.

        While the Environment is recording, call this from after_move: the
        archive keeps the state each time step ends in, so a change made
        between steps reaches the archive one capture later than pos_history.

        Parameters
        ----------
        idx : int, slice, or array of int or bool
            the agents to retire
        '''

        rows = self._agent_rows(idx)
        # Masking through assignment is what a hardened mask allows.
        for name in ('positions', 'velocities', 'accelerations'):
            getattr(self, name)[rows] = ma.masked



    def release(self, idx, positions, velocities=None):
        '''Bring agents that are out of the domain back into it.

        The agents' positions, velocities and accelerations are unmasked
        together, with positions set as given. Velocities default to the fluid
        velocity at those positions (zero without a fluid), as when a Swarm is
        created, and accelerations start at zero. Props are left as they are,
        so reset any that describe a new organism.

        With :meth:`retire`, this lets a Swarm of fixed size model a
        population that changes, such as organisms arriving through a
        boundary: create the Swarm with as many agents as are ever in the
        domain at once, retire the ones that have not arrived yet, and release
        rows as agents arrive, including rows whose agents have since left.

        Nothing checks that a position is outside an immersed structure. While
        the Environment is recording, call this from after_move (see
        :meth:`retire`).

        Parameters
        ----------
        idx : int, slice, or array of int or bool
            the agents to release; each must be out of the domain
        positions : array
            (n, D) positions for the n agents idx names, inside the domain
        velocities : array, optional
            (n, D) starting velocities; defaults to the fluid velocity at
            positions

        Raises
        ------
        ValueError
            if an agent idx names is already in the domain, a position lies
            outside the domain, an array's shape does not match idx, or idx
            names an agent twice
        RuntimeError
            if called from apply_agent_model, since the positions it returns
            are assigned afterwards and would overwrite the release
        '''

        if getattr(self, '_proposing', False):
            raise RuntimeError(
                'release cannot be called from apply_agent_model: the positions '
                'it returns are assigned afterwards, over the released agents. '
                'Call it from after_move.')
        rows = self._agent_rows(idx)
        D = len(self.envir.L)

        new_pos = np.atleast_2d(np.asarray(positions, dtype=float))
        if new_pos.shape != (len(rows), D):
            raise ValueError('positions has shape {}; releasing {} agent(s) in '
                             '{}D needs shape {}'.format(
                                 new_pos.shape, len(rows), D, (len(rows), D)))
        present = ~ma.getmaskarray(self.positions)[rows].all(axis=1)
        if present.any():
            raise ValueError('agent(s) {} are already in the domain'.format(
                rows[present].tolist()))
        L = np.asarray(self.envir.L, dtype=float)
        outside = ~np.all((new_pos >= 0) & (new_pos <= L), axis=1)
        if outside.any():
            raise ValueError('the position(s) given for agent(s) {} lie '
                             'outside the domain, which is [0, L] with L={}'
                             .format(rows[outside].tolist(), L.tolist()))

        if velocities is not None:
            new_vel = np.atleast_2d(np.asarray(velocities, dtype=float))
            if new_vel.shape != new_pos.shape:
                raise ValueError('velocities has shape {}; expected {}'.format(
                    new_vel.shape, new_pos.shape))
        elif self.envir.flow is not None:
            new_vel = np.asarray(self.get_fluid_drift(positions=new_pos),
                                 dtype=float)
        else:
            new_vel = np.zeros_like(new_pos)

        for name, values in (('positions', new_pos), ('velocities', new_vel),
                             ('accelerations', np.zeros_like(new_pos))):
            arr = getattr(self, name)
            data = ma.getdata(arr).copy()
            mask = ma.getmaskarray(arr).copy()
            data[rows] = values
            mask[rows] = False
            # Built afresh and assigned, since a hardened mask cannot be
            #   unmasked through assignment; __setattr__ hardens the new one.
            setattr(self, name, ma.masked_array(data, mask=mask))
        # A released agent's velocity is given here, with no drift in it.
        if self._velocity_drift is not None:
            self._velocity_drift[rows] = 0
        self.ib_collision_idx[rows] = -1



    def _agent_rows(self, idx):
        '''The agent indices idx names, as a 1-D int array; ValueError if it
        names one twice, IndexError if one is out of range.'''

        rows = np.atleast_1d(np.arange(self.N)[idx])
        if len(np.unique(rows)) != len(rows):
            raise ValueError('idx names an agent more than once: {}'.format(
                rows.tolist()))
        return rows


    #######################################################################
    #####                  FLUID AND IB INTERACTION                   #####
    #######################################################################


    def get_fluid_drift(self, time=None, positions=None):
        '''Return fluid-based drift for all agents via interpolation.

        Current swarm position is used unless alternative positions are explicitly
        passed in. Any passed-in positions must be an NxD array where N is the
        number of points and D is the spatial dimension of the system.
        
        In the returned 2D ndarray, each row corresponds to an agent (in the
        same order as listed in self.positions) and each column is a dimension.

        Parameters
        ----------
        time : float, optional
            time at which to return the fluid drift. defaults to the current 
            environment time
        positions : ndarray, optional
            positions at which to return the fluid drift. defaults to the 
            locations of the swarm agents, self.positions

        Returns
        -------
        ndarray with shape NxD, where N is the number of agents and D the 
            spatial dimension
        '''

        # 3D?
        DIM3 = (len(self.envir.L) == 3)

        if positions is None:
            positions = self.positions

        # Interpolate fluid flow
        if self.envir.flow is None:
            return np.zeros(positions.shape)
        else:
            if time is None:
                return self.envir.interpolate_flow(positions, method='linear')
            else:
                return self.envir.interpolate_flow(positions, time=time,
                                                   method='linear')



    def get_dudt(self, time=None, positions=None):
        '''Return fluid time derivative at given positions via interpolation.

        Current swarm position is used unless alternative positions are explicitly
        passed in.
        
        In the returned 2D ndarray, each row corresponds to an agent (in the
        same order as listed in self.positions) and each column is a dimension.

        Parameters
        ----------
        time : float, optional
            time at which to return the data. defaults to the current 
            environment time
        positions : ndarray, optional
            positions at which to return the data. defaults to the locations of 
            the swarm agents, self.positions

        Returns
        -------
        ndarray with shape NxD, where N is the number of agents and D the 
            spatial dimension
        '''

        if positions is None:
            positions = self.positions

        return self.envir.interpolate_flow(positions, self.envir.get_dudt(time=time),
                                           method='linear')



    def get_DuDt(self, time=None, positions=None):
        '''Return the material derivative with respect to time of the fluid 
        velocity at all agent positions (or at provided positions) via linear 
        interpolation of the material gradient.
        
        Current swarm position is used unless alternative positions are explicitly
        passed in.
        
        In the returned 2D ndarray, each row corresponds to an agent (in the
        same order as listed in self.positions) and each column is a dimension.

        Parameters
        ----------
        time : float, optional
            time at which to return the data. defaults to the current 
            environment time
        positions : ndarray, optional
            positions at which to return the data. defaults to the locations of 
            the swarm agents, self.positions

        Returns
        -------
        ndarray with shape NxD, where N is the number of agents and D the 
            spatial dimension
        '''

        if positions is None:
            positions = self.positions

        if time is None:
            time = self.envir.time         

        # Interpolate at agent positions and return
        return self.envir.interpolate_flow(positions, 
                                           self.envir.calculate_DuDt(time=time), 
                                           method='linear')



    def get_fluid_mag_gradient(self, positions=None):
        '''Return the gradient of the magnitude of the fluid velocity at all
        agent positions (or at provided positions) via linear interpolation of 
        the gradient.

        The gradient is linearly interpolated from the fluid grid to the
        agent locations. The current environment time is always used, 
        interpolated from data if necessary

        Parameters
        ----------
        positions : ndarray, optional
            positions at which to return the data. defaults to the locations of 
            the swarm agents, self.positions

        Returns
        -------
        ndarray with shape NxD, where N is the number of agents and D the 
            spatial dimension
        '''

        if positions is None:
            positions = self.positions

        TIME_DEP = self.envir.flow.flow_times is not None
        flow_grad = None

        # If available, use the already calculated gradient (if it's at the
        #   correct time)
        if self.envir.mag_grad is not None:
            if not TIME_DEP:
                flow_grad = self.envir.mag_grad
            elif self.envir.mag_grad_time == self.envir.time:
                flow_grad = self.envir.mag_grad

        # Otherwise, calculate the gradient
        if flow_grad is None:
            self.envir.calculate_mag_gradient()
            flow_grad = self.envir.mag_grad

        # Interpolate the gradient at agent positions and return
        return self.envir.interpolate_flow(positions, flow_grad, method='linear')



    def calc_re(self, u, diam=None):
        '''Calculate and return the Reynolds number as experienced by a swarm 
        with characteristic length 'diam' in a fluid moving with velocity u. All 
        other parameters will be pulled from the Environment's attributes. 
        
        If diam is not specified, this method will look for it in the 
        shared_props dictionary of this Swarm.
        
        Parameters
        ----------
        u : float
            characteristic fluid speed, m/s
        diam : float, optional
            characteristic length scale of a single agent, m

        Returns
        -------
        float
            Reynolds number

        Raises
        ------
        RuntimeError
            if diam is neither given nor in shared_props, or the Environment
            has neither rho and mu nor nu
        '''

        if diam is None:
            if 'diam' not in self.shared_props:
                raise RuntimeError("calc_re needs diam, given as an argument "
                                   "or as shared_props['diam'].")
            diam = self.shared_props['diam']
        if self.envir.rho is not None and self.envir.mu is not None:
            return self.envir.rho*u*diam/self.envir.mu
        if self.envir.nu is not None:
            return u*diam/self.envir.nu
        raise RuntimeError("calc_re needs the Environment's rho and mu, or nu.")



    def apply_boundary_conditions(self, dt, ib_collisions='sliding'):
        '''Apply boundary conditions to self.positions.
        
        There is no reason for a user to call this method directly; it is 
        automatically called by self.move after updating agent positions 
        according to the algorithm found in self.apply_agent_model.

        This method compares current agent positions (self.positions) to the
        positions the agents started this time step from (self._prev_positions,
        set by whichever loop just moved them) in order to
        first: determine if the agent collided with any immersed structures and
        if so, to update self.positions using a sliding collision algorithm 
        based on vector projection and second: assess whether or not any agents 
        exited the domain and if so, update their positions based on the 
        boundary conditions as specified in the environment class (self.envir).

        For noflux boundary conditions such sliding projections are really simple 
        (since the domain is just a box), so we just do them directly/manually
        instead of folding them into the far more complex, recursive algorithm 
        used for internal mesh structures. Periodic boundary conditions will
        recursively check for immersed boundary crossings after each crossing
        of the domain boundary.

        Then it sets velocities and accelerations. An agent resting against an
        immersed boundary or a noflux wall at the end of the step keeps its
        velocity's tangential part and loses the part pressing into the
        boundary, measured relative to a moving boundary; one stopped by a
        sticky collision takes the boundary's velocity. accelerations is the
        change in velocities over the step, divided by dt, for every agent.

        Parameters
        ----------
        dt : float
            Length of current time step.
        ib_collisions : {None, 'sliding' (default), 'sticky'}
            Type of interaction with immersed boundaries. If None, turn off all 
            interaction with immersed boundaries. In sliding collisions, 
            conduct recursive vector projection until the length of the original 
            vector is exhausted. In sticky collisions, just return the point of 
            intersection.
        '''

        # The step's free displacement w = P1 - P0, the motion the agent model
        #   proposed before any collision. The domain pass rebuilds the part of
        #   a step past a domain edge from it.
        w = np.asarray(ma.getdata(self.positions - self._prev_positions)).copy()
        # The model's velocity at the end of the step, v*, which the loop that
        #   moved the agents left in self.velocities. The boundaries the agents
        #   rest against at the end of the step modify it (see
        #   _settle_velocities).
        v_star = np.asarray(ma.getdata(self.velocities), dtype=float).copy()
        record = _StepContacts(self.N, len(self.envir.L))
        # The IB data shared by all agents this step, computed by the IB pass
        #   and reused by the domain pass's checks.
        shared = None
        # Every step opens a fresh record of contacts for the agents still in
        #   the domain, whether or not this step checks the mesh.
        #   _apply_ib_result writes an element index only over -1, so
        #   ib_collision_idx keeps the first element struck in the step.
        self.ib_collision_idx[~ma.getmaskarray(self.positions[:,0])] = -1

        ##### Immersed mesh boundaries go first #####
        if self.envir.ibmesh is not None and ib_collisions is not None:

            # The agents still in the domain
            active = np.arange(self.N)[~ma.getmaskarray(self.positions[:,0])]

            if len(active) > 0:
                # Precompute the shared mesh data ONCE for this time step (for a
                #   moving mesh this avoids redundant per-agent interpolation).
                #   The domain pass reuses it.
                shared = self._precompute_ib_shared(dt, ib_collisions)
                # Build one small (idx, startpt, endpt) argument per active agent.
                #   Cast to plain ndarrays so masked arrays are not handed to a
                #   worker pool; .copy() matches the previous per-agent semantics.
                prev_pos = self._prev_positions
                args = [(int(n),
                         np.asarray(prev_pos[n,:]).copy(),
                         np.asarray(self.positions[n,:]).copy())
                        for n in active]
                # Dispatch: a user-supplied pool (any object with .map)
                #   parallelizes this embarrassingly-parallel work; otherwise the
                #   builtin map runs it serially. Both call the same pure worker,
                #   so the results are identical.
                worker = _ibc.make_ib_worker(shared)
                if self.pool is None:
                    results = map(worker, args)
                else:
                    results = self.pool.map(worker, args)
                # Apply results to swarm state in the parent process, keyed on the
                #   returned idx so correctness does not depend on result order.
                for idx, result in results:
                    self._apply_ib_result(idx, result, record)

        ##### Environment Boundary Conditions #####
        self._domain_BC_loop(dt, ib_collisions, w, shared, record)

        ##### Velocity and acceleration at the end of the step #####
        self._settle_velocities(dt, v_star, record, shared)


    #######################################################################
    #####          HELPER ROUTINES FOR BOUNDARY INTERACTIONS          #####
    #######################################################################


    def _IBC_routine(self, idx, startpt, endpt, mode, shared, f0):
        '''Check one piece of an agent's step against the immersed mesh.

        A piece is the part of a step after a domain-boundary crossing: the
        agent travels startpt -> endpt during [t + f0*dt, t + dt], where t is
        the step's start time and 0 <= f0 <= 1. The check uses the same worker
        as the IB pass in apply_boundary_conditions. A static mesh is checked as
        it is. A moving mesh is checked as moving linearly over the piece from
        (1-f0)*start_mesh + f0*end_mesh to end_mesh, which is the step's own
        linear motion between the two meshes restricted to the piece's window.
        The step's max_meshpt_dist and max_mov bound any sub-window and are
        kept.

        Parameters
        ----------
        idx : int
            agent index
        startpt, endpt : length-D ndarray
            the piece's start and end points
        mode : {'sliding', 'sticky'}
            the collision type for this piece
        shared : tuple
            the step's data from _precompute_ib_shared: ('static', mesh,
            max_meshpt_dist, ib_collisions, walls) or ('moving', start_mesh,
            end_mesh, max_meshpt_dist, max_mov, ib_collisions, walls)
        f0 : float
            the fraction of the step elapsed when the piece starts

        Returns
        -------
        tuple (new_loc, contact, mesh_idx)
            the worker's result, unapplied: contact is None when the piece made
            no contact (see _ibc.apply_internal_static_BC)
        '''

        if shared[0] == 'static':
            _, mesh, max_meshpt_dist, _, walls = shared
            piece = ('static', mesh, max_meshpt_dist, mode, walls)
        else:
            _, start_mesh, end_mesh, max_meshpt_dist, max_mov, _, walls = shared
            piece = ('moving', _geom.mesh_between(start_mesh, end_mesh, f0),
                     end_mesh, max_meshpt_dist, max_mov, mode, walls)
        worker = _ibc.make_ib_worker(piece)
        _, result = worker((idx, np.asarray(startpt, dtype=float),
                            np.asarray(endpt, dtype=float)))
        return result


    def _precompute_ib_shared(self, dt, ib_collisions):
        '''Compute the immersed-boundary data shared by all agents this step.

        Returns a tuple consumed by _ibc.make_ib_worker. For a static mesh this
        is cheap; for a moving mesh it interpolates the mesh at the start and end
        of the step and computes the max inter-vertex distance and the max vertex
        displacement once for the whole swarm. walls lists the domain's noflux
        walls as (dim, coord, inward) tuples (see _ibc._wall_directions).

        Parameters
        ----------
        dt : float
            Length of time step
        ib_collisions : {'sliding', 'sticky'}
            Type of interaction with immersed boundaries.

        Returns
        -------
        tuple
            ('static', mesh, max_meshpt_dist, ib_collisions, walls) or
            ('moving', start_mesh, end_mesh, max_meshpt_dist, max_mov,
            ib_collisions, walls)
        '''
        walls = []
        for dim in range(len(self.envir.L)):
            low, high = self.envir.bndry[dim]
            if low == 'noflux':
                walls.append((dim, 0.0, 1))
            if high == 'noflux':
                walls.append((dim, float(self.envir.L[dim]), -1))
        walls = tuple(walls)
        if self.envir.ibmesh.ndim == 3:
            # static mesh
            return ('static', self.envir.ibmesh, self.envir.max_meshpt_dist,
                    ib_collisions, walls)
        else:
            # moving mesh. first get necessary info about it
            start_mesh = self.envir.interpolate_temporal_mesh()
            end_mesh = self.envir.interpolate_temporal_mesh(time=self.envir.time+dt)
            # The maximum distance between meshpoints will change in time.
            #   Calculate them here and pass it along.
            DIM = start_mesh.shape[1]
            max_meshpt_dist_start = np.concatenate(tuple(
                np.linalg.norm(start_mesh[:,ii,:]-start_mesh[:,(ii+1)%DIM,:], axis=1)
                for ii  in range(DIM))).max()
            max_meshpt_dist_end = np.concatenate(tuple(
                np.linalg.norm(end_mesh[:,ii,:]-end_mesh[:,(ii+1)%DIM,:], axis=1)
                for ii  in range(DIM))).max()
            max_meshpt_dist = np.max((max_meshpt_dist_start, max_meshpt_dist_end))
            # Calculate the maximum distance a mesh vertex moved
            max_mov = np.concatenate(tuple(
                np.linalg.norm(end_mesh[:,ii,:]-start_mesh[:,ii,:], axis=1)
                for ii  in range(DIM))).max()
            return ('moving', start_mesh, end_mesh, max_meshpt_dist, max_mov,
                    ib_collisions, walls)


    def _apply_ib_result(self, idx, result, record):
        '''Apply the result of one agent's IB check to swarm state.

        The agent moves to new_loc, and its mesh contacts and stuck flag in
        record become the check's: none when contact is None. On a contact,
        its wall contacts become the walls the check reports and those it
        still lies exactly on. On a contact,
        ib_collision_idx[idx] is set to mesh_idx if it is still -1.
        apply_boundary_conditions resets ib_collision_idx to -1 for every agent
        in the domain at the start of each step, so after the domain pass's
        piece checks the entry is the first element the agent struck in the
        step.

        Parameters
        ----------
        idx : int
            agent index
        result : tuple (new_loc, contact, mesh_idx)
            from the worker of _ibc.make_ib_worker, which calls
            apply_internal_static_BC or apply_internal_moving_BC: contact is
            None when the check made no contact, and otherwise the pair
            (mesh contacts at new_loc, stuck), with element index None for a
            noflux wall
        record : _StepContacts
            the step's contact record
        '''
        new_loc, contact, mesh_idx = result
        self.positions[idx] = new_loc
        # A slide off an element's end is a contact that leaves none behind.
        elems, stuck = contact if contact is not None else ([], False)
        # A contact moved the agent. It still rests against each wall it lies
        #   exactly on, as a clamp leaves it, and against each wall the check
        #   reports: a slide that stops where an element meets a noflux wall
        #   gives the wall as index None with its inward normal. With no
        #   contact the agent is where the piece took it, on any wall it was
        #   clamped to.
        if contact is not None:
            on = record.walls[idx]
            for dim in np.nonzero(on)[0]:
                coord = 0.0 if on[dim] > 0 else float(self.envir.L[dim])
                if self.positions[idx, dim] != coord:
                    on[dim] = 0
        for _, n in (e for e in elems if e[0] is None):
            dim = int(np.argmax(np.abs(n)))
            record.walls[idx, dim] = np.sign(n[dim])
        elems = [e for e in elems if e[0] is not None]
        if elems:
            record.mesh[idx] = elems
        else:
            record.mesh.pop(idx, None)
        record.stuck[idx] = stuck
        if contact is not None and self.ib_collision_idx[idx] == -1:
            self.ib_collision_idx[idx] = mesh_idx


    def _settle_velocities(self, dt, v_star, record, shared):
        '''Set velocities and accelerations at the end of the step.

        An agent's velocity is v_star, the model's end velocity, modified by
        the boundaries it rests against (record):

        - stuck (a sticky collision): the velocity of the boundary at the
          agent, 0 for a static mesh;
        - resting against mesh elements or noflux walls: the admissible
          velocity nearest v_star (_ibc._admissible_velocity), whose normal
          part relative to each boundary does not point into it;
        - otherwise v_star.

        A moving element's velocity at the agent is that of the element's
        point nearest the agent at the end of the step, as the element moves
        linearly from shared's start mesh to its end mesh over dt; walls and
        static elements have velocity 0. accelerations is then
        (velocities - self._prev_velocities)/dt. Masked agents are left
        masked.

        When velocities include a drift on top of an ODE's velocity state
        (self._velocity_drift, see motion.Euler_brownian_motion), the state is
        v_star minus the drift, and the same rule applies to it: an agent in
        contact gets a state with no part pressing into a boundary, and its
        drift becomes its new velocity minus that state.

        Parameters
        ----------
        dt : float
            length of the time step
        v_star : (N, D) ndarray
            the model's end velocity
        record : _StepContacts
            the step's contact record
        shared : tuple or None
            the step's IB data from _precompute_ib_shared, or None when the IB
            pass did not run
        '''

        pos = np.asarray(ma.getdata(self.positions), dtype=float)
        live = ~ma.getmaskarray(self.positions[:,0])
        moving_mesh = shared is not None and shared[0] == 'moving'
        D = v_star.shape[1]

        def element_velocity(i, p):
            if not moving_mesh:
                return np.zeros(D)
            S, E = shared[1][i], shared[2][i]
            # The point of the end element nearest p, by its fractional
            #   position s along the element, moves at the velocity
            #   interpolated between the element's two vertices.
            dE = E[1] - E[0]
            s = np.clip(np.dot(p - E[0], dE)/np.dot(dE, dE), 0.0, 1.0)
            return ((1 - s)*(E[0] - S[0]) + s*(E[1] - S[1]))/dt

        def settle(vel):
            '''vel, (N, D), modified by the boundaries each agent rests
            against.'''
            out = vel.copy()
            # Agents against walls alone: the walls are static and each lies
            #   across its own axis, so the admissible set is a product of
            #   half-lines and the projection clips each component on its own.
            out[record.walls > 0] = np.maximum(out[record.walls > 0], 0)
            out[record.walls < 0] = np.minimum(out[record.walls < 0], 0)
            # Agents against mesh elements, with any walls they also rest on.
            for n, elems in record.mesh.items():
                if not live[n]:
                    continue
                if record.stuck[n]:
                    out[n] = element_velocity(elems[0][0], pos[n])
                    continue
                dims = np.nonzero(record.walls[n])[0]
                wall_normals = np.zeros((len(dims), D))
                wall_normals[np.arange(len(dims)), dims] = record.walls[n, dims]
                normals = np.vstack([[nrm for _, nrm in elems], wall_normals])
                speeds = np.vstack([[element_velocity(i, pos[n]) for i, _ in elems],
                                    np.zeros((len(dims), D))])
                out[n] = _ibc._admissible_velocity(vel[n], normals, speeds)
            return out

        v = settle(v_star)
        drift = self._velocity_drift
        if drift is not None:
            # A boundary blocks the agent's motion, drift and ODE state alike.
            #   Settling the state on its own leaves it nothing pressing into a
            #   boundary, so a drift that stops does not release a velocity the
            #   boundary absorbed; the drift takes the remainder.
            touched = np.any(record.walls != 0, axis=1)
            touched[list(record.mesh)] = True
            if np.any(touched):
                state = settle(v_star - drift)
                drift[touched] = v[touched] - state[touched]

        self.velocities[:,:] = v
        self.accelerations[:,:] = (self.velocities - self._prev_velocities)/dt


    def _fraction_past_edge(self, idx, dim, edge, w):
        '''Return s, the fraction of each agent's step spent past a domain edge.

        For agents idx, whose final positions lie past the plane x[dim] = edge,
        s = (positions[idx, dim] - edge)/w[idx, dim], where w is the step's free
        displacement; s is 0 where w[idx, dim] is 0, and is clipped to [0, 1].

        s is the true fraction when the agent's last leg was free motion along
        w at w per step, starting inside the domain. Then the crossing point is
        positions[idx] - s*w[idx], reached at fraction 1 - s of the step. An
        earlier mesh contact leaves this intact: the IB pass resolves every
        contact on the whole unwrapped step before the domain pass runs, both
        sliders in _ibc carry an agent leaving an element along w at w per
        step, and an agent that ends on an element is inside the domain,
        because the mesh is.

        The premise fails only near an element touching a wall
        (Environment._check_ibmesh_in_domain puts a vertex meant to touch a
        noflux or zero wall exactly on it). In 3D, and in 2D at a zero wall, an
        agent backed off that element by EPS can end, or leave the element, up
        to EPS past the wall; the 2D back-off at a noflux wall clears the wall
        too. s is then not the fraction spent past the edge, and it may be
        clipped from above 1.

        Parameters
        ----------
        idx : (k,) int ndarray
            agent indices
        dim : int
            the axis of the edge
        edge : float
            the edge's coordinate on that axis
        w : (N, D) ndarray
            the step's free displacement

        Returns
        -------
        (k,) ndarray
        '''
        past = np.asarray(ma.getdata(self.positions[idx, dim]), dtype=float) - edge
        wd = w[idx, dim]
        s = np.zeros(len(idx))
        moving = wd != 0
        s[moving] = past[moving]/wd[moving]
        return np.clip(s, 0.0, 1.0)


    def _domain_BC_loop(self, dt, ib_collisions, w, shared, record,
                        idx_array=None):
        '''Enforce the domain boundary conditions on agents outside the domain.

        Only agents in idx_array are examined (all agents if None). Each agent
        outside the domain is handled at the first edge it crossed: where it is
        outside in more than one dimension, the crossing with the largest s
        (from _fraction_past_edge), the earliest, is handled. Then:

        - zero: the agent is masked.
        - noflux: the agent is clamped to the wall, the wall is added to its
          wall contacts, and w[idx, dim] is set to 0, since the agent then
          moves along the wall. With an immersed mesh, the piece from the wall
          crossing to the clamped position is checked shifted EPS into the
          domain along the wall's inward normal, with ib_collisions in 2D and
          with sticky collisions in 3D. On a contact the agent goes where the
          check placed it, with the contacts it reports, moved back onto the
          wall if that is past the wall. A 3D agent stopped by the sticky
          check is stuck to the element when ib_collisions is 'sticky', and
          otherwise rests against the element and the wall. With no contact
          it stays at the clamped position, its mesh contacts unchanged.
        - periodic: the agent is wrapped. With an immersed mesh, the piece from
          the re-entry edge to the wrapped position is checked with
          ib_collisions, and its mesh contacts become the piece's.

        A piece is checked over its own time window, starting at fraction
        f0 = 1 - s of the step (see _IBC_routine). A contact in a piece keeps
        the first element struck in the step in ib_collision_idx. The routine
        then recurses on every agent it handled, since a piece's slide can carry
        an agent across an edge again; each crossing uses up part of a finite
        step, and the noflux branch leaves the agent inside the domain on the
        wall's axis, so the recursion ends.

        Parameters
        ----------
        dt : float
            length of the time step
        ib_collisions : {None, 'sliding', 'sticky'}
            collision type for periodic pieces and for 2D noflux pieces;
            None skips all piece checks
        w : (N, D) ndarray
            the step's free displacement, updated in place by noflux clamps
        shared : tuple or None
            the step's IB data from _precompute_ib_shared, or None when the
            IB pass did not run
        record : _StepContacts
            the step's contact record, updated in place
        idx_array : (k,) int ndarray, optional
            the agents to examine
        '''

        if idx_array is None:
            idx_array = np.arange(self.N)
        if len(idx_array) == 0:
            return
        L = self.envir.L
        D = len(L)

        status_BC = np.zeros((len(idx_array), D))

        ##### Mark all domain exits! -1 for left, 1 for right #####
        # skip masked entries
        if np.all(self.positions[idx_array].mask):
            return
        for dim in range(D):
            leftrow = np.logical_and(self.positions[idx_array,dim] < 0,
                                    ~self.positions[idx_array,dim].mask)
            rightrow = np.logical_and(self.positions[idx_array,dim] > L[dim],
                                    ~self.positions[idx_array,dim].mask)
            status_BC[leftrow,dim] = -1
            status_BC[rightrow,dim] = 1

        ##### In cases where there are multiple exits, find the first #####
        BC_mult_bool = np.sum(np.abs(status_BC), axis=1) > 1
        if np.any(BC_mult_bool):
            # The crossing with the largest fraction s of the step spent past
            #   its edge happened first; treat it as the only one this pass.
            s_array = np.zeros((len(BC_mult_bool), D))
            for dim in range(D):
                dim_bool = np.logical_and(BC_mult_bool, status_BC[:,dim] != 0)
                dim_idx = idx_array[dim_bool]
                edges = np.where(status_BC[dim_bool,dim] == 1, L[dim], 0.0)
                past = np.asarray(ma.getdata(self.positions[dim_idx,dim]),
                                  dtype=float) - edges
                wd = w[dim_idx, dim]
                s_dim = np.zeros(len(dim_idx))
                s_dim[wd != 0] = past[wd != 0]/wd[wd != 0]
                s_array[dim_bool,dim] = s_dim
            first_dim = np.argmax(s_array[BC_mult_bool,:], axis=1)
            # remove the other crossings from the status_BC array
            status_vals = status_BC[BC_mult_bool, first_dim]
            status_BC[BC_mult_bool,:] = 0
            status_BC[BC_mult_bool, first_dim] = status_vals
        BC_bool = np.sum(np.abs(status_BC), axis=1) == 1

        if not np.any(BC_bool):
            return

        # The IB pass ran for every agent in the domain, so shared is set.
        has_ib = self.envir.ibmesh is not None and ib_collisions is not None

        ##### Now apply BC to the first/only boundary crossing #####
        for dim in range(D):
            bndry = self.envir.bndry[dim]
            for side, sign in ((0, -1), (1, 1)):
                side_idx = idx_array[np.logical_and(BC_bool,
                                                    status_BC[:,dim] == sign)]
                if len(side_idx) == 0:
                    continue
                edge = 0.0 if side == 0 else float(L[dim])

                if bndry[side] == 'zero':
                    # mask everything that exited here; masked entries are
                    #   skipped from now on
                    self.positions[side_idx, :] = ma.masked
                    self.velocities[side_idx, :] = ma.masked
                    self.accelerations[side_idx, :] = ma.masked

                elif bndry[side] == 'noflux':
                    # The agent slides along the flat wall: clamp it there,
                    #   where it rests against the wall.
                    if has_ib:
                        s = self._fraction_past_edge(side_idx, dim, edge, w)
                        startpts = (np.asarray(ma.getdata(self.positions[side_idx,:]),
                                               dtype=float)
                                    - s[:,None]*w[side_idx,:])
                    self.positions[side_idx, dim] = edge
                    w[side_idx, dim] = 0
                    # The wall's inward normal is -sign along dim.
                    record.walls[side_idx, dim] = -sign
                    if has_ib:
                        # The piece from the wall crossing to the clamped
                        #   position lies in the wall plane, where an element
                        #   touching the wall has an edge; the intersection
                        #   routines are degenerate for a path coplanar with an
                        #   element's edge. So check it EPS inside the domain.
                        #   The 2D sliders treat an element's end on the wall
                        #   as a joint with it, so a slide stops in the corner
                        #   there; in 3D the piece is checked with sticky
                        #   collisions, which stop it at the element.
                        mode = ib_collisions if D == 2 else 'sticky'
                        for n, idx in enumerate(side_idx):
                            startpt = startpts[n]
                            endpt = np.asarray(ma.getdata(self.positions[idx,:]),
                                               dtype=float).copy()
                            off = np.zeros(D)
                            off[dim] = -sign*_ibc._boundary_eps(startpt, endpt)
                            result = self._IBC_routine(idx, startpt + off,
                                                       endpt + off, mode,
                                                       shared, 1 - s[n])
                            # With no contact the agent stays clamped on the
                            #   wall; on one it moves as the check placed it.
                            if result[1] is not None:
                                # A sliding agent stopped by the 3D sticky
                                #   check rests against the element and the
                                #   wall rather than sticking to the element.
                                resting = mode != ib_collisions
                                if resting:
                                    result = (result[0], (result[1][0], False),
                                              result[2])
                                self._apply_ib_result(idx, result, record)
                                if resting:
                                    record.walls[idx, dim] = -sign
                                # Near an element's foot on the wall, the 3D
                                #   back-off can point out through the wall.
                                #   The agent goes back onto the wall, so it
                                #   ends this branch inside on this axis.
                                if sign*(self.positions[idx, dim] - edge) > 0:
                                    self.positions[idx, dim] = edge
                                    record.walls[idx, dim] = -sign

                elif bndry[side] == 'periodic':
                    self.positions[side_idx, dim] = \
                        np.mod(self.positions[side_idx, dim], L[dim])
                    if has_ib:
                        # The agent re-enters through the opposite edge; check
                        #   the piece from there to its wrapped position.
                        entry = float(L[dim]) if side == 0 else 0.0
                        s = self._fraction_past_edge(side_idx, dim, entry, w)
                        for n, idx in enumerate(side_idx):
                            endpt = np.asarray(ma.getdata(self.positions[idx,:]),
                                               dtype=float).copy()
                            startpt = endpt - s[n]*w[idx]
                            result = self._IBC_routine(idx, startpt, endpt,
                                                       ib_collisions, shared,
                                                       1 - s[n])
                            self._apply_ib_result(idx, result, record)

                else:
                    raise NameError

        ##### Re-examine every agent handled in this pass #####
        # A piece's slide, or a crossing in a second dimension, can leave an
        #   agent outside the domain again.
        self._domain_BC_loop(dt, ib_collisions, w, shared, record,
                             idx_array=idx_array[BC_bool])


    #######################################################################
    #####                         SAVING DATA                         #####
    #######################################################################


    def save_data(self, path, name, pos_fmt='%.18e'):
        '''Save the full position history (with mask and time stamps) along with 
        current velocity and acceleration to csv files. Save shared_props to a 
        npz file and save props to json.

        The output format for the position csv is the same as for the 
        save_pos_to_csv method.
        
        shared_props is saved as an npz file since it is likely to contain some 
        mixture of scalars and arrays, but does not vary between the agents so 
        is less likely to be loaded outside of Python. props is saved to json 
        since it is likely to contain a variety of types of data, may need to be 
        loaded outside of Python, and json will be human readable.

        props_history is not saved.

        Parameters
        ----------
        path : str
            directory for storing data
        name : str 
            prefix name for data files
        pos_fmt : str format, default='%.18e'
            format and precision for storing position, vel, and accel data

        See Also
        --------
        save_pos_to_csv
        save_pos_to_vtk
        '''

        path = Path(path)
        if not path.is_dir():
            os.makedirs(path)

        self.save_pos_to_csv(str(path/name), pos_fmt, sv_vel=True, sv_accel=True)

        props_file = path/(name+'_props.json')
        self.props.to_json(str(props_file))
        shared_props_file = path/(name+'_shared_props.npz')
        np.savez(str(shared_props_file), **self.shared_props)



    def save_pos_to_csv(self, filename, fmt='%.18e', sv_vel=False, sv_accel=False):
        '''Save the full position history including present time, with mask and 
        time stamps, to a csv.

        The output format for the position csv will be as follows:

        * The first row contains cycle and time information. The cycle is given, 
          and then each time stamp is repeated D times, where D is the spatial 
          dimension of the system.
        * Each subsequent row corresponds to a different agent in the Swarm.
        * Reading across the columns of an agent row: first, a boolean is given
          showing the state of the mask for that time step. Agents are masked
          when they have exited the domain. Then, the position vector is given
          as a group of D columns for the x, y, (and z) direction. Each set
          of 1+D columns then corresponds to a different cycle/time, as 
          labeled by the values in the first row.

        The result is a csv that is N+1 by (1+D)*T, where N is the number of 
        agents, D is the dimension of the system, and T is the number of 
        times recorded.

        Parameters
        ----------
        filename : str 
            path/name of the file to save the data to
        fmt : str format, default='%.18e'
            fmt argument to be passed to numpy.savetxt for format and precision 
            of numerical data
        sv_vel : bool, default=False
            whether or not to save the current time velocity data
        sv_accel : bool, default=False
            whether or not to save the current time acceleration data

        See Also
        --------
        save_data
        save_pos_to_vtk
        '''
        if filename[-4:] != '.csv':
            filename = filename + '.csv'

        full_time = [*self.envir.time_history, self.envir.time]
        time_row = np.concatenate([[ii]+[jj]*self.positions.shape[1] 
                   for ii,jj in zip(range(len(full_time)), full_time)])

        fmtlist = ['%u'] + [fmt]*self.positions.shape[1]

        np.savetxt(filename, np.vstack((time_row, 
                   np.column_stack([mat for pos in self.full_pos_history for mat in (ma.getmaskarray(pos[:,0]), pos.data)]))),
                   fmt=fmtlist*len(full_time), delimiter=',')

        if sv_vel:
            vel_filename = filename[:-4] + '_vel.csv'
            np.savetxt(vel_filename, 
                   np.column_stack((self.velocities[:,0].mask, self.velocities.data)),
                   fmt=fmtlist, delimiter=',')
        if sv_accel:
            accel_filename = filename[:-4] + '_accel.csv'
            np.savetxt(accel_filename, 
                   np.column_stack((self.accelerations[:,0].mask, self.accelerations.data)),
                   fmt=fmtlist, delimiter=',')


    
    def save_pos_to_vtk(self, path, name, all=True):
        '''Save position data to vtk as point data (PolyData).
        A different file will be created for each time step in the history, or
        just one file of the current positions will be created if the all 
        argument is False.

        Parameters
        ----------
        path : str 
            location to save the data
        name : str 
            name of dataset
        all : bool 
            if True, save the entire history including the current time. 
            If false, save only the current time.

        See Also
        --------
        save_data
        save_pos_to_csv
        '''
        if len(self.envir.L) == 2:
            DIM2 = True
        else:
            DIM2 = False

        if not all or len(self.envir.time_history) == 0:
            if DIM2:
                data = np.zeros((self.positions[~ma.getmaskarray(self.positions[:,0]),:].shape[0],3))
                data[:,:2] = self.positions[~ma.getmaskarray(self.positions[:,0]),:]
                _dataio.write_vtk_point_data(path, name, data)
            else:
                _dataio.write_vtk_point_data(path, name, self.positions[~ma.getmaskarray(self.positions[:,0]),:])
        else:
            for cyc, time in enumerate(self.envir.time_history):
                # ma.getmaskarray (not .mask) is required: an unmasked history
                # entry has .mask == nomask (scalar), and ~nomask would index in
                # a new axis rather than select the unmasked rows.
                unmasked = self.pos_history[cyc][
                    ~ma.getmaskarray(self.pos_history[cyc][:,0]),:]
                if DIM2:
                    data = np.zeros((unmasked.shape[0],3))
                    data[:,:2] = unmasked
                    _dataio.write_vtk_point_data(path, name, data,
                                                 cycle=cyc, time=time)
                else:
                    _dataio.write_vtk_point_data(path, name, unmasked,
                                                 cycle=cyc, time=time)
            cyc = len(self.envir.time_history)
            if DIM2:
                data = np.zeros((self.positions[~ma.getmaskarray(self.positions[:,0]),:].shape[0],3))
                data[:,:2] = self.positions[~ma.getmaskarray(self.positions[:,0]),:]
                _dataio.write_vtk_point_data(path, name, data, cycle=cyc,
                                             time=self.envir.time)
            else:
                _dataio.write_vtk_point_data(path, name, 
                    self.positions[~ma.getmaskarray(self.positions[:,0]),:],
                    cycle=cyc, time=self.envir.time)



    #######################################################################
    #####                      PLOTTING METHODS                       #####
    #######################################################################


    def _calc_basic_stats(self, DIM3, t_indx=None, speeds=None):
        '''Return the % of agents remaining and the mean fluid and agent
        velocities that plots print.

        Agent velocities are those recorded in vel_history; at t_indx=0 that is
        the initial velocity, the local fluid drift where there is a flow. A
        past state with neither a velocity history nor speeds reports zero
        agent velocity. Fluid means come from FluidData.get_mean_velocity, which
        loads no fluid data. % remaining counts against the first recorded state
        holding any agents.

        Parameters
        ----------
        DIM3 : bool
            indicates the dimension of the domain (True for 3D)
        t_indx : int, optional
            The time index for pos_history, or None for the current time. An
            index at or past the end of the history is the current time too,
            which is the state a final animation frame draws.
        speeds : tuple, optional
            (avg_swrm_vel, avg_swrm_spd, std_swrm_spd) to report instead of
            computing them from velocities, as a recording without velocities
            stores them.

        Returns
        -------
        perc_left : float
            percentage of agents left within the domain
        avg_spd_x : float
            average x-component of fluid velocity
        avg_spd_y : float
            average y-component of fluid velocity
        avg_spd_z : float, 3D only
            average z-component of fluid velocity
        avg_swrm_vel : array
            average agent velocity
        avg_swrm_spd : float
            average agent speed
        std_swrm_spd : float
            standard deviation of the agent speeds
        '''

        # positions, velocities and the time of the state being summarized.
        #   Agent velocities are read from what was recorded: move() sets them
        #   from pre-boundary-condition positions, so differencing pos_history
        #   would disagree for any agent that collided or wrapped.
        n_hist = len(self.pos_history)
        have_vel = len(self.vel_history) >= n_hist
        if t_indx is None or t_indx >= n_hist:
            positions, vel_data = self.positions, self.velocities
            time = self.envir.time
        else:
            positions = self.pos_history[t_indx]
            # With no velocity history and no recorded speeds to stand in for
            #   it, there is nothing to say about this state: masked reads as
            #   "no agent contributes" and reports zeros, where the present
            #   velocities would report a plausible wrong number for every
            #   frame alike.
            vel_data = (self.vel_history[t_indx] if have_vel
                        else ma.masked_all(self.velocities.shape))
            time = self.envir.time_history[t_indx]
        # get % of agents left in domain, against the population the swarm
        #   started with. That is the first history frame holding anybody
        #   rather than the first frame outright: a swarm restored from an
        #   archive after joining a run part-way has its history front-padded
        #   with fully masked frames, which is how the archive says "not in the
        #   run yet", and dividing by that population is a division by zero.
        num_left = positions[:,0].compressed().size
        num_orig = 0
        for frame in self.pos_history:
            num_orig = frame[:,0].compressed().size
            if num_orig:
                break
        if not num_orig:
            num_orig = positions[:,0].compressed().size
        # No agent has ever been in the domain, so there is no population for
        #   this to be a percentage of.
        perc_left = 100*num_left/num_orig if num_orig else 0.

        # only agents still in the domain contribute. agents leave whole rows at
        # a time, so dropping masked rows loses nothing from the survivors.
        mask = np.ma.getmaskarray(vel_data)
        vel_data = np.asarray(np.ma.getdata(vel_data))[~mask.any(axis=1)]
        if vel_data.size == 0:
            # every agent has left; report zeros rather than masked values,
            # which the plot text cannot format.
            vel_data = np.zeros((1,len(self.envir.L)))

        if speeds is None:
            avg_swrm_vel = vel_data.mean(axis=0)
            swrm_spd = np.linalg.norm(vel_data, axis=1)
            avg_swrm_spd = swrm_spd.mean()
            std_swrm_spd = swrm_spd.std()
        else:
            # Derived at capture time from velocities this archive did not
            #   store. Everything else here is read off the positions and the
            #   fluid, which are still in hand.
            avg_swrm_vel, avg_swrm_spd, std_swrm_spd = speeds

        if self.envir.flow is None and not DIM3:
            return perc_left, 0, 0, avg_swrm_vel, avg_swrm_spd, std_swrm_spd
        elif self.envir.flow is None and DIM3:
            return perc_left, 0, 0, 0, avg_swrm_vel, avg_swrm_spd, std_swrm_spd

        # get the fluid component means from the per-dump cache, which is exact
        #   at any time with nothing loaded. A whole-grid speed is nonlinear in
        #   the field, so it cannot come from that cache; plots print agent
        #   speeds instead.
        if self.envir.flow.flow_times is None:
            # temporally constant flow
            fluid_means = self.envir.flow.get_mean_velocity()
        else:
            fluid_means = self.envir.flow.get_mean_velocity(time=time)

        if not DIM3:
            return (perc_left, fluid_means[0], fluid_means[1], avg_swrm_vel,
                    avg_swrm_spd, std_swrm_spd)
        else:
            return (perc_left, fluid_means[0], fluid_means[1], fluid_means[2],
                    avg_swrm_vel, avg_swrm_spd, std_swrm_spd)



    def plot(self, t=None, filename=None, blocking=True, dist='density', 
             fluid=None, clip=None, figsize=None, circ_rad=0.25, plot_heading=True,
             save_kwargs=None, azim=None, elev=None):
        '''Plot the position of the swarm at time t, or at the current time
        if no time is supplied. The actual time plotted will depend on the
        history of movement steps; the closest entry in
        Environment.time_history will be shown without interpolation.
        
        Parameters
        ----------
        t : float, optional
            time to plot. if None (default), the current time.
        filename : str, optional
            file name to save image as. Image will not be shown, only saved.
        blocking : bool, default True
            whether the plot should block execution or not
        dist : {'density' (default), 'cov', float, 'hist'}
            whether to plot Gaussian kernel density estimation or histogram.
            Options are:

            * 'density': plot Gaussian KDE using Scotts Factor from scipy.stats.gaussian_kde
            * 'cov': use the variance in each direction from self.shared_props['cov']
              to plot Gaussian KDE
            * float: plot Gaussian KDE using the given bandwidth factor to 
              multiply the KDE variance by
            * 'hist': plot histogram
        fluid : {'vort', 'quiver'}, optional
            Plot info on the fluid in the background. 2D only! If None, don't
            plot anything related to the fluid.
            Options are:

            * 'vort': plot vorticity in the background
            * 'quiver': quiver plot of fluid velocity in the background
        clip : float, optional
            if plotting vorticity, specifies the clip value for pseudocolor.
            this value is used for both negative and positive vorticity.
        figsize : tuple of length 2, optional
            figure size in inches, (width, height). Defaults to a size set by
            the domain's aspect ratio.
        circ_rad : float, default=0.25
            plotting size of the agent circles (in 2D only)
        plot_heading : bool, default=True
            whether or not to plot the direction (heading) of each agent as a 
            small line.
        save_kwargs : dict of keyword arguments, optional
            keys must be valid strings that match keyword arguments for the 
            matplotlib savefig function. These arguments will be passed to 
            savefig assuming that a filename has been specified.
        azim : float, optional
            In 3D plots, the azimuthal viewing angle. Defaults to -60.
        elev : float, optional
            In 3D plots, the elevation viewing angle. Defaults to 30.

        Notes
        -----
        Where the Environment has recorded a run archive, the fluid backdrop is
        served from it rather than read from the velocity field, so drawing a
        dynamically loaded run costs no fluid reads. A backdrop the archive does
        not hold raises ValueError. See :meth:`planktos.Environment.record`.
        '''

        source = _frames.FrameSource(self, fluid=fluid, clip=clip)

        if t is None:
            loc = None
            time = self.envir.time
            positions = self.positions
            velocities = self.velocities
            props = self.props
        else:
            loc = source.capture_at(t)
            time = source.time(loc)
            positions = source.positions(loc)
            velocities = source.velocities(loc)
            props = source.props(loc)
        source.warn_if_restreaming((time,))

        if len(self.envir.L) == 2:
            # 2D plot
            if figsize is None:
                aspectratio = self.envir.L[0]/self.envir.L[1]
                if aspectratio > 1:
                    x_length = np.min((6*aspectratio,12))
                    y_length = 6
                elif aspectratio < 1:
                    x_length = 6
                    y_length = np.min((6/aspectratio,8))
                else:
                    x_length = 6
                    y_length = 6
                fig = plt.figure(figsize=(x_length,y_length))
            else:
                fig = plt.figure(figsize=figsize)
            ax, mesh_col, axHistx, axHisty = self.envir._plot_setup(fig)
            if figsize is None:
                # some final adjustments in a particular case
                if x_length == 12:
                    ax_pos = ax.get_position().get_points()
                    axHx_pos = np.array(axHistx.get_position().get_points())
                    axHy_pos = np.array(axHisty.get_position().get_points())
                    if ax_pos[0,1] > 0.1:
                        extra = 2*(ax_pos[0,1] - 0.1)*y_length
                        fig.set_size_inches(x_length,y_length-extra)
                        prop = (y_length-extra/4)/y_length
                        prop_wdth = (y_length-extra/2)/y_length
                        prop_len = (y_length-extra)/y_length
                        axHistx.set_position([axHx_pos[0,0],axHx_pos[0,1]*prop,
                                              axHx_pos[1,0]-axHx_pos[0,0],
                                              (axHx_pos[1,1]-axHx_pos[0,1])/prop_wdth])
                        axHisty.set_position([axHy_pos[0,0],axHy_pos[0,1]*prop_len,
                                              axHy_pos[1,0]-axHy_pos[0,0],
                                              (axHy_pos[1,1]-axHy_pos[0,1])/prop_len])

            # fluid visualization
            if fluid == 'vort' and self.envir.flow is not None:
                vort = source.vorticity(time)
                norm = _vorticity_norm(vort, source.vort_clip)
                ax.pcolormesh(self.envir.flow.tiled_points[0], self.envir.flow.tiled_points[1],
                              vort.T, shading='gouraud', cmap='RdBu',
                              norm=norm, alpha=0.9, antialiased=True)
            elif fluid == 'quiver' and self.envir.flow is not None:
                M, N = source.resolve_strides(self._quiver_strides(fig, ax))
                # worst-case velocity vector, for scaling. From the archive's
                # per-dump extrema where there is one: fmax covers all the data
                # seen so far, so under dynamic loading it depends on how far
                # the run had got when plotting began.
                max_mag = source.quiver_scale
                u, v = source.quiver(time)
                ax.quiver(self.envir.flow.tiled_points[0][::M], self.envir.flow.tiled_points[1][::N],
                          u.T, v.T, scale=max_mag*5, alpha=0.2)

            # ibmesh (if moving and not a current time - otherwise, done already)
            if mesh_col is not None and self.envir.ibmesh.ndim == 4 and t is not None:
                ibmesh = self.envir.interpolate_temporal_mesh(time=time)
                mesh_col.set_segments(ibmesh)

            # Create marker headings to add to scatter
            paths = []
            circle = mPath.circle(radius=circ_rad)
            if plot_heading:
                line_codes = np.array([mPath.MOVETO, mPath.LINETO])
                codes = np.concatenate([circle.codes, line_codes])
                angles, passed_over = _heading_angles(self, source, loc, props,
                                                      velocities)
                if passed_over:
                    warnings.warn(_ANGLE_FALLBACK, stacklevel=2)
                for angle in angles:
                    if ma.is_masked(angle):
                        paths.append(circle)
                    else:
                        # make the heading marker stick out by one diameter
                        line_verts = np.array([[0,0],[circ_rad*3*np.cos(angle),
                                                    circ_rad*3*np.sin(angle)]])
                        # combine the circle and line vertices
                        verts = np.concatenate([circle.vertices, line_verts])
                        # append to path list
                        paths.append(mPath(verts, codes))
            else:
                paths.append(circle)

            # scatter plot
            if 'color' in props:
                sc = ax.scatter(positions[:,0], positions[:,1], 
                           label=self.shared_props['name'], c=props['color'])
            else:
                sc = ax.scatter(positions[:,0], positions[:,1], 
                           label=self.shared_props['name'], 
                           color=self.shared_props['color'])
            sc.set_paths(paths)

            # time text
            ax.text(0.02, 0.95, 'time = {:.2f}'.format(time),
                    transform=ax.transAxes, fontsize=12)

            # textual info
            perc_left, avg_spd_x, avg_spd_y, avg_swrm_vel, avg_swrm_spd, std_swrm_spd = \
                source.stats(loc, DIM3=False)
            plt.figtext(0.77, 0.77,
                        '{:.1f}% remain\n'.format(perc_left)+
                        '\n  ------ Info ------\n'+
                        r'Agent $|\overline{v}|$'+': {:.2g} {}/s\n'.format(np.linalg.norm(avg_swrm_vel), self.envir.units)+
                        r'Agent $\overline{|v|}$'+': {:.2g} $\\pm$ {:.2g} {}/s\n'.format(avg_swrm_spd, std_swrm_spd, self.envir.units),
                        fontsize=10)
            axHistx.text(0.01, 0.98, r'Fluid $\overline{v}_x$'+': {:.2g} \n'.format(avg_spd_x)+
                         r'Agent $\overline{v}_x$'+': {:.2g}'.format(avg_swrm_vel[0]),
                         transform=axHistx.transAxes, verticalalignment='top',
                         fontsize=10)
            axHisty.text(0.02, 0.99, r'Fluid $\overline{v}_y$'+': {:.2g} \n'.format(avg_spd_y)+
                         r'Agent $\overline{v}_y$'+': {:.2g}'.format(avg_swrm_vel[1]),
                         transform=axHisty.transAxes, verticalalignment='top',
                         fontsize=10)

            if dist == 'hist':
                # histograms
                bins_x = np.linspace(0, self.envir.L[0], 26)
                bins_y = np.linspace(0, self.envir.L[1], 26)
                axHistx.hist(positions[:,0].compressed(), bins=bins_x)
                axHisty.hist(positions[:,1].compressed(), bins=bins_y,
                                orientation='horizontal')
            else:
                # Gaussian Kernel Density Estimation
                if dist == 'cov':
                    fac_x = self.shared_props['cov'][0,0]
                    fac_y = self.shared_props['cov'][1,1]
                else:
                    try:
                        fac_x = float(dist)
                        fac_y = fac_x
                    except:
                        fac_x = None
                        fac_y = None
                xmesh = np.linspace(0, self.envir.L[0], 1000)
                ymesh = np.linspace(0, self.envir.L[1], 1000)
                # deal with point sources
                pos_x = positions[:,0].compressed()
                pos_y = positions[:,1].compressed()
                try:
                    if len(pos_x) > 1:
                        x_density = stats.gaussian_kde(pos_x, fac_x)
                        x_density = x_density(xmesh)
                    elif len(pos_x) == 1:
                        raise np.linalg.LinAlgError
                    else:
                        x_density = np.zeros_like(xmesh)
                except np.linalg.LinAlgError:
                    idx = (np.abs(xmesh - pos_x[0])).argmin()
                    x_density = np.zeros_like(xmesh); x_density[idx] = 1
                try:
                    if len(pos_y) > 1:
                        y_density = stats.gaussian_kde(pos_y, fac_y)
                        y_density = y_density(ymesh)
                    elif len(pos_y) == 1:
                        raise np.linalg.LinAlgError
                    else:
                        y_density = np.zeros_like(ymesh)
                except np.linalg.LinAlgError:
                    idy = (np.abs(ymesh - pos_y[0])).argmin()
                    y_density = np.zeros_like(ymesh); y_density[idy] = 1
                axHistx.plot(xmesh, x_density)
                axHisty.plot(y_density, ymesh)
                axHistx.get_yaxis().set_ticks([])
                axHisty.get_xaxis().set_ticks([])
                if np.max(x_density) != 0:
                    axHistx.set_ylim(bottom=0, top=np.max(x_density))
                else:
                    axHistx.set_ylim(bottom=0)
                if np.max(y_density) != 0:
                    axHisty.set_xlim(left=0, right=np.max(y_density))
                else:
                    axHisty.set_xlim(left=0)

        else:
            # 3D plot
            if figsize is None:
                fig = plt.figure(figsize=(10,5))
            else:
                fig = plt.figure(figsize=figsize)
            ax, mesh_col, axHistx, axHisty, axHistz = self.envir._plot_setup(fig)
            if azim is not None or elev is not None:
                ax.view_init(elev, azim)

            # scatter plot and time text
            if 'color' in props:
                ax.scatter(positions[:,0], positions[:,1], positions[:,2],
                           label=self.shared_props['name'], c=props['color'])
            else:
                ax.scatter(positions[:,0], positions[:,1], positions[:,2],
                           label=self.shared_props['name'], 
                           color=self.shared_props['color'])
            ax.text2D(0.02, 1, 'time = {:.2f}'.format(time),
                      transform=ax.transAxes, verticalalignment='top',
                      fontsize=12)

            # textual info
            perc_left, avg_spd_x, avg_spd_y, avg_spd_z, avg_swrm_vel, avg_swrm_spd, std_swrm_spd = \
                source.stats(loc, DIM3=True)
            # anchored a little further left than the old fluid stats box: the
            # "mean +/- spread" line is wider than the lines it replaced.
            ax.text2D(0.65, 0.9, r'Agent $|\overline{v}|$'+': {:.2g} {}/s\n'.format(np.linalg.norm(avg_swrm_vel), self.envir.units)+
                      r'Agent $\overline{|v|}$'+': {:.2g} $\\pm$ {:.2g} {}/s'.format(avg_swrm_spd, std_swrm_spd, self.envir.units),
                      transform=ax.transAxes, horizontalalignment='left',
                      fontsize=10)
            ax.text2D(0.02, 0, '{:.1f}% remain\n'.format(perc_left),
                      transform=fig.transFigure, fontsize=10)
            axHistx.text(0.02, 0.98, r'Fluid $\overline{v}_x$'+': {:.2g} {}/s\n'.format(avg_spd_x,
                         self.envir.units)+
                         r'Agent $\overline{v}_x$'+': {:.2g} {}/s'.format(avg_swrm_vel[0],
                         self.envir.units),
                         transform=axHistx.transAxes, verticalalignment='top',
                         fontsize=10)
            axHisty.text(0.02, 0.98, r'Fluid $\overline{v}_y$'+': {:.2g} {}/s\n'.format(avg_spd_y,
                         self.envir.units)+
                         r'Agent $\overline{v}_y$'+': {:.2g} {}/s'.format(avg_swrm_vel[1],
                         self.envir.units),
                         transform=axHisty.transAxes, verticalalignment='top',
                         fontsize=10)
            axHistz.text(0.02, 0.98, r'Fluid $\overline{v}_z$'+': {:.2g} {}/s\n'.format(avg_spd_z,
                         self.envir.units)+
                         r'Agent $\overline{v}_z$'+': {:.2g} {}/s'.format(avg_swrm_vel[2],
                         self.envir.units),
                         transform=axHistz.transAxes, verticalalignment='top',
                         fontsize=10)

            if dist == 'hist':
                # histograms
                bins_x = np.linspace(0, self.envir.L[0], 26)
                bins_y = np.linspace(0, self.envir.L[1], 26)
                bins_z = np.linspace(0, self.envir.L[2], 26)
                axHistx.hist(positions[:,0].compressed(), bins=bins_x, alpha=0.8)
                axHisty.hist(positions[:,1].compressed(), bins=bins_y, alpha=0.8)
                axHistz.hist(positions[:,2].compressed(), bins=bins_z, alpha=0.8)
            else:
                # Gaussian Kernel Density Estimation
                if dist == 'cov':
                    fac_x = self.shared_props['cov'][0,0]
                    fac_y = self.shared_props['cov'][1,1]
                    fac_z = self.shared_props['cov'][2,2]
                else:
                    try:
                        fac_x = float(dist)
                        fac_y = fac_x
                        fac_z = fac_x
                    except:
                        fac_x = None
                        fac_y = None
                        fac_z = None
                xmesh = np.linspace(0, self.envir.L[0], 1000)
                ymesh = np.linspace(0, self.envir.L[1], 1000)
                zmesh = np.linspace(0, self.envir.L[2], 1000)
                # deal with point sources
                pos_x = positions[:,0].compressed()
                pos_y = positions[:,1].compressed()
                pos_z = positions[:,2].compressed()
                try:
                    if len(pos_x) > 1:
                        x_density = stats.gaussian_kde(pos_x, fac_x)
                        x_density = x_density(xmesh)
                    elif len(pos_x) == 1:
                        raise np.linalg.LinAlgError
                    else:
                        x_density = np.zeros_like(xmesh)
                except np.linalg.LinAlgError:
                    idx = (np.abs(xmesh - pos_x[0])).argmin()
                    x_density = np.zeros_like(xmesh); x_density[idx] = 1
                try:
                    if len(pos_y) > 1:
                        y_density = stats.gaussian_kde(pos_y, fac_y)
                        y_density = y_density(ymesh)
                    elif len(pos_y) == 1:
                        raise np.linalg.LinAlgError
                    else:
                        y_density = np.zeros_like(ymesh)
                except np.linalg.LinAlgError:
                    idy = (np.abs(ymesh - pos_y[0])).argmin()
                    y_density = np.zeros_like(ymesh); y_density[idy] = 1
                try:
                    if len(pos_z) > 1:
                        z_density = stats.gaussian_kde(pos_z, fac_z)
                        z_density = z_density(zmesh)
                    elif len(pos_z) == 1:
                        raise np.linalg.LinAlgError
                    else:
                        z_density = np.zeros_like(zmesh)
                except np.linalg.LinAlgError:
                    idz = (np.abs(zmesh - pos_z[0])).argmin()
                    z_density = np.zeros_like(zmesh); z_density[idz] = 1
                axHistx.plot(xmesh, x_density)
                axHisty.plot(ymesh, y_density)
                axHistz.plot(zmesh, z_density)
                axHistx.get_yaxis().set_ticks([])
                axHisty.get_yaxis().set_ticks([])
                axHistz.get_yaxis().set_ticks([])
                if np.max(x_density) != 0:
                    axHistx.set_ylim(bottom=0, top=np.max(x_density))
                else:
                    axHistx.set_ylim(bottom=0)
                if np.max(y_density) != 0:
                    axHisty.set_ylim(bottom=0, top=np.max(y_density))
                else:
                    axHisty.set_ylim(bottom=0)
                if np.max(z_density) != 0:
                    axHistz.set_ylim(bottom=0, top=np.max(z_density))
                else:
                    axHistz.set_ylim(bottom=0)

        # show the plot
        if filename is None:
            plt.show(block=blocking)
        else:
            if save_kwargs is not None:
                plt.savefig(filename, **save_kwargs)
            else:
                plt.savefig(filename)



    def _quiver_strides(self, fig, ax):
        '''Grid downsampling factors giving a legible arrow density.

        About 4.15 arrows per inch of axis, so it depends on the figure size and
        the axis extent; strides count points of the tiled grid. Where a plot
        draws arrows stored by a recording, the grid was fixed at record time
        instead and this is what it is compared against (see
        ``_frames.FrameSource.resolve_strides``).

        Returns
        -------
        tuple of int, at least 1 in each direction
        '''

        ax_pos = ax.get_position().get_points()
        fig_size = fig.get_size_inches()
        wdth_inch = fig_size[0]*(ax_pos[1,0]-ax_pos[0,0])
        height_inch = fig_size[1]*(ax_pos[1,1]-ax_pos[0,1])
        x_num = round(4.15*wdth_inch)
        y_num = round(4.15*height_inch)
        points = self.envir.flow.tiled_points
        # At least 1: more arrows than grid points cannot be drawn, and a
        #   stride of zero raises inside the slice.
        return (max(1, int(round(len(points[0])/x_num))),
                max(1, int(round(len(points[1])/y_num))))



    def _select_frames(self, fps, playback_rate):
        '''Choose which recorded states of the simulation become frames.

        Frames are laid down at a fixed interval of *simulated* time,
        dt_frame = playback_rate/fps, and each one shows the recorded state
        nearest to it. The first and last states are always included, so the
        animation spans the whole run. A dt_frame finer than the interval
        between recorded states repeats states across frames, with a warning,
        so the movie still plays at playback_rate.

        Parameters
        ----------
        fps : int
            frames per second of the animation.
        playback_rate : float
            simulated seconds per second of animation.

        Returns
        -------
        ndarray of int
            frame indices into the position history, where the final index
            (equal to its length) means the present state.
        '''

        if fps <= 0 or playback_rate <= 0:
            raise ValueError('fps and playback_rate must both be positive.')

        # states available to draw: the position history, then the present.
        # frame index n means pos_history[n] at time_history[n], with index
        # len(pos_history) meaning the present positions at envir.time. Shared
        # with _frames.FrameSource, so the two agree on what a state is.
        times = _frames._live_times(self)
        n_states = len(self.pos_history) + 1

        if self.envir.time is None:
            # A time step raised partway through, so the present positions hold
            # a step applied to only some agents (see move()). The histories are
            # still a consistent record, so plot those and leave the incomplete
            # step out: there is no "present" frame to draw.
            warnings.warn("Environment.time is None: a time step failed partway "
                          "through, so the current agent positions are "
                          "incomplete and are left out. Plotting the recorded "
                          "history only.", stacklevel=3)
        if times is None:
            # histories out of step (e.g. move(update_time=False) without a
            # matching environmental time update). there are no reliable times
            # to select against, so fall back on a frame per recorded state.
            return np.arange(n_states)
        if len(times) < 2:
            return np.arange(len(times))

        dt_frame = playback_rate/fps
        span = times[-1] - times[0]
        # mean interval between recorded states; dt itself for a fixed timestep
        dt_state = span/(len(times)-1)

        # frame times, then the recorded state nearest to each of them
        frame_times = times[0] + np.arange(int(span/dt_frame)+1)*dt_frame
        hi = np.clip(np.searchsorted(times, frame_times), 1, len(times)-1)
        frames = np.where(frame_times-times[hi-1] <= times[hi]-frame_times,
                          hi-1, hi)

        # a frame time between two recorded states shows the nearer one, so
        # frames finer than the recording repeat states. that keeps both fps
        # and playback_rate, with motion stepping once per recorded state.
        if len(np.unique(frames)) < len(frames):
            warnings.warn("Some frames repeat a recorded state: a frame every "
                "{:.3g} s of simulated time is finer than the {:.3g} s ".format(dt_frame, dt_state)+
                "between recorded states, so each state is held for about "
                "{:.3g} frames and motion steps rather than flows. ".format(dt_state/dt_frame)+
                "For smooth motion at this playback_rate, record a state at least "
                "every {:.3g} s (a smaller dt, or a smaller capture_interval); ".format(dt_frame)+
                "an fps of {:.3g} or less avoids repeated frames.".format(playback_rate/dt_state),
                stacklevel=3)
        elif np.max(np.abs(np.diff(times[frames])-dt_frame), initial=0) > dt_frame/6:
            # frames land on recorded states, so their spacing jitters by up to
            # one recording interval whenever dt_frame is not a whole multiple
            # of it. the video is encoded at a constant fps regardless, so this
            # shows up as uneven motion.
            warnings.warn("A frame every {:.3g} s of simulated time is only ".format(dt_frame)+
                "{:.3g}x the {:.3g} s between recorded states, and not a ".format(dt_frame/dt_state, dt_state)+
                "whole multiple of it, so motion will look slightly uneven.",
                stacklevel=3)

        # always finish on the final recorded state
        if frames[-1] != len(times)-1:
            frames = np.append(frames, len(times)-1)

        return frames



    def plot_all(self, movie_filename=None, frames=None, downsamp=None, fps=10,
                 playback_rate=1,
                 dist='density', fluid=None, clip=None, figsize=None, circ_rad=0.25,
                 plot_heading=True, save_kwargs=None, writer_kwargs=None, 
                 azim=None, elev=None):
        ''' Plot the history of the swarm's movement, incl. current time in 
        successively updating plots or saved as a movie file. A movie file is
        created if movie_filename is specified.

        Agent colors will be read from the 'color' column of props if it exists; 
        otherwise it will default to the color attribute of the Swarm.
        
        Parameters
        ----------
        movie_filename : string, optional
            file name to save movie as. file extension will determine the type
            of file saved.
        frames : iterable of integers, optional.
            If None, frames are chosen from fps and playback_rate (below). If
            an iterable, the recorded states to draw, overriding
            playback_rate: indices into pos_history, with len(pos_history) for
            the present -- not times. A recorded state is a time step unless
            the Environment recorded with a capture_interval.
        downsamp : iterable of int or int, optional
            If None, do not downsample the agents - plot them all. If an integer,
            plot only the first n agents (equivalent to range(downsamp)).
            If an iterable, plot only the agents specified. In all cases,
            statistics are reported for the TOTAL population, both shown and
            unshown. This includes the histograms/KDE plots.
        fps : int, default=10
            Frames per second of the animation: how *smooth* it is. Standard
            video rates are 24-30 fps.
        playback_rate : float, default=1
            Seconds of simulated time per second of animation: how *fast* it
            plays. 1 is real time (assuming simulated time is in seconds), 0.5
            is half-speed slow motion, 10 is ten times fast forward. Together 
            with fps this fixes the simulated time between frames,
            dt_frame = playback_rate/fps, and each frame shows the recorded
            state nearest to it in time. A dt_frame shorter than the interval
            between recorded states shows each state for several frames, with
            a warning.
        dist : {'density' (default), 'cov', float, 'hist'}
            whether to plot Gaussian kernel density estimation or histogram.
            Options are:

            * 'density': plot Gaussian KDE using Scotts Factor from scipy.stats.gaussian_kde
            * 'cov': use the variance in each direction from self.shared_props['cov']
              to plot Gaussian KDE
            * float: plot Gaussian KDE using the given bandwidth factor to 
              multiply the KDE variance by
            * 'hist': plot histogram
        fluid : {'vort', 'quiver'}, optional
            Plot info on the fluid in the background. 2D only! If None, don't
            plot anything related to the fluid.
            Options are:

            * 'vort': plot vorticity in the background
            * 'quiver': quiver plot of fluid velocity in the background
        clip : float, optional
            if plotting vorticity, specifies the clip value for pseudocolor.
            this value is used for both negative and positive vorticity.
        figsize : tuple of length 2, optional
            figure size in inches, (width, height). Defaults to a size set by
            the domain's aspect ratio.
        circ_rad : float, default=0.25
            plotting size of the agent circles (in 2D only)
        plot_heading : bool, default=True
            whether or not to plot the direction (heading) of each agent as a 
            small line.
        save_kwargs : dict of keyword arguments, optional
            keyword arguments for matplotlib's Animation.save when a
            movie_filename is given. Defaults to dpi=150.
        writer_kwargs : dict of keyword arguments, optional
            keyword arguments for the matplotlib animation.FFMpegWriter that
            encodes a movie. fps defaults to the fps above; a different fps
            here is used, with a warning, since frames were chosen for that one.
        azim : float, optional
            In 3D plots, the azimuthal viewing angle. Defaults to -60.
        elev : float, optional
            In 3D plots, the elevation viewing angle. Defaults to 30.

        Notes
        -----
        Where the Environment has recorded a run archive, the fluid backdrop is
        served from it rather than read from the velocity field, so replaying a
        dynamically loaded run costs no fluid reads. A backdrop the archive does
        not hold is refused; without an archive, replaying re-reads the dataset
        and says so. See :meth:`planktos.Environment.record`.
        '''

        source = _frames.FrameSource(self, fluid=fluid, clip=clip)

        if len(self.envir.time_history) == 0:
            print('No position history! Plotting current position...')
            self.plot(dist=dist, fluid=fluid, clip=clip, figsize=figsize,
                      circ_rad=circ_rad, plot_heading=plot_heading,
                      azim=azim, elev=elev)
            return

        if movie_filename is not None:
            print("Creating video... this could take a long time!")
        
        DIM3 = (len(self.envir.L) == 3)

        if frames is None:
            frames = self._select_frames(fps, playback_rate)
        n0 = frames[0]
        source.warn_if_restreaming([source.time(n) for n in frames])
        # the first frame's state, which the figure is built around
        pos_n0 = source.positions(n0)
        props_n0 = source.props(n0)

        if isinstance(downsamp, int):
            downsamp = range(downsamp)

        if not DIM3:
            ### 2D setup ###
            if figsize is None:
                aspectratio = self.envir.L[0]/self.envir.L[1]
                if aspectratio > 1:
                    x_length = np.min((6*aspectratio,12))
                    y_length = 6
                elif aspectratio < 1:
                    x_length = 6
                    y_length = np.min((6/aspectratio,8))
                else:
                    x_length = 6
                    y_length = 6
                fig = plt.figure(figsize=(x_length,y_length))
            else:
                fig = plt.figure(figsize=figsize)
            ax, mesh_col, axHistx, axHisty = self.envir._plot_setup(fig)
            if figsize is None:
                # some final adjustments in a particular case
                if x_length == 12:
                    ax_pos = ax.get_position().get_points()
                    axHx_pos = np.array(axHistx.get_position().get_points())
                    axHy_pos = np.array(axHisty.get_position().get_points())
                    if ax_pos[0,1] > 0.1:
                        extra = 2*(ax_pos[0,1] - 0.1)*y_length
                        fig.set_size_inches(x_length,y_length-extra)
                        prop = (y_length-extra/4)/y_length
                        prop_wdth = (y_length-extra/2)/y_length
                        prop_len = (y_length-extra)/y_length
                        axHistx.set_position([axHx_pos[0,0],axHx_pos[0,1]*prop,
                                              axHx_pos[1,0]-axHx_pos[0,0],
                                              (axHx_pos[1,1]-axHx_pos[0,1])/prop_wdth])
                        axHisty.set_position([axHy_pos[0,0],axHy_pos[0,1]*prop_len,
                                              axHy_pos[1,0]-axHy_pos[0,0],
                                              (axHy_pos[1,1]-axHy_pos[0,1])/prop_len])

            # fluid visualization
            if fluid == 'vort' and self.envir.flow is not None:
                # Limits are symmetric about zero; see _vorticity_norm. Without
                # one fixed up front the placeholder is (-1, 1) and each frame
                # grows it, so where the scale ends up depends on how much of
                # the run was drawn. An archive supplies a global limit instead.
                norm = _vorticity_norm(np.zeros(1), source.vort_clip)
                points = self.envir.flow.tiled_points
                fld = ax.pcolormesh(points[0], points[1],
                           np.zeros((len(points[0]), len(points[1]))).T, shading='gouraud',
                           cmap='RdBu', norm=norm, alpha=0.9)
            elif fluid == 'quiver' and self.envir.flow is not None:
                M, N = source.resolve_strides(self._quiver_strides(fig, ax))
                x_pts = self.envir.flow.tiled_points[0][::M]
                y_pts = self.envir.flow.tiled_points[1][::N]
                fld = ax.quiver(x_pts, y_pts, np.zeros((len(y_pts),len(x_pts))),
                                np.zeros((len(y_pts),len(x_pts))), 
                                scale=source.quiver_scale*5, alpha=0.2)

            # scatter plot. Per-agent colors live in props and are set on every
            # frame, including the first; a shared color is set once, here.
            if 'color' in self.props:
                scat = ax.scatter([], [], label=self.shared_props['name'])
            else:
                scat = ax.scatter([], [], label=self.shared_props['name'],
                                  c=self.shared_props['color'])
            
            # set up marker headings to be added to the scatter plots
            circle = mPath.circle(radius=circ_rad)
            line_codes = np.array([mPath.MOVETO, mPath.LINETO])
            codes = np.concatenate([circle.codes, line_codes])

            # textual info
            time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes,
                                fontsize=12)
            perc_left, avg_spd_x, avg_spd_y, avg_swrm_vel, avg_swrm_spd, std_swrm_spd = \
                source.stats(n0, DIM3=False)
            axStats = plt.axes([0.77, 0.77, 0.25, 0.2], frameon=False)
            axStats.set_axis_off()
            stats_text = axStats.text(0,1,
                         '{:.1f}% remain\n'.format(perc_left)+
                         '\n  ------ Info ------\n'+
                         r'Agent $|\overline{v}|$'+': {:.2g} {}/s\n'.format(np.linalg.norm(avg_swrm_vel), self.envir.units)+
                         r'Agent $\overline{|v|}$'+': {:.2g} $\\pm$ {:.2g} {}/s\n'.format(avg_swrm_spd, std_swrm_spd, self.envir.units),
                         fontsize=10, transform=axStats.transAxes,
                         verticalalignment='top')
            x_text = axHistx.text(0.01, 0.98, r'Fluid $\overline{v}_x$'+': {:.2g} \n'.format(avg_spd_x)+
                         r'Agent $\overline{v}_x$'+': {:.2g}'.format(avg_swrm_vel[0]),
                         transform=axHistx.transAxes, verticalalignment='top',
                         fontsize=10)
            y_text = axHisty.text(0.02, 0.99, r'Fluid $\overline{v}_y$'+': {:.2g} \n'.format(avg_spd_y)+
                         r'Agent $\overline{v}_y$'+': {:.2g}'.format(avg_swrm_vel[1]),
                         transform=axHisty.transAxes, verticalalignment='top',
                         fontsize=10)

            if dist == 'hist':
                # histograms
                data_x = pos_n0[:,0].compressed()
                data_y = pos_n0[:,1].compressed()
                bins_x = np.linspace(0, self.envir.L[0], 26)
                bins_y = np.linspace(0, self.envir.L[1], 26)
                n_x, bins_x, patches_x = axHistx.hist(data_x, bins=bins_x)
                n_y, bins_y, patches_y = axHisty.hist(data_y, bins=bins_y, 
                                                      orientation='horizontal')
            else:
                # Gaussian Kernel Density Estimation
                if dist == 'cov':
                        fac_x = self.shared_props['cov'][0,0]
                        fac_y = self.shared_props['cov'][1,1]
                else:
                    try:
                        fac_x = float(dist)
                        fac_y = fac_x
                    except:
                        # estimate covariance from Scotts Factor. HOWEVER: this 
                        #   estimation breaks if IC is point source.
                        fac_x = None
                        fac_y = None
                xmesh = np.linspace(0, self.envir.L[0], 1000)
                ymesh = np.linspace(0, self.envir.L[1], 1000)
                # deal with point sources
                pos_x = pos_n0[:,0].compressed()
                pos_y = pos_n0[:,1].compressed()
                try:
                    if len(pos_x) > 1:
                        x_density = stats.gaussian_kde(pos_x, fac_x)
                        x_density = x_density(xmesh)
                    elif len(pos_x) == 1:
                        raise np.linalg.LinAlgError
                    else:
                        x_density = np.zeros_like(xmesh)
                except np.linalg.LinAlgError:
                    idx = (np.abs(xmesh - pos_x[0])).argmin()
                    x_density = np.zeros_like(xmesh); x_density[idx] = 1
                try:
                    if len(pos_y) > 1:
                        y_density = stats.gaussian_kde(pos_y, fac_y)
                        y_density = y_density(ymesh)
                    elif len(pos_y) == 1:
                        raise np.linalg.LinAlgError
                    else:
                        y_density = np.zeros_like(ymesh)
                except np.linalg.LinAlgError:
                    idy = (np.abs(ymesh - pos_y[0])).argmin()
                    y_density = np.zeros_like(ymesh); y_density[idy] = 1
                xdens_plt, = axHistx.plot(xmesh, x_density)
                ydens_plt, = axHisty.plot(y_density, ymesh)
                axHistx.get_yaxis().set_ticks([])
                axHisty.get_xaxis().set_ticks([])
                if np.max(xdens_plt.get_ydata()) != 0:
                    axHistx.set_ylim(bottom=0, top=np.max(xdens_plt.get_ydata()))
                else:
                    axHistx.set_ylim(bottom=0)
                if np.max(ydens_plt.get_xdata()) != 0:
                    axHisty.set_xlim(left=0, right=np.max(ydens_plt.get_xdata()))
                else:
                    axHisty.set_xlim(left=0)
            
        else:
            ### 3D setup ###
            if figsize is None:
                fig = plt.figure(figsize=(10,5))
            else:
                fig = plt.figure(figsize=figsize)
            ax, mesh_col, axHistx, axHisty, axHistz = self.envir._plot_setup(fig)
            if azim is not None or elev is not None:
                ax.view_init(elev, azim)
            # UNFORTUNATELY, 3D matplotlib plotting is very weird about masked 
            #   arrays. The implementation does not parallel 2D: it wants a color 
            #   list that is the same length as the number of points it will be 
            #   plotting, and not the length of the masked array in total. So, 
            #   we have to check for masking and adjust appropriately.
            if downsamp is None:
                if 'color' in props_n0:
                    if ma.is_masked(pos_n0):
                        not_msk = ~pos_n0[:,0].mask
                        color = props_n0.loc[not_msk, 'color']
                    else:
                        color = props_n0['color']
                    scat = ax.scatter(pos_n0[:,0], pos_n0[:,1],
                                    pos_n0[:,2], 
                                    label=self.shared_props['name'],
                                    c=color, animated=True)
                else:
                    scat = ax.scatter(pos_n0[:,0], pos_n0[:,1],
                                    pos_n0[:,2], 
                                    label=self.shared_props['name'],
                                    color=self.shared_props['color'], animated=True)
            else:
                if 'color' in props_n0:
                    if ma.is_masked(pos_n0[downsamp,0]):
                        not_msk = ~pos_n0[downsamp,0].mask
                        color = props_n0.loc[downsamp,'color'][not_msk]
                    else:
                        color = props_n0.loc[downsamp,'color']
                    scat = ax.scatter(pos_n0[downsamp,0],
                                    pos_n0[downsamp,1],
                                    pos_n0[downsamp,2],
                                    label=self.shared_props['name'], 
                                    color=color, animated=True)
                else:
                    scat = ax.scatter(pos_n0[downsamp,0],
                                    pos_n0[downsamp,1],
                                    pos_n0[downsamp,2],
                                    label=self.shared_props['name'], 
                                    color=self.shared_props['color'], animated=True)

            # textual info
            time_text = ax.text2D(0.02, 1, 'time = {:.2f}'.format(
                                  source.time(n0)),
                                  transform=ax.transAxes, animated=True,
                                  verticalalignment='top', fontsize=12)
            perc_left, avg_spd_x, avg_spd_y, avg_spd_z, avg_swrm_vel, avg_swrm_spd, std_swrm_spd = \
                source.stats(n0, DIM3=True)
            # see the note on the matching anchor in Swarm.plot
            flow_text = ax.text2D(0.65, 0.9,
                                  r'Agent $|\overline{v}|$'+': {:.2g} {}/s\n'.format(
                                  np.linalg.norm(avg_swrm_vel), self.envir.units)+
                                  r'Agent $\overline{|v|}$'+': {:.2g} $\\pm$ {:.2g} {}/s'.format(
                                  avg_swrm_spd, std_swrm_spd, self.envir.units),
                                  transform=ax.transAxes, animated=True,
                                  horizontalalignment='left', fontsize=10)
            perc_text = ax.text2D(0.02, 0,
                                  '{:.1f}% remain\n'.format(perc_left),
                                  transform=fig.transFigure, animated=True,
                                  fontsize=10)
            x_text = axHistx.text(0.02, 0.98,
                                  r'Fluid $\overline{v}_x$'+': {:.2g} {}/s\n'.format(
                                  avg_spd_x, self.envir.units)+
                                  r'Agent $\overline{v}_x$'+': {:.2g} {}/s'.format(
                                  avg_swrm_vel[0], self.envir.units),
                                  transform=axHistx.transAxes, animated=True,
                                  verticalalignment='top', fontsize=10)
            y_text = axHisty.text(0.02, 0.98,
                                  r'Fluid $\overline{v}_y$'+': {:.2g} {}/s\n'.format(
                                  avg_spd_y, self.envir.units)+
                                  r'Agent $\overline{v}_y$'+': {:.2g} {}/s'.format(
                                  avg_swrm_vel[1], self.envir.units),
                                  transform=axHisty.transAxes, animated=True,
                                  verticalalignment='top', fontsize=10)
            z_text = axHistz.text(0.02, 0.98,
                                  r'Fluid $\overline{v}_z$'+': {:.2g} {}/s\n'.format(
                                  avg_spd_z, self.envir.units)+
                                  r'Agent $\overline{v}_z$'+': {:.2g} {}/s'.format(
                                  avg_swrm_vel[2], self.envir.units),
                                  transform=axHistz.transAxes, animated=True,
                                  verticalalignment='top', fontsize=10)

            if dist == 'hist':
                # histograms
                data_x = pos_n0[:,0].compressed()
                data_y = pos_n0[:,1].compressed()
                data_z = pos_n0[:,2].compressed()
                bins_x = np.linspace(0, self.envir.L[0], 26)
                bins_y = np.linspace(0, self.envir.L[1], 26)
                bins_z = np.linspace(0, self.envir.L[2], 26)
                n_x, bins_x, patches_x = axHistx.hist(data_x, bins=bins_x, alpha=0.8)
                n_y, bins_y, patches_y = axHisty.hist(data_y, bins=bins_y, alpha=0.8)
                n_z, bins_z, patches_z = axHistz.hist(data_z, bins=bins_z, alpha=0.8)
            else:
                # Gaussian Kernel Density Estimation
                if dist == 'cov':
                    fac_x = self.shared_props['cov'][0,0]
                    fac_y = self.shared_props['cov'][1,1]
                    fac_z = self.shared_props['cov'][2,2]
                else:
                    try:
                        # see if a float was passed
                        fac_x = float(dist)
                        fac_y = fac_x
                        fac_z = fac_x
                    except:
                        # estimate covariance from Scotts Factor. HOWEVER: this 
                        #   estimation breaks if IC is point source.
                        fac_x = None
                        fac_y = None
                        fac_z = None
                xmesh = np.linspace(0, self.envir.L[0], 1000)
                ymesh = np.linspace(0, self.envir.L[1], 1000)
                zmesh = np.linspace(0, self.envir.L[2], 1000)
                # deal with point sources
                pos_x = pos_n0[:,0].compressed()
                pos_y = pos_n0[:,1].compressed()
                pos_z = pos_n0[:,2].compressed()
                try:
                    if len(pos_x) > 1:
                        x_density = stats.gaussian_kde(pos_x, fac_x)
                        x_density = x_density(xmesh)
                    elif len(pos_x) == 1:
                        raise np.linalg.LinAlgError
                    else:
                        x_density = np.zeros_like(xmesh)
                except np.linalg.LinAlgError:
                    idx = (np.abs(xmesh - pos_x[0])).argmin()
                    x_density = np.zeros_like(xmesh); x_density[idx] = 1
                try:
                    if len(pos_y) > 1:
                        y_density = stats.gaussian_kde(pos_y, fac_y)
                        y_density = y_density(ymesh)
                    elif len(pos_y) == 1:
                        raise np.linalg.LinAlgError
                    else:
                        y_density = np.zeros_like(ymesh)
                except np.linalg.LinAlgError:
                    idy = (np.abs(ymesh - pos_y[0])).argmin()
                    y_density = np.zeros_like(ymesh); y_density[idy] = 1
                try:
                    if len(pos_z) > 1:
                        z_density = stats.gaussian_kde(pos_z, fac_z)
                        z_density = z_density(zmesh)
                    elif len(pos_z) == 1:
                        raise np.linalg.LinAlgError
                    else:
                        z_density = np.zeros_like(zmesh)
                except np.linalg.LinAlgError:
                    idz = (np.abs(zmesh - pos_z[0])).argmin()
                    z_density = np.zeros_like(zmesh); z_density[idz] = 1
                xdens_plt, = axHistx.plot(xmesh, x_density)
                ydens_plt, = axHisty.plot(ymesh, y_density)
                zdens_plt, = axHistz.plot(zmesh, z_density)
                axHistx.get_yaxis().set_ticks([])
                axHisty.get_yaxis().set_ticks([])
                axHistz.get_yaxis().set_ticks([])
                if np.max(xdens_plt.get_ydata()) != 0:
                    axHistx.set_ylim(bottom=0, top=np.max(xdens_plt.get_ydata()))
                else:
                    axHistx.set_ylim(bottom=0)
                if np.max(ydens_plt.get_ydata()) != 0:
                    axHisty.set_ylim(bottom=0, top=np.max(ydens_plt.get_ydata()))
                else:
                    axHisty.set_ylim(bottom=0)
                if np.max(zdens_plt.get_ydata()) != 0:
                    axHistz.set_ylim(bottom=0, top=np.max(zdens_plt.get_ydata()))
                else:
                    axHistz.set_ylim(bottom=0)

        # animation function. Called sequentially
        angle_props_warned = [False]
        def animate(n):
            # Every frame reads its state from the source. That is why there is
            # no separate final-frame branch: working live the last state IS
            # the present, and working from an archive there is no present.
            time = source.time(n)
            positions = source.positions(n)
            velocities = source.velocities(n)
            frame_props = source.props(n)
            time_text.set_text('time = {:.2f}'.format(time))
            if not DIM3:
                # 2D
                perc_left, avg_spd_x, avg_spd_y, avg_swrm_vel, avg_swrm_spd, std_swrm_spd = \
                    source.stats(n, DIM3=False)
                stats_text.set_text('{:.1f}% remain\n'.format(perc_left)+
                     '\n  ------ Info ------\n'+
                     r'Agent $|\overline{v}|$'+': {:.2g} {}/s\n'.format(np.linalg.norm(avg_swrm_vel), self.envir.units)+
                     r'Agent $\overline{|v|}$'+': {:.2g} $\\pm$ {:.2g} {}/s\n'.format(avg_swrm_spd, std_swrm_spd, self.envir.units))
                x_text.set_text(r'Fluid $\overline{v}_x$'+': {:.2g} \n'.format(avg_spd_x)+
                     r'Agent $\overline{v}_x$'+': {:.2g}'.format(avg_swrm_vel[0]))
                y_text.set_text(r'Fluid $\overline{v}_y$'+': {:.2g} \n'.format(avg_spd_y)+
                     r'Agent $\overline{v}_y$'+': {:.2g}'.format(avg_swrm_vel[1]))
                if fluid == 'vort' and self.envir.flow is not None:
                    vort = source.vorticity(time)
                    fld.set_array(vort.T)
                    # Limits from _vorticity_norm: symmetric about zero so the
                    # RdBu centre stays white, growing across frames, and fixed
                    # by a clip.
                    fld.norm = _vorticity_norm(vort, source.vort_clip, fld.norm)
                    fld.changed()
                elif fluid == 'quiver' and self.envir.flow is not None:
                    u, v = source.quiver(time)
                    fld.set_UVC(u.T, v.T)
                if mesh_col is not None and self.envir.ibmesh.ndim == 4:
                    ibmesh = self.envir.interpolate_temporal_mesh(time=time)
                    mesh_col.set_segments(ibmesh)
                if downsamp is None:
                    scat.set_offsets(positions)
                    if 'color' in frame_props:
                        scat.set_color(frame_props['color'])
                else:
                    scat.set_offsets(positions[downsamp,:])
                    if 'color' in frame_props:
                        scat.set_color(frame_props.loc[downsamp,'color'])
                # set heading markers
                if plot_heading:
                    angles, passed_over = _heading_angles(
                        self, source, n, frame_props, velocities, downsamp)
                    if passed_over and not angle_props_warned[0]:
                        warnings.warn(_ANGLE_FALLBACK, stacklevel=9)
                        angle_props_warned[0] = True
                    paths = []
                    for angle in angles:
                        if ma.is_masked(angle):
                            paths.append(circle)
                        else:
                            # make the heading marker stick out by one diameter
                            line_verts = np.array([[0,0],[circ_rad*3*np.cos(angle),
                                                        circ_rad*3*np.sin(angle)]])
                            # combine the circle and line vertices
                            verts = np.concatenate([circle.vertices, line_verts])
                            # append to path list
                            paths.append(mPath(verts, codes))
                    scat.set_paths(paths)
                else:
                    scat.set_paths([circle])
                
                if dist == 'hist':
                    n_x, _ = np.histogram(positions[:,0].compressed(), bins_x)
                    n_y, _ = np.histogram(positions[:,1].compressed(), bins_y)
                    for rect, h in zip(patches_x, n_x):
                        rect.set_height(h)
                    for rect, h in zip(patches_y, n_y):
                        rect.set_width(h)
                    if fluid == 'vort' and self.envir.flow is not None:
                        if mesh_col is not None and self.envir.ibmesh.ndim == 4:
                            return [mesh_col, fld, scat, time_text, stats_text, x_text, y_text] + list(patches_x) + list(patches_y)
                        else:
                            return [fld, scat, time_text, stats_text, x_text, y_text] + list(patches_x) + list(patches_y)
                    else:
                        if mesh_col is not None and self.envir.ibmesh.ndim == 4:
                            return [mesh_col, scat, time_text, stats_text, x_text, y_text] + list(patches_x) + list(patches_y)
                        else:
                            return [scat, time_text, stats_text, x_text, y_text] + list(patches_x) + list(patches_y)
                else:
                    pos_x = positions[:,0].compressed()
                    pos_y = positions[:,1].compressed()
                    try:
                        if len(pos_x) > 1:
                            x_density = stats.gaussian_kde(pos_x, fac_x)
                            x_density = x_density(xmesh)
                        elif len(pos_x) == 1:
                            raise np.linalg.LinAlgError
                        else:
                            x_density = np.zeros_like(xmesh)
                    except np.linalg.LinAlgError:
                        idx = (np.abs(xmesh - pos_x[0])).argmin()
                        x_density = np.zeros_like(xmesh); x_density[idx] = 1
                    try:
                        if len(pos_y) > 1:
                            y_density = stats.gaussian_kde(pos_y, fac_y)
                            y_density = y_density(ymesh)
                        elif len(pos_y) == 1:
                            raise np.linalg.LinAlgError
                        else:
                            y_density = np.zeros_like(ymesh)
                    except np.linalg.LinAlgError:
                        idy = (np.abs(ymesh - pos_y[0])).argmin()
                        y_density = np.zeros_like(ymesh); y_density[idy] = 1
                    xdens_plt.set_ydata(x_density)
                    ydens_plt.set_xdata(y_density)
                    if np.max(xdens_plt.get_ydata()) != 0:
                        axHistx.set_ylim(bottom=0, top=np.max(xdens_plt.get_ydata()))
                    else:
                        axHistx.set_ylim(bottom=0)
                    if np.max(ydens_plt.get_xdata()) != 0:
                        axHisty.set_xlim(left=0, right=np.max(ydens_plt.get_xdata()))
                    else:
                        axHisty.set_xlim(left=0)
                    if fluid == 'vort' and self.envir.flow is not None:
                        if mesh_col is not None and self.envir.ibmesh.ndim == 4:
                            return [mesh_col, fld, scat, time_text, stats_text, x_text, y_text, xdens_plt, ydens_plt]
                        else:
                            return [fld, scat, time_text, stats_text, x_text, y_text, xdens_plt, ydens_plt]
                    else:
                        if mesh_col is not None and self.envir.ibmesh.ndim == 4:
                            return [mesh_col, scat, time_text, stats_text, x_text, y_text, xdens_plt, ydens_plt]
                        else:
                            return [scat, time_text, stats_text, x_text, y_text, xdens_plt, ydens_plt]
                
            else:
                # 3D
                perc_left, avg_spd_x, avg_spd_y, avg_spd_z, avg_swrm_vel, avg_swrm_spd, std_swrm_spd = \
                    source.stats(n, DIM3=True)
                # print(n)
                # print(positions.all() is ma.masked)
                flow_text.set_text(r'Agent $|\overline{v}|$'+': {:.2g} {}/s\n'.format(
                                   np.linalg.norm(avg_swrm_vel), self.envir.units)+
                                   r'Agent $\overline{|v|}$'+': {:.2g} $\\pm$ {:.2g} {}/s'.format(
                                   avg_swrm_spd, std_swrm_spd, self.envir.units))
                perc_text.set_text('{:.1f}% remain\n'.format(perc_left))
                x_text.set_text(r'Fluid $\overline{v}_x$'+': {:.2g} {}/s\n'.format(
                                avg_spd_x, self.envir.units)+
                                r'Agent $\overline{v}_x$'+': {:.2g} {}/s'.format(
                                avg_swrm_vel[0], self.envir.units))
                y_text.set_text(r'Fluid $\overline{v}_y$'+': {:.2g} {}/s\n'.format(
                                avg_spd_y, self.envir.units)+
                                r'Agent $\overline{v}_y$'+': {:.2g} {}/s'.format(
                                avg_swrm_vel[1], self.envir.units))
                z_text.set_text(r'Fluid $\overline{v}_z$'+': {:.2g} {}/s\n'.format(
                                avg_spd_z, self.envir.units)+
                                r'Agent $\overline{v}_z$'+': {:.2g} {}/s'.format(
                                avg_swrm_vel[2], self.envir.units))
                # UNFORTUNATELY, 3D matplotlib plotting is very weird about masked 
                #   arrays. The implementation does not parallel 2D: it wants a color 
                #   list that is the same length as the number of points it will be 
                #   plotting, and not the length of the masked array in total. So, 
                #   we have to check for masking and adjust appropriately.
                if downsamp is None:
                    scat._offsets3d = (np.ma.ravel(positions[:,0].compressed()),
                                    np.ma.ravel(positions[:,1].compressed()),
                                    np.ma.ravel(positions[:,2].compressed()))
                    if 'color' in frame_props:
                        if ma.is_masked(positions):
                            not_msk = ~positions[:,0].mask
                            scat.set_color(frame_props.loc[not_msk,'color'])
                        else:
                            scat.set_color(frame_props['color'])
                else:
                    scat._offsets3d = (np.ma.ravel(positions[downsamp,0].compressed()),
                                    np.ma.ravel(positions[downsamp,1].compressed()),
                                    np.ma.ravel(positions[downsamp,2].compressed()))
                    if 'color' in frame_props:
                        if ma.is_masked(positions[downsamp,0]):
                            not_msk = ~positions[downsamp,0].mask
                            scat.set_color(frame_props.loc[downsamp,'color'][not_msk])
                        else:
                            scat.set_color(frame_props.loc[downsamp,'color'])
                if dist == 'hist':
                    n_x, _ = np.histogram(positions[:,0].compressed(), bins_x)
                    n_y, _ = np.histogram(positions[:,1].compressed(), bins_y)
                    n_z, _ = np.histogram(positions[:,2].compressed(), bins_z)
                    for rect, h in zip(patches_x, n_x):
                        rect.set_height(h)
                    for rect, h in zip(patches_y, n_y):
                        rect.set_height(h)
                    for rect, h in zip(patches_z, n_z):
                        rect.set_height(h)
                    fig.canvas.draw()
                    return [scat, time_text, flow_text, perc_text, x_text, 
                        y_text, z_text] + list(patches_x) + list(patches_y) + list(patches_z)
                else:
                    pos_x = positions[:,0].compressed()
                    pos_y = positions[:,1].compressed()
                    pos_z = positions[:,2].compressed()
                    try:
                        if len(pos_x) > 1:
                            x_density = stats.gaussian_kde(pos_x, fac_x)
                            x_density = x_density(xmesh)
                        elif len(pos_x) == 1:
                            raise np.linalg.LinAlgError
                        else:
                            x_density = np.zeros_like(xmesh)
                    except np.linalg.LinAlgError:
                        idx = (np.abs(xmesh - pos_x[0])).argmin()
                        x_density = np.zeros_like(xmesh); x_density[idx] = 1
                    try:
                        if len(pos_y) > 1:
                            y_density = stats.gaussian_kde(pos_y, fac_y)
                            y_density = y_density(ymesh)
                        elif len(pos_y) == 1:
                            raise np.linalg.LinAlgError
                        else:
                            y_density = np.zeros_like(ymesh)
                    except np.linalg.LinAlgError:
                        idy = (np.abs(ymesh - pos_y[0])).argmin()
                        y_density = np.zeros_like(ymesh); y_density[idy] = 1
                    try:
                        if len(pos_z) > 1:
                            z_density = stats.gaussian_kde(pos_z, fac_z)
                            z_density = z_density(zmesh)
                        elif len(pos_z) == 1:
                            raise np.linalg.LinAlgError
                        else:
                            z_density = np.zeros_like(zmesh)
                    except np.linalg.LinAlgError:
                        idz = (np.abs(zmesh - pos_z[0])).argmin()
                        z_density = np.zeros_like(zmesh); z_density[idz] = 1
                    xdens_plt.set_ydata(x_density)
                    ydens_plt.set_ydata(y_density)
                    zdens_plt.set_ydata(z_density)
                    if np.max(xdens_plt.get_ydata()) != 0:
                        axHistx.set_ylim(bottom=0, top=np.max(xdens_plt.get_ydata()))
                    else:
                        axHistx.set_ylim(bottom=0)
                    if np.max(ydens_plt.get_ydata()) != 0:
                        axHisty.set_ylim(bottom=0, top=np.max(ydens_plt.get_ydata()))
                    else:
                        axHisty.set_ylim(bottom=0)
                    if np.max(zdens_plt.get_ydata()) != 0:
                        axHistz.set_ylim(bottom=0, top=np.max(zdens_plt.get_ydata()))
                    else:
                        axHistz.set_ylim(bottom=0)
                    fig.canvas.draw()
                    return [scat, time_text, flow_text, perc_text, x_text, 
                            y_text, z_text, xdens_plt, ydens_plt, zdens_plt]
        # on-screen playback: the frames were chosen to be fps apart in the
        # finished video, so display them that far apart too (in milliseconds).
        anim = animation.FuncAnimation(fig, animate, frames=frames,
                                    interval=1000/fps, repeat=False, blit=True)

        if movie_filename is not None:
            # The frames were chosen for fps, so the writer encodes at fps
            #   unless writer_kwargs says otherwise.
            writer_kwargs = dict(writer_kwargs or {})
            if writer_kwargs.get('fps', fps) != fps:
                warnings.warn("writer_kwargs fps={} replaces fps={}, which the "
                              "frames were chosen for, so the movie plays at "
                              "{:.3g} times playback_rate.".format(
                                  writer_kwargs['fps'], fps,
                                  writer_kwargs['fps']/fps))
            writer_kwargs.setdefault('fps', fps)
            try:
                writer = animation.FFMpegWriter(**writer_kwargs)
                if save_kwargs is None:
                    anim.save(movie_filename, writer=writer, dpi=150)
                else:
                    anim.save(movie_filename, writer=writer, **save_kwargs)
                plt.close()
                print('Video saved to {}.'.format(movie_filename))
            except:
                print('Failed to save animation.')
                print('Check that you have ffmpeg or mencoder installed; these')
                print("aren't Python packages, but stand-alone applications.")
                print("An H.264 encoder is needed on the system's path in order")
                print('to save to that video format.')
                raise
        else:
            plt.show()

