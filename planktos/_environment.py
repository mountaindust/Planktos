'''
Environment class of Planktos.

Created on Tues Jan 24 2017

Author: Christopher Strickland

Email: cstric12@utk.edu
'''

import sys, warnings
from pathlib import Path
import copy
from math import exp, log, sqrt
import numpy as np
import numpy.ma as ma
from itertools import combinations
from scipy import interpolate
from scipy.spatial import distance, ConvexHull
import pandas as pd
if sys.platform == 'darwin': # OSX backend does not support blitting
    import matplotlib
    matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
from matplotlib import animation, colors
from matplotlib.ticker import NullFormatter, MaxNLocator
from mpl_toolkits import mplot3d
from matplotlib.collections import LineCollection

import planktos
from . import _dataio, _geom, _provenance, _recording, fluid, motion

if _dataio.NETCDF:
    from cftime import date2num

__author__ = "Christopher Strickland"
__email__ = "cstric12@utk.edu"
__copyright__ = "Copyright 2017, Christopher Strickland"


def _vertex_bounds(mesh):
    '''Return (lo, hi), the per-axis minimum and maximum over every vertex of
    an ibmesh, static (M, V, D) or moving (T, M, V, D): two length-D arrays.'''
    verts = np.asarray(mesh, dtype=np.float64).reshape(-1, mesh.shape[-1])
    return verts.min(axis=0), verts.max(axis=0)


def _step_times(t0, T, dt):
    '''The times t_0 = t0 < t_1 < ... < t_n = T that end the steps of
    calculate_FTLE's integration loops, as a list of floats.

    t_k = t0 + k*dt for 0 < k < n, and t_n = T exactly, so every step has
    length dt except the last, whose length T - t_(n-1) lies in (0, dt]. The
    step count n is ceil((T - t0)/dt), except that a ratio (T - t0)/dt within
    a relative 1e-9 of an integer counts as that integer, so roundoff in the
    ratio neither adds a step of negligible length nor drops a step. Assumes
    T > t0 and dt > 0.
    '''
    ratio = (T - t0)/dt
    n = int(round(ratio))
    if n < 1 or abs(ratio - n) > 1e-9*ratio:
        n = int(np.ceil(ratio))
    # Each time is computed from t0 directly, not by adding dt repeatedly,
    #   so roundoff does not accumulate over the steps.
    return [t0 + k*dt for k in range(n)] + [T]


class Environment:
    '''
    Rectangular environment containing fluid info, immersed meshes, and Swarms.

    The Environment class does much of the heavy lifting of Planktos. It loads 
    and contains information about the fluid velocity field, the dimensions of 
    the physical environment being simulated, boundary conditions for the agents, 
    the agent Swarms that are in the environment, any immersed meshes, and all 
    simulation time information. Additionally, it provides functions for 
    calculating vorticity and FTLE, plotting the fluid environment, and 
    calling the move function on all Swarms contained in the environment. It 
    is essential to any Planktos simulation and typically the first Planktos 
    object you create.

    Parameters
    ----------
    Lx, Ly : float, default=10
        Length of domain in x and y direction, meters
    Lz : float, optional
        Length of domain in z direction
    x_bndry : {'zero', 'noflux', 'periodic'} as str or [str, str], default='zero'
        agent boundary condition in the x-axis (if the same on both sides), or 
        [left bndry condition, right bndry condition]. Choices are 'zero', 
        'noflux', and 'periodic'. Agents leaving a zero boundary condition will 
        be marked as masked and cease to be updated or plotted afterward. In the 
        noflux case, agents will undergo a sliding collision with the boundary. 
        Movement that would have occurred through the boundary will be projected 
        onto the boundary instead. In the periodic case, agents leaving one side 
        of the domain will reenter on the other side.
    y_bndry : str or [str, str], default='zero'
        agent boundary condition in the y-axis (if the same on both sides), or 
        [left bndry condition, right bndry condition].
    z_bndry : str or [str, str], default='noflux'
        agent boundary condition in the z-axis (if the same top and bottom), or 
        [low bndry condition, high bndry condition].
    flow : list of ndarrays, optional
        This only needs to be specified if you already have a fluid velocity field 
        loaded as a list of numpy arrays and wish to add it to the environment 
        directly. Otherwise, the fluid velocity field will be assumed to be zero 
        everywhere until something is loaded or created via a method of this class 
        or by assigning a FluidData object to the flow attribute of this class. 
        If you specify a fluid velocity field here, it should be of the following 
        format:  
        [x-vel field ndarray ([t],i,j,[k]), y-vel field ndarray ([t],i,j,[k]),
        z-vel field ndarray if 3D].
        Note! i is x index, j is y index, with the value of x and y increasing
        as the index increases. The velocity field mesh will be inferred from 
        the shape of the ndarrays under the assumption that the mesh is regular
        and includes values on the domain boundary. If the velocity field is time 
        varying, the parameter 'flow_times' must also be given as an iterable of
        times at which the fluid velocity is specified (as indexed by t in the 
        first dimension of each of the fluid ndarrays).
    flow_times : (float, float) or increasing iterable of floats, optional
        (tstart, tend) or iterable of times at which the fluid velocity
        is specified or scalar dt; required if flow is time-dependent.
    periodic_dim : bool or tuple of bool, default=False
        whether the fluid data (passed via flow) is periodic in each spatial
        dimension. Governs how the flow is interpolated at the domain edges and
        is independent of the agent boundary conditions (x_bndry/y_bndry/z_bndry).
        Only applies to the flow= path; the data loaders set this themselves.
    periodic_time : True or float, optional
        for time-varying flow= data covering one cycle of time-periodic flow,
        which then repeats indefinitely: the period, or True to infer it (see
        FluidData). The data loaders take this argument themselves.
    rho : float, optional
        fluid density of environment, kg/m**3 (optional, m here meaning length units).
        Auto-calculated if mu and nu are provided.
    mu : float, optional 
        dynamic viscosity, kg/(m*s), Pa*s, N*s/m**2 (optional, m here meaning length units).
        Auto-calculated if rho and nu are provided.
    nu : float, optional 
        kinematic viscosity, m**2/s (optional, m here meaning length units).
        Auto-calculated if rho and mu are provided.
    char_L : float, optional 
        characteristic length scale. Used for calculating Reynolds
        number, especially in the case of immersed structures (ibmesh)
        and/or when simulating inertial particles
    U : float, optional
        characteristic fluid speed. Used for some calculations.
    init_swarms : Swarm object or list of Swarm objects, optional
        initial Swarms in this environment. Can be added later.
    units : string, default='m'
        length units to use, default is meters. Note that you will
        manually need to change self.g (accel due to gravity) if using
        something else. Also, none of the methods of this class use this 
        attribute in any way, so it's probably best to work in meters.
    ibmesh_color : matplotlib color format, optional
        color of the ibmesh. Defaults to black in 2D, 'dimgrey' in 3D.

    Attributes
    ----------
    L : list of floats
        length of the domain [x, y, [z]] in the stated units; the tiled length
        once the domain is tiled
    tiling : tuple of int
        number of tiles along each axis, set by tile_domain; all ones when
        untiled
    units : str
        A place to remind yourself of the spatial units you are working in. Note 
        that none of the methods of this class use this attribute in any way, 
        so it's probably best to work in meters.
    bndry :  list of lists, each with two of {'zero', 'noflux', 'periodic'}
        Boundary conditions in each direction [x, y, [z]] for agents
    swarms : list of Swarm objects
        The Swarms that belong to this environment
    time : float
        current environment time
    time_history : list of floats
        list of past time states
    flow : FluidData or None
        the fluid velocity field and its interpolation in time; None until a
        fluid is set, and agents then see zero velocity. Assigning a fluid, as
        every fluid loader does, raises RuntimeError while recording, and
        ValueError if the loaded ibmesh cannot be put in the fluid's dimension;
        either way the Environment is left unchanged. A 3D triangle mesh can
        be used with a 2D fluid only if it is a 2D shape extruded straight
        along the out-of-plane axis (the geometry of a 2D simulation usually
        is); the mesh is then replaced by that 2D shape. Assigning a fluid
        after tile_domain raises ValueError.
    h_p : float
        height of porous region in analytic flows, e.g. Brinkman
    g : float
        accel due to gravity (length units/s**2). Only active for models of 
        motion that include gravity (this is not the default)
    rho : float
        fluid density, kg/m**3
    mu : float
        dynamic viscosity, kg/(m*s)
    nu : float
        kinematic viscosity, m**2/s
    char_L : float
        characteristic length, m
    U : float
        characteristic fluid speed, m/s
    netcdf : netCDF4 Dataset object
        only present if a netCDF file has been loaded for reading
    ibmesh : ndarray
        This is either an Nx2x2 array (2D, line mesh) or an Nx3x3 array (3D,
        triangular mesh) specifying internal mesh structures that agents will
        treat as solid barriers. Each value of the first index into the array
        specifies a mesh element, and each 1x2 or 1x3 contained in that index
        is a point in space (so, two for a line, three for a triangle). A
        moving 2D mesh is TxNx2x2, one Nx2x2 mesh per time in ibmesh_times.
        Avoid mesh structures that intersect with a periodic boundary - behavior
        related to this is not implemented. Assigning a mesh after tile_domain
        raises ValueError.
    max_meshpt_dist : float or None
        maximum length of a static mesh segment in ibmesh, typically determined
        automatically. This is used in search algorithms to winnow down the
        number of mesh elements to search for intersections of movement. None
        for a moving mesh.
    ibmesh_times : ndarray of floats or None
        if specified, the time stamp for each index t in the ibmesh (time 
        varying meshes only)
    ibmesh_period : float or None
        the period of a moving mesh that repeats in time, set by
        read_IB2d_mesh_data's periodic_time; None otherwise
    ibmesh_color : matplotlib color format
        color of the ibmesh. Defaults to black in 2D, 'dimgrey' in 3D.
    plot_structs : list of function handles
        List of functions that plot additional environment structures which the 
        agents are unaware of. E.g., for visual purposes only.
    plot_structs_args : List of tuples
        List of argument tuples to be passed to plot_structs functions, after 
        ax (the plot axis object) is passed
    FTLE_largest : ndarray
        FTLE field calculated using the largest eigenvalue. Holds the
        backward-time field when calculate_FTLE was called with backward=True.
    FTLE_smallest : ndarray
        FTLE field calculated using the smallest eigenvalue (the contraction
        exponent of the forward map). NOTE: this is NOT backward-time FTLE -- for
        incompressible flow it is identically -FTLE_largest. For a true
        backward-time field, call calculate_FTLE(..., backward=True).
    FTLE_loc : Nx2 masked ndarray
        spatial points on which the FTLE mesh was calculated
    FTLE_loc_end : Nx2 masked ndarray
        final locations for each of the FTLE mesh points
    FTLE_t0 : float
        start-time for the FTLE calculation
    FTLE_T : float
        integration time for FTLE
    FTLE_grid_dim : tuple of int
        grid dimension for the FTLE calculation (x,y,[z])
    FTLE_backward : bool
        whether the stored FTLE fields are backward-time
    mag_grad : ndarray
        acts as a cache for the gradient of magnitude of the fluid velocity
    mag_grad_time : float
        simulation time at which magnitude gradient above was calculated

    Examples
    --------
    Create a 3D environment that is 10x10x10 meters with fluid density and 
    dynamic viscosity recorded. The fluid velocity is zero everywhere, but can
    be set to something different later.

    >>> envir = planktos.Environment(Lz=10, rho=1000, mu=1000)

    Create a 2D 5x3 meter Environment with zero fluid velocity.

    >>> envir = planktos.Environment(Lx=5, Ly=3)
    '''


    def __init__(self, Lx=10, Ly=10, Lz=None,
                 x_bndry='zero', y_bndry='zero', z_bndry='noflux', flow=None,
                 flow_times=None, periodic_dim=False, rho=None, mu=None, nu=None,
                 char_L=None, U=None, init_swarms=None, units='m', ibmesh_color=None,
                 periodic_time=None):

        # Tile counts once tile_domain has run. Set first: the flow and ibmesh
        #   setters below consult it.
        self._tiling = None
        self._tiling_record = None

        # Save domain size, units
        if Lz is None:
            self.L = [Lx, Ly]
        else:
            self.L = [Lx, Ly, Lz]
        self.units = units

        # Parse boundary conditions
        self.bndry = []
        self.set_boundary_conditions(x_bndry, y_bndry, z_bndry)

        ##### Fluid velocity field variables #####
        self.mag_grad = None
        self.mag_grad_time = None

        if flow is not None:
            try:
                assert isinstance(flow, list)
                assert len(flow) > 1, 'flow must be specified for each dimension'
                for ii in range(len(flow)):
                    assert isinstance(flow[ii], np.ndarray)
            except AssertionError:
                tb = sys.exc_info()[2]
                raise AttributeError(
                    'flow must be specified as a list of ndarrays.').with_traceback(tb)
            if Lz is not None:
                # 3D flow
                assert len(flow) == 3, 'Must specify flow in x, y and z direction'
                assert flow[0].shape[0] == flow[1].shape[0] == flow[2].shape[0]
                if len(flow[0].shape)==4:
                    # time-dependent flow
                    assert flow_times is not None, "Must provide flow_times"
                else:
                    assert flow_times is None, "flow_times provided but fluid data is not time varying"
            else:
                # 2D flow
                assert flow[0].shape[0] == flow[1].shape[0]
                if len(flow[0].shape) == 3:
                    # time-dependent flow
                    assert flow_times is not None, "Must provide flow_times"
                else:
                    assert flow_times is None, "flow_times provided but fluid data is not time varying"
            flow_points, flow_times = self._get_flow_variables(flow[0].shape,
                                                               flow_times)
            self.flow = fluid.FluidData(flow, flow_points, flow_times,
                                        periodic_dim=periodic_dim,
                                        periodic_time=periodic_time)
        else:
            self.flow = None

        ##### Provenance -- what produced the fluid and the ibmesh #####

        # These record the loader call behind each, so that a run archive can
        #   say what it was recorded against and, eventually, rebuild an
        #   environment without serializing the fluid. Loaders fill them in
        #   themselves (see planktos/_provenance.py); anything set by direct
        #   assignment -- envir.ibmesh = mesh, and the flow= path just below --
        #   leaves None or a record that says plainly it cannot be replayed.
        self._fluid_provenance = None
        self._ibmesh_provenance = None
        self._netcdf_provenance = None

        # The active RunRecorder, or None. The time-advance hook finds it here,
        #   which is why there can only be one per Environment.
        self._recorder = None
        # Where this environment last recorded to. Outlives the recorder, so
        #   that a plot of a finished run reads what that run wrote about the
        #   fluid rather than reading the fluid again.
        self._archive_path = None
        # Which step is being taken. Under a capture schedule len(time_history)
        #   counts kept states, not steps, so the environment counts steps
        #   itself, and both trigger sites ask it the same question.
        self._step_count = 0
        # Capture every k-th step, counting from the step recording began at.
        #   k == 1 makes the predicate below always true, which is the state
        #   whenever nothing is recording.
        self._capture_interval = 1
        self._capture_phase = 0

        if flow is not None:
            # Arrays handed over in process have no call to replay: the data
            #   came from the caller's own memory, not from a file this could
            #   name. Record the shapes so an archive can still be validated
            #   against them, and mark the loader null rather than inventing
            #   one -- a reader must be able to tell this case from a real
            #   loader call.
            self._fluid_provenance = {
                'loader': None,
                'note': 'arrays supplied directly to Environment()',
                'kwargs': {'flow': _provenance.jsonable(flow),
                           'flow_times': _provenance.jsonable(flow_times),
                           'periodic_dim': _provenance.jsonable(periodic_dim),
                           'periodic_time': _provenance.jsonable(periodic_time)}}

        ##### swarm list #####

        self.swarms = []
        if init_swarms is not None:
            if not isinstance(init_swarms, list):
                init_swarms = [init_swarms]
            for sw in init_swarms:
                if getattr(sw, 'envir', None) is None:
                    # A Swarm still being constructed, which builds its default
                    #   Environment this way: nothing to leave or project yet.
                    sw.envir = self
                    self.swarms.append(sw)
                else:
                    # As add_swarm does: leave the old Environment, fit this
                    #   one's dimension, and join this one's list.
                    sw._change_envir(self)

        ##### Fluid Variables #####

        # rho: Fluid density kg/m**3
        # mu: Dynamic viscosity kg/(m*s)
        # nu: Kinematic viscosity m**2/s
        if rho == 0 or mu == 0 or nu == 0:
            raise RuntimeError("Viscosity and density of fluid cannot be zero.")
        if rho is not None and mu is not None:
            self._rho = rho
            self._mu = mu
            self._nu = mu/rho
        elif rho is not None and nu is not None:
            self._rho = rho
            self._mu = nu*rho
            self._nu = nu
        elif mu is not None and nu is not None:
            self._rho = mu/nu
            self._mu = mu
            self._nu = nu
        else:
            self._rho = rho
            self._mu = mu
            self._nu = nu

        # characteristic length
        self.char_L = char_L
        # characteristic fluid speed
        self.U = U
        # porous region height
        self.h_p = None
        # accel due to gravity
        self.g = 9.80665 # m/s**2

        ##### Immersed Boundary Mesh #####
        
        self.ibmesh = None # if static: Nx2x2 or Nx3x3 (element, pt in element, (x,y,z))
                           # if moving: TxNx2x2 or TxNx3x3
        self.max_meshpt_dist = None # max length of a (static) mesh segment.
                                    #  Stays None if mesh is moving.
        self.ibmesh_times = None
        self.ibmesh_period = None
        # The configuration _check_ibmesh_in_domain last accepted: (the mesh
        #   array itself, tuple(L), the boundary types), or None.
        self._ibmesh_checked = None
        if ibmesh_color is None:
            if Lz is None:
                self.ibmesh_color = 'k'
            else:
                self.ibmesh_color = 'dimgrey'
        else:
            self.ibmesh_color = ibmesh_color

        ##### Environment Structure Plotting #####

        # NOTE: the agents do not interact with these structures; for plotting only!

        # List of functions that plot additional environment structures
        self.plot_structs = []
        # List of arguments tuples to be passed to these functions, after ax
        self.plot_structs_args = []

        ##### Initialize Time #####

        # By default, time is updated whenever an individual swarm moves (swarm.move()),
        #   or when all swarms in the environment are collectively moved.
        self.time = 0.0
        self.time_history = []

        ##### FTLE fields #####
        self.FTLE_largest = None
        self.FTLE_smallest = None # contraction exponent; NOT backward-time FTLE
        self.FTLE_loc = None
        self.FTLE_loc_end = None
        self.FTLE_t0 = None
        self.FTLE_T = None
        self.FTLE_grid_dim = None
        self.FTLE_backward = None # whether the stored FTLE field is backward-time


    #######################################################################
    #####                         PROPERTIES                          #####
    #######################################################################


    @property
    def mu(self):
        return self._mu

    @mu.setter
    def mu(self, m):
        self._mu = m
        if self.rho is not None and self.nu is None:
            self._nu = self.mu/self.rho
        elif self.rho is None and self.nu is not None:
            self._rho = self.mu/self.nu
        elif self.rho is not None and self.nu is not None:
            warnings.warn("Both nu and rho are already set. "+
                "Skipping auto-update, please verify all values for consistency!")
        

    @property
    def nu(self):
        return self._nu

    @nu.setter
    def nu(self, n):
        self._nu = n
        if self.rho is not None and self.mu is None:
            self._mu = self.nu/self.rho
        elif self.rho is None and self.mu is not None:
            self._rho = self.mu/self.nu
        elif self.rho is not None and self.mu is not None:
            warnings.warn("Both mu and rho are already set. "+
                "Skipping auto-update, please verify all values for consistency!")


    @property
    def rho(self):
        return self._rho

    @rho.setter
    def rho(self, r):
        self._rho = r
        if self.mu is not None and self.nu is None:
            self._nu = self.mu/self.rho
        elif self.mu is None and self.nu is not None:
            self._mu = self.nu/self.rho
        elif self.mu is not None and self.nu is not None:
            warnings.warn("Both mu and nu are already set. "+
                "Skipping auto-update, please verify all values for consistency!")


    @property
    def flow(self):
        return self._flow

    @flow.setter
    def flow(self, new_flow):
        # Every fluid entry point assigns here, so this is where an ibmesh
        #   loaded before the fluid is fitted to it, or the fluid refused. The
        #   fit is computed before anything is stored, so a refusal leaves the
        #   Environment as it was. __init__ assigns the flow before ibmesh
        #   exists, hence getattr.
        self._refuse_once_tiled('assign a fluid')
        if getattr(self, '_recorder', None) is not None:
            self._refuse_while_recording()
        mesh = getattr(self, 'ibmesh', None)
        if (new_flow is not None and new_flow.flow_times is not None
                and getattr(self, 'ibmesh_times', None) is not None):
            self._check_time_periods(new_flow.period, self.ibmesh_period)
        if new_flow is not None and mesh is not None:
            fitted = self._fit_ibmesh(mesh, new_flow)
            if fitted is not mesh:
                self.ibmesh = fitted
                self.max_meshpt_dist = _geom.max_edge_length(fitted)
        self._flow = new_flow


    def _check_time_periods(self, flow_period, mesh_period):
        '''Refuse a fluid and a moving mesh that repeat with different
        periods; warn when only one of them repeats.'''

        if flow_period is not None and mesh_period is not None:
            if not np.isclose(flow_period, mesh_period, rtol=1e-6, atol=0):
                raise ValueError(
                    'the fluid repeats every {:g} but the moving immersed mesh '
                    'every {:g}.'.format(flow_period, mesh_period))
        elif flow_period is not None or mesh_period is not None:
            repeats, holds = (('fluid', 'moving immersed mesh')
                              if flow_period is not None
                              else ('moving immersed mesh', 'fluid'))
            warnings.warn(
                'the {} repeats in time but the {} does not, so the {} holds '
                'its last state once its data ends.'.format(repeats, holds,
                                                           holds), UserWarning)


    @property
    def ibmesh(self):
        return self._ibmesh

    @ibmesh.setter
    def ibmesh(self, mesh):
        # Every mesh loader assigns here, as does a direct assignment; the
        #   tiled mesh is the one thing written past it, by tile_domain.
        self._refuse_once_tiled('assign an immersed mesh')
        self._ibmesh = mesh


    @property
    def tiling(self):
        return (1,)*len(self.L) if self._tiling is None else self._tiling


    def _fit_ibmesh(self, mesh, flow):
        '''Return an immersed mesh in the spatial dimension of a fluid.

        A mesh already in that dimension is returned unchanged, as the same
        object. A static 3D triangle mesh meeting a 2D fluid is reduced to 2D
        segments when it is a straight extrusion along the axis the fluid
        dropped -- z for fluid that was never 3D.

        Parameters
        ----------
        mesh : ndarray
            an ibmesh, static or moving
        flow : FluidData

        Raises
        ------
        ValueError
            if the mesh cannot be put in the fluid's dimension
        '''

        mesh_dim = mesh.shape[-1]
        if mesh_dim == flow.ndim:
            return mesh
        if mesh_dim == 3 and flow.ndim == 2 and mesh.ndim == 3:
            axis = flow._flat[0] if flow._flat else 2
            try:
                return _geom.flatten_extruded_mesh(mesh, axis)
            except ValueError as err:
                raise ValueError(
                    "A 2D fluid is incompatible with this 3D immersed boundary "
                    "mesh: {}. Only a mesh extruded straight along {}, as a 2D "
                    "simulation's geometry is, has a single 2D "
                    "cross-section.".format(err, 'xyz'[axis])) from None
        raise ValueError(
            "A {}D fluid is incompatible with this {}D immersed boundary "
            "mesh.".format(flow.ndim, mesh_dim))


    #######################################################################
    #####                        FLUID SETTERS                        #####
    #######################################################################


    @_provenance.records_provenance('_fluid_provenance', describes='flow')
    def set_brinkman_flow(self, alpha, h_p, U, dpdx, res=101, tspan=None,
                          periodic_dim=False):
        r'''Get a fully developed Brinkman flow with a porous region.

        This method sets the environment fluid velocity as a 1D Brinkman flow 
        based on a porous layer of height h_p in the bottom of the domain.
        Velocity gradient is zero in the x-direction and all flow moves parallel 
        to the x-axis. Porous region is the lower part of the y-domain (2D) or
        z-domain (3D) with width h_p and an empty region above. For 3D flow, the
        velocity profile is the same on all slices y=c. The decision to set
        2D vs. 3D flow is based on the current dimension of the environment.

        After this method is successfully called, the flow property of the 
        Environment class will be set to the resulting Brinkman flow, and h_p 
        will be set in the Environment's properties.

        Parameters
        ----------
        alpha : float
            equal to 1/(hydraulic permeability). alpha=0 implies free flow 
            (infinitely permeable)
        h_p : float
            height of porous region
        U : float or list of floats
            velocity at top of domain (v in input3d of IB2d). If a list of 
            floats, will create a time varying fluid velocity field with 
            Brinkman flow matching each U at a series of time points. The time 
            points are determined by tspan.
        dpdx : float or list of floats
            dp/dx change in momentum constant. if a list, will correspond to 
            a time varying flow field with those values of dp/dx.
        res : int
            resolution of the flow; that is, number of points at which to 
            resolve the flow, including boundaries
        tspan : [float, float] or iterable of floats, optional
            corresponds to [tstart, tend] (start time and end time with an
            evenly spaced time mesh) or an iterable of times at which flow is
            specified in the case of a time-varying flow field. if not specified
            and U/dpdx are iterable, dt=1 will be used with a start time of zero.
        periodic_dim : bool or tuple of bool, default=False
            whether the generated flow is periodic in each spatial dimension
            (governs interpolation at the domain edges; independent of the agent
            boundary conditions).

        Examples
        --------
        Create a 3D environment with time varying Brinkman flow

        >>> envir = planktos.Environment(Lz=10, rho=1000, mu=1000)
        >>> U=0.1*np.array(list(range(0,5))+list(range(5,-5,-1))+list(range(-5,8,3)))
        >>> envir.set_brinkman_flow(alpha=66, h_p=1.5, U=U, dpdx=np.ones(20)*0.22306, 
            res=101, tspan=[0, 20])

        Notes
        -----
        Brinkman's equation [1]_ is written as
        
        .. math::
            \rho(\mathbf{u}_{t}(\mathbf{x},t) +\mathbf{u}(\mathbf{x},t)\cdot\nabla 
            \mathbf{u}(\mathbf{x},t)) = -\nabla p(\mathbf{x},t) + \mu \nabla^2 
            \mathbf{u}(\mathbf{x},t) - \alpha \mu \mathbf{u}(\mathbf{x},t)

        where is :math:`\alpha` is the inverse of the hydraulic permeability. 
        We take a region of height h_p where :math:`\alpha>0` with parallel shear 
        flow above it, and we assume that the flow is steady 
        (:math:`\partial u/\partial t=0`), fully developed 
        (:math:`\partial u/\partial x=0`), and zero in all cross-stream directions. 
        In this case, the equations can be reduced to an analytical solution, 
        which is what we evaluate here. See [2]_ for more information.

        References
        ----------
        .. [1] H.C. Brinkman, (1949). "A calculation of the viscous force exerted 
           by a flowing fluid on a dense swarm of particles," Applied Scientific 
           Research 1, 27(34).
        .. [2] C. Strickland, L.A. Miller, A. Santhanakrishnan, C. Hamlet, 
           N.A. Battista, V. Pasour (2017). "Three-dimensional low Reynolds 
           number flows near biological filtering and protective layers," Fluids, 
           2(62).

        See Also
        --------
        set_two_layer_channel_flow
        set_canopy_flow
        '''
        self._refuse_once_tiled('load a fluid')
        self._refuse_while_recording()


        ##### Parse parameters #####
        if tspan is not None and not hasattr(U, '__iter__'):
            warnings.warn("tspan specified but U is constant: Flow will be constant in time.", UserWarning)
        assert tspan is None or (hasattr(tspan, '__iter__') and len(tspan) > 1), 'tspan not recognized.'
        if hasattr(U, '__iter__'):
            try:
                assert hasattr(dpdx, '__iter__')
                assert len(dpdx) == len(U)
            except AssertionError:
                print('dpdx must be the same length as U.')
                raise
            if tspan is not None and len(tspan) > 2:
                assert len(tspan) == len(dpdx), "tspan must be same length as U/dpdx"
        else:
            assert not hasattr(dpdx, '__iter__'), 'dpdx must be the same length as U.'
            U = [U]
            dpdx = [dpdx]

        if self.mu is None or self.rho is None:
            print('Fluid properties of environment are unspecified.')
            print('mu = {}'.format(self.mu))
            print('Rho = {}'.format(self.rho))
            raise AttributeError

        ##### Calculate constant parameters #####

        # Get y-mesh
        if len(self.L) == 2:
            y_mesh = np.linspace(0, self.L[1], res)
            b = self.L[1] - h_p
        else:
            y_mesh = np.linspace(0, self.L[2], res)
            b = self.L[2] - h_p

        ##### Calculate flow velocity #####
        flow = np.zeros((len(U), res, res)) # t, y, x
        t = 0
        for v, px in zip(U, dpdx):
            # Check for v = 0
            if v != 0:
                # Calculate C and D constants and then get A and B based on these

                D = ((exp(-alpha*h_p)/(alpha**2*self.mu)*px - exp(-2*alpha*h_p)*(
                    v/(1+alpha*b)+(2-alpha**2*b**2)*px/(2*alpha**2*self.mu*(1+alpha*b))))/
                    (1-exp(-2*alpha*h_p)*((1-alpha*b)/(1+alpha*b))))

                C = (v/(1+alpha*b) + (2-alpha**2*b**2)*px/((2*alpha**2*self.mu)*(1+alpha*b)) - 
                    D*(1-alpha*b)/(1+alpha*b))

                A = alpha*C - alpha*D
                B = C + D - px/(alpha**2*self.mu)

                for n, z in enumerate(y_mesh-h_p):
                    if z > 0:
                        #Region I
                        flow[t,n,:] = z**2*px/(2*self.mu) + A*z + B
                    else:
                        #Region 2
                        if C > 0 and D > 0:
                            flow[t,n,:] = exp(log(C)+alpha*z) + exp(log(D)-alpha*z) - px/(alpha**2*self.mu)
                        elif C <= 0 and D > 0:
                            flow[t,n,:] = exp(log(D)-alpha*z) - px/(alpha**2*self.mu)
                        elif C > 0 and D <= 0:
                            flow[t,n,:] = exp(log(C)+alpha*z) - px/(alpha**2*self.mu)
                        else:
                            flow[t,n,:] = -px/(alpha**2*self.mu)
            else:
                print('U=0: returning zero flow for these time-steps.')
            t += 1

        flow = flow.squeeze() # This is 2D Brinkman flow, either t,y,x or y,x.

        ##### Set flow in either 2D or 3D domain #####

        if len(self.L) == 2:
            # 2D
            if len(flow.shape) == 2:
                # no time; (y,x) -> (x,y) coordinates
                flow = flow.T
                flow_points, flow_times = self._get_flow_variables(flow.shape)
                self.flow = fluid.FluidData([flow, np.zeros_like(flow)],
                                            flow_points, flow_times,
                                            periodic_dim=periodic_dim)
            else:
                #time-dependent; (t,y,x)-> (t,x,y) coordinates
                flow = np.transpose(flow, axes=(0, 2, 1))
                if tspan is None:
                    flow_points, flow_times = self._get_flow_variables(flow.shape, tspan=1)
                else:
                    flow_points, flow_times = self._get_flow_variables(flow.shape, tspan=tspan)
                self.flow = fluid.FluidData([flow, np.zeros_like(flow)],
                                            flow_points, flow_times,
                                            periodic_dim=periodic_dim)
                
        else:
            # 3D
            if len(flow.shape) == 2:
                # (z,x) -> (x,y,z) coordinates
                flow = np.broadcast_to(flow, (res, res, res)) #(y,z,x)
                flow = np.transpose(flow, axes=(2, 0, 1)) #(x,y,z)
                flow_points, flow_times = self._get_flow_variables(flow.shape)
                self.flow = fluid.FluidData([flow, np.zeros_like(flow), np.zeros_like(flow)],
                                            flow_points, flow_times,
                                            periodic_dim=periodic_dim)
            else:
                # (t,z,x) -> (t,z,y,x) coordinates
                flow = np.broadcast_to(flow, (res,flow.shape[0],res,res)) #(y,t,z,x)
                flow = np.transpose(flow, axes=(1, 3, 0, 2)) #(t,x,y,z)
                if tspan is None:
                    flow_points, flow_times = self._get_flow_variables(flow.shape, tspan=1)
                else:
                    flow_points, flow_times = self._get_flow_variables(flow.shape, tspan=tspan)
                self.flow = fluid.FluidData([flow, np.zeros_like(flow), np.zeros_like(flow)],
                                            flow_points, flow_times,
                                            periodic_dim=periodic_dim)
        self._reset_flow_variables()
        self.h_p = h_p



    @_provenance.records_provenance('_fluid_provenance', describes='flow')
    def set_two_layer_channel_flow(self, a, h_p, Cd, S, res=101, periodic_dim=False):
        '''Apply wide-channel flow with vegetation layer according to the
        two-layer model described in Defina and Bixio (2005), 
        "Vegetated Open Channel Flow" [3]_. 
        
        The decision to set 2D vs. 3D flow is based on the current dimension of
        the environment and the fluid velocity is always time-independent.

        Parameters
        ----------
        a : float
            vegetation density, given by Az*m, where Az is the frontal area of 
            vegetation per unit depth and m the number of stems per unit area 
            (1/m), assumed constant
        h_p : float
            plant height (m)
        Cd : float
            drag coefficient, assumed uniform (unitless)
        S : float 
            bottom slope (unitless, 0-1 with 0 being no slope, resulting in no flow)
        res : int
            number of points at which to resolve the flow, including boundaries
        periodic_dim : bool or tuple of bool, default=False
            whether the generated flow is periodic in each spatial dimension
            (governs interpolation at the domain edges; independent of the agent
            boundary conditions).

        See Also
        --------
        set_brinkman_flow
        set_canopy_flow

        Notes
        -----
        In addition to self.flow, this will set self.h_p = h_p

        References
        ----------
        .. [3] A. Defina and A.C. Bixio, (2005). "Mean flow and turbulence in 
           vegetated open channel flow," Water Resources Research, 41(7).
        '''
        self._refuse_once_tiled('load a fluid')
        self._refuse_while_recording()

        # Get channel height
        H = self.L[-1]
        # Get empirical length scale, Meijer and Van Valezen (1999)
        alpha = 0.0144*sqrt(H*h_p)
        # dimensionless beta
        beta = sqrt(Cd*a*h_p**2/alpha)
        # Von Karman's constant
        chi = 0.4

        # Get y-mesh
        y_mesh = np.linspace(0, H, res)

        # Find layer division
        h_p_index = np.searchsorted(y_mesh,h_p)

        # get flow velocity profile for vegetation layer
        u = np.zeros_like(y_mesh)
        u[:h_p_index] = np.sqrt(2*self.g*S/(beta*alpha/h_p**2)*(
            (H/h_p-1)*np.sinh(beta*y_mesh[:h_p_index]/h_p)/np.cosh(beta) + 1/beta))

        # compute u_h_p
        u_h_p = np.sqrt(2*self.g*S/(beta*alpha/h_p**2)*(
                        (H/h_p-1)*np.sinh(beta)/np.cosh(beta) + 1/beta))
        # estimate du_h_p/dz
        delta_z = 0.000001
        u_h_p_lower = np.sqrt(2*self.g*S/(beta*alpha/h_p**2)*(
            (H/h_p-1)*np.sinh(beta*(h_p-delta_z)/h_p)/np.cosh(beta) + 1/beta))
        du_h_pdz = (u_h_p-u_h_p_lower)/delta_z

        # calculate h_s parameter
        h_s = (self.g*S+np.sqrt((self.g*S)**2 + (4*(chi*du_h_pdz)**2)
               *self.g*S*(H-h_p) ))/(2*chi**2*du_h_pdz**2)

        # friction velocity, Klopstra et al. (1997), Nepf and Vivoni (2000)
        d = h_p - h_s
        u_star = np.sqrt(self.g*S*(H-d))

        # calculate z_0 parameter
        z_0 = h_s*np.exp(-chi*u_h_p/u_star)

        # get flow velocity profile for surface layer
        u[h_p_index:] = u_star/chi*np.log((y_mesh[h_p_index:]-d)/z_0)

        flow_points, flow_times = self._get_flow_variables((res,)*len(self.L))

        # broadcast to flow
        if len(self.L) == 2:
            # 2D
            self.flow = fluid.FluidData([np.broadcast_to(u,(res,res)), np.zeros((res,res))],
                                        flow_points, flow_times,
                                        periodic_dim=periodic_dim)
        else:
            # 3D
            self.flow = fluid.FluidData([np.broadcast_to(u,(res,res,res)),
                                         np.zeros((res,res,res)), np.zeros((res,res,res))],
                                         flow_points, flow_times,
                                         periodic_dim=periodic_dim)

        # housekeeping
        self._reset_flow_variables()
        self.h_p = h_p



    @_provenance.records_provenance('_fluid_provenance', describes='flow')
    def set_canopy_flow(self, h, a, u_star=None, U_h=None, beta=0.3, C=0.25,
                        res=101, tspan=None, periodic_dim=False):
        '''
        Apply flow within and above a uniform homogeneous canopy according to 
        the model described in Finnigan and Belcher (2004), "Flow over a hill 
        covered with a plant canopy" [4]_. 
        
        The decision to set 2D vs. 3D flow is based on the current dimension of
        the environment. Default values for beta and C are based on Finnigan & 
        Belcher [4]_. Must specify two of u_star, U_h, and beta, though beta has 
        a default value of 0.3 so just giving u_star or U_h will also work. 
        If one of u_star, U_h, or beta is given as a list-like object, the flow 
        will vary in time.

        Parameters
        ----------
        h : float
            height of canopy (m)
        a : float
            leaf area per unit volume of space $m^{-1}$. Typical values are a=1.0 
            for dense spruce to a=0.1 for open woodland
        u_star : float, optional (may set U_h instead)
            canopy friction velocity. u_star = U_h*beta if not set
        U_h : float, optional (may set u_star instead) 
            wind speed at top of canopy. U_h = u_star/beta if not set
        beta : float, default=0.3
            mass flux through the canopy (u_star/U_h)
        C : float, default=0.25
            drag coefficient of individual canopy elements
        res : int
            number of points at which to resolve the flow, including boundaries
        tspan : [float, float] or iterable of floats, optional
            [tstart, tend] or iterable of times at which flow is specified
            if None and u_star, U_h, and/or beta are iterable, dt=1 will be used.
        periodic_dim : bool or tuple of bool, default=False
            whether the generated flow is periodic in each spatial dimension
            (governs interpolation at the domain edges; independent of the agent
            boundary conditions).

        See Also
        --------
        set_brinkman_flow
        set_two_layer_channel_flow

        Notes
        -----
        In addition to self.flow, this will set self.h_p = h

        References
        ----------
        .. [4] J.J. Finnigan and S.E. Belcher, (2004). "Flow over a hill covered 
            with a plant canopy," Quarterly Journal of the Royal Meteorological 
            Society, 130(596), 1-29.

        '''
        self._refuse_once_tiled('load a fluid')
        self._refuse_while_recording()

        def zero_nonfinite(value):
            """inf, -inf and nan -> zero, for scalars and arrays alike.

            A zero flow parameter means no wind (u_star == 0 or U_h == 0), so a
            ratio that divides by one is zero.
            """

            cleaned = np.where(np.isfinite(value), value, 0.0)
            # np.where gives a 0-d array for scalar input; [()] unwraps that
            #   back to a scalar and is a no-op for anything with a shape.
            return cleaned[()]

        ##### Parse parameters #####
        # Make sure that at least two of the three flow parameters have been specified
        none_num = 0
        if u_star is None:
            none_num +=1
        if U_h is None:
            none_num +=1
        if beta is None:
            none_num +=1
        assert none_num < 2, "At least two of u_star, U_h, and beta must be specified."
        # If tspan is given, check that a flow parameter varies.
        if tspan is not None and not (hasattr(u_star, '__iter__') or 
            hasattr(U_h, '__iter__') or hasattr(beta, '__iter__')):
            warnings.warn("tspan specified but parameters are constant: Flow will be constant in time.", UserWarning)
        assert tspan is None or (hasattr(tspan, '__iter__') and len(tspan) > 1), 'tspan format not recognized.'
        # Sanity checks for time varying flow
        iter_length = None # variable for time length
        if hasattr(u_star, '__iter__') or hasattr(U_h, '__iter__') or hasattr(beta, '__iter__'):
            # check that less than two are scalars, otherwise relation won't hold.
            # Also get the number of time points
            scal_num = 0
            if not hasattr(u_star, '__iter__') and u_star is not None:
                scal_num +=1
            elif u_star is not None:
                iter_length = len(u_star)
            if not hasattr(U_h, '__iter__') and U_h is not None:
                scal_num +=1
            elif iter_length is not None and U_h is not None:
                assert len(U_h) == iter_length, "u_star and U_h must be the same length"
            elif U_h is not None:
                iter_length = len(U_h)
            if not hasattr(beta, '__iter__') and beta is not None:
                scal_num +=1
            elif iter_length is not None and beta is not None:
                assert len(beta) == iter_length, "non-scalar flow parameters must be the same length"
            elif beta is not None:
                iter_length = len(beta)
            assert scal_num < 2, "Only one of u_star, U_h, and beta can be scalars for time varying flow"
            if tspan is not None and len(tspan) > 2:
                assert len(tspan) == iter_length, "tspan must be same length as time-varying parameters"
        elif tspan is not None:
            iter_length = len(tspan)
        # Convert flow parameters to numpy arrays to deal with inf/nan division
        if u_star is not None:
            u_star = np.array([u_star], dtype=np.float64).squeeze()
        if U_h is not None:
            U_h = np.array([U_h], dtype=np.float64).squeeze()
        if beta is not None:
            beta = np.array([beta], dtype=np.float64).squeeze()

        # Get domain height
        d_height = self.L[-1]
        # create zmesh
        zmesh = np.linspace(-h,d_height-h,res)

        # calculate adjustment length-scale of the canopy
        L_c = 1/(C*a)
        print("Adjustment length scale, L_c = {} m".format(L_c))
        print("h/L_c = {}. Model assumes h/L_c >> 1; verify that this is the case!!".format(h/L_c))

        # calculate canopy mixing length and print
        if beta is None:
            with np.errstate(divide='ignore', invalid='ignore'):
                # U_h==0 and/or u_star==0 implies no flow
                beta = zero_nonfinite(u_star/U_h)
        l = 2*beta**3*L_c
        print("Canopy mixing length, l = {} m".format(l))

        if u_star is not None:
            if U_h is not None:
                # np.all: time-varying parameters give one comparison per time.
                assert np.all(np.isclose(U_h*beta, u_star)), "Flow not set: the relation u_star = U_h*beta must be satisfied, and for time-varying parameters it must hold at every time point."
            else:
                # calculate mean wind speed at top of the canopy
                with np.errstate(divide='ignore', invalid='ignore'):
                    # beta==0 and/or u_star==0 implies no flow
                    U_h = zero_nonfinite(u_star/beta)
                print("Mean wind speed at canopy top, U_h = {} {}/s".format(U_h, self.units))
        else:
            assert U_h is not None, "Flow not set: One of u_star or U_h must be specified."
            u_star = U_h*beta
            #print("Canopy friction velocity, u_star = {}.".format(U_h*beta))

        # calculate constants needed above canopy
        kappa = 0.4 # von Karman's constant
        d = l/kappa

        # Both profile branches need these two ratios, and both divide by a
        #   parameter the caller is allowed to set to zero.
        with np.errstate(divide='ignore', invalid='ignore'):
            beta_l = zero_nonfinite(beta/l)
            kappa_beta = zero_nonfinite(kappa/beta)

        # calculate vertical wind profile at given resolution
        if iter_length is None:
            U_B = np.zeros_like(zmesh)
            U_B[zmesh<=0] = U_h*np.exp(beta_l*zmesh[zmesh<=0])
            with np.errstate(divide='ignore', invalid='ignore'):
                U_B[zmesh>0] = u_star/kappa*np.log(
                    (zmesh[zmesh>0]+d)/(d*np.exp(-kappa_beta)))
        else:
            U_B = np.zeros((iter_length,len(zmesh)))
            U_B[:,zmesh<=0] = np.tile(U_h,(len(zmesh[zmesh<=0]),1)).T*np.exp(
                            np.outer(beta_l,zmesh[zmesh<=0]))
            z_0_mat = np.tile(d*np.exp(-kappa_beta),(len(zmesh[zmesh>0]),1)).T
            U_B[:,zmesh>0] = np.tile(u_star/kappa,(len(zmesh[zmesh>0]),1)).T*np.log(
                            np.add.outer(d,zmesh[zmesh>0])/z_0_mat)
            # each row is a different time point, and z is across columns

        # The log profile above the canopy divides by the displacement height d,
        #   which is zero when the canopy mixing length is -- so beta == 0 (or a
        #   U_h of zero, which produces it) leaves the model with no roughness
        #   length and no defined profile.
        if not np.all(np.isfinite(U_B)):
            raise ValueError(
                "Canopy flow is undefined for these parameters: the wind "
                "profile came out non-finite. The usual cause is a canopy "
                "mixing length of zero (beta={}, l={}), which leaves the "
                "logarithmic profile above the canopy with no roughness length "
                "to scale against.".format(beta, l))

        # broadcast to flow
        if iter_length is None:
            # time independent
            if len(self.L) == 2:
                # 2D
                flow_points, flow_times = self._get_flow_variables((res,res))
                flow = np.broadcast_to(U_B,(res,res))
                self.flow = fluid.FluidData([flow, np.zeros_like(flow)],
                                            flow_points, flow_times,
                                            periodic_dim=periodic_dim)
            else:
                # 3D
                flow_points, flow_times = self._get_flow_variables((res,res,res))
                flow = np.broadcast_to(U_B,(res,res,res))
                self.flow = fluid.FluidData([flow, np.zeros_like(flow), np.zeros_like(flow)],
                                            flow_points, flow_times,
                                            periodic_dim=periodic_dim)
        else:
            # time dependent
            if tspan is None:
                tspan = 1
            if len(self.L) == 2:
                # 2D
                # broadcast from (t,y) -> (x,t,y)
                flow = np.broadcast_to(U_B, (res, iter_length, res))
                # transpose: (x,t,y) -> (t,x,y)
                flow = np.transpose(flow, axes=(1, 0, 2))
                flow_points, flow_times = self._get_flow_variables(flow.shape,tspan)
                self.flow = fluid.FluidData([flow, np.zeros_like(flow)],
                                            flow_points, flow_times,
                                            periodic_dim=periodic_dim)
            else:
                # 3D
                # broadcast from (t,y) -> (x,y,t,z)
                flow = np.broadcast_to(U_B, (res, res, iter_length, res))
                # transpose: (x,y,t,z) -> (t,x,y,z)
                flow = np.transpose(flow, axes=(2,0,1,3))
                flow_points, flow_times = self._get_flow_variables(flow.shape,tspan)
                self.flow = fluid.FluidData([flow, np.zeros_like(flow), np.zeros_like(flow)],
                                            flow_points, flow_times,
                                            periodic_dim=periodic_dim)


        # housekeeping
        self._reset_flow_variables()
        self.h_p = h



    def _get_flow_variables(self, fshape, tspan=None):
        '''Return the grid and time stamps for flow data of shape fshape.

        Parameters
        ----------
        fshape : tuple of int
            shape of one velocity component, ([t], x, y, [z])
        tspan : float, (float, float), or iterable of floats, optional
            None for time-invariant flow, whose fshape has no time axis.
            Otherwise the first axis of fshape is time, and tspan is dt (times
            from 0), (tstart, tend) (evenly spaced), or one time per time point.

        Returns
        -------
        flow_points : tuple of ndarray
            for each spatial axis, evenly spaced points from 0 to that axis's L
        flow_times : ndarray or None
        '''

        # Get points defining the spatial grid for flow data. flow_points[i] is
        #   the coordinate array for spatial axis i over domain length L[i] -- the
        #   convention the data loaders, interpolate_flow, get_vorticity, and
        #   plotting assume. Spatial axes are all of fshape for static flow, or
        #   all but the leading time axis when the flow is time-dependent.
        points = []
        if tspan is None:
            # no time-dependent flow
            spatial_shape = fshape
        else:
            # time-dependent flow: the first axis is time
            spatial_shape = fshape[1:]
            tlen = fshape[0]
        for dim, mesh_size in enumerate(spatial_shape):
            points.append(np.linspace(0, self.L[dim], mesh_size))
        flow_points = tuple(points)

        # set time
        if tspan is not None:
            if not hasattr(tspan, '__iter__'):
                # tspan is dt: tlen times from zero, counted by an integer
                #   range so that the count is exact.
                flow_times = tspan*np.arange(tlen)
            elif len(tspan) == 2:
                flow_times = np.linspace(tspan[0], tspan[1], tlen)
            else:
                assert len(tspan) == tlen
                flow_times = np.array(tspan)
        else:
            flow_times = None

        return flow_points, flow_times


    def _reset_flow_variables(self, incl_rho_mu_U=False):
        '''To be used when the fluid flow changes. Resets all the helper
        parameters and reports new domain.'''

        self.h_p = None
        self.plot_structs = []
        self.plot_structs_args = []
        self._reset_flow_deriv()
        if incl_rho_mu_U:
            self.mu = None
            self.rho = None
            self.U = None
        print("Fluid updated. Planktos domain size is now {}.".format(self.L))


    def _reset_flow_deriv(self):
        '''Reset properties that are derived from the flow velocity.'''

        self.mag_grad = None
        self.mag_grad_time = None


    #######################################################################
    #####                        FLUID READERS                        #####
    #######################################################################


    @_provenance.records_provenance('_fluid_provenance', describes='flow')
    def read_IB2d_fluid_data(self, path, dt, print_dump, d_start=None,
                             d_finish=None, INUM=None, periodic_time=None):
        '''Reads in vtk flow velocity data generated by IB2d and sets environment
        variables accordingly. Time will be shifted to start at t=0 regardless of
        d_start; give read_IB2d_mesh_data the same d_start so that a moving
        mesh starts at the same dump.

        Can read in vector data with filenames u.####.vtk or scalar data
        with filenames uX.####.vtk and uY.####.vtk. IB2d data is periodic in
        both directions, and is interpolated as such.

        IB2d is an Immersed Boundary (IB) code for solving fully coupled
        fluid-structure interaction models in Python and MATLAB. The code is 
        hosted at https://github.com/nickabattista/IB2d

        Parameters
        ----------
        path : str
            path to folder with vtk data
        dt : float
            dt in input2d
        print_dump : int
            print_dump in input2d
        d_start : int, optional
            number of first vtk dump to read in, or None (default) for the first
            dump on disk
        d_finish : int, optional
            number of last vtk dump to read in, or None (default) for the last
        INUM : int >= 2, True, or None (default)
            max number of splined intervals held at any one time; the number of
            time points held is 1+INUM, and INUM must be at least 2. None splines
            the entire dataset at once and cubically in time; True holds the
            entire dataset too but splines it linearly; an int streams a sliding
            window from storage and splines that linearly. Use an int only
            when the dataset will not fit in memory: streaming it is slower.
        periodic_time : True or float, optional
            for data covering one cycle of time-periodic flow, which then
            repeats indefinitely. A number is the period; True infers it from
            the data. A last dump repeating the first is dropped, and the field
            is interpolated from the last dump back to the first. Prints what
            it found.
        '''
        self._refuse_once_tiled('load a fluid')
        self._refuse_while_recording()


        self.flow = fluid.IB2dData(path, dt, print_dump, d_start, d_finish, INUM,
                                   periodic_time=periodic_time)
        self.L = self.flow.L
        self._reset_flow_variables()



    @_provenance.records_provenance('_fluid_provenance', describes='flow')
    def read_IBAMR3d_vtk_data(self, path, title='IBAMR_db_', d_start=0, 
                              d_finish=None, INUM=None, 
                              periodic_dim=(True, True, False), vel_conv=None,
                              periodic_time=None):
        '''Reads in one or more vtk Rectilinear Grid Vector files. If path
        refers to a single file, the resulting flow will be time invariant.
        Otherwise, this method will assume that files are named <title>###.vtk 
        where ### is the dump number, and that the mesh is the same in each vtk.
        Also, imported times will be translated backward so that the first time 
        loaded corresponds to a Planktos environment time of 0.0.

        Sets L to the fluid's domain and clears h_p, plot_structs and the
        cached speed gradient; swarms, time, the immersed mesh and the fluid
        properties are kept.

        Parameters
        ----------
        path : string
            path to vtk data, incl. file extension if a single file
        title : string, optional
            The name of each vtk before the dump number. Defaults to
            ``IBAMR_db_``.
        d_start : int, default=0
            vtk dump number to start with.
        d_finish : int, optional
            vtk dump number to end with. If None, end with last one.
        INUM : int >= 2, True, or None (default)
            max number of splined intervals held at any one time; the number of
            time points held is 1+INUM, and INUM must be at least 2. None splines
            the entire dataset at once and cubically in time; True holds the
            entire dataset too but splines it linearly; an int streams a sliding
            window from storage and splines that linearly. Use an int only
            when the dataset will not fit in memory: streaming it is slower.
        periodic_dim : bool or tuple of 3 bool, default=(True, True, False)
            True if that spatial dimension is periodic, otherwise False
        vel_conv : float, optional
            scalar to multiply the velocity by in order to convert units to 
            match the spatial grid units
        periodic_time : True or float, optional
            for data covering one cycle of time-periodic flow, which then
            repeats indefinitely. A number is the period; True infers it from
            the data. A last dump repeating the first is dropped, and the field
            is interpolated from the last dump back to the first. Prints what
            it found.
        '''
        self._refuse_once_tiled('load a fluid')
        self._refuse_while_recording()


        self.flow = fluid.VTK3dData(path, title, d_start, d_finish, INUM,
                                    periodic_dim, vel_conv,
                                    periodic_time=periodic_time)
        self.L = self.flow.L
        self._reset_flow_variables()



    @_provenance.records_provenance('_fluid_provenance', describes='flow')
    def read_openfoam_vtk_data(self, path, INUM=None,
                               periodic_dim=(False, False, False),
                               vel_conv=None, require_boundary=True,
                               periodic_time=None):
        '''Reads in fluid velocity data from an OpenFOAM VTK export, as written
        by ``foamToVTK``: a ``.vtm.series`` index naming one ``.vtm`` manifest
        per timestep, each naming an ``internal.vtu`` of volume data plus a
        ``.vtp`` per boundary patch. Imported times will be translated backward
        so that the first time loaded corresponds to a Planktos environment time
        of 0.0.

        OpenFOAM gives the velocity at cell centers, inset half a cell from the
        domain boundary, so the boundary patches are spliced onto the six faces
        of the interior to recover the full domain. The resulting grid is
        rectilinear but not uniform: the outermost interval in each direction is
        half-width.

        The mesh is read from the first dump and must be a complete
        tensor-product grid, or this raises; a ``snappyHexMesh`` refinement,
        for one, is not. Later dumps are reordered onto it, the second is
        checked against it cell by cell, and a changed cell count raises on any
        dump.

        Dumps the series index declares but which are not on disk are skipped
        with a warning. Without the index, the timeline is rebuilt from the
        ``.vtm`` manifests, then from the ``TimeValue`` in each
        ``internal.vtu``, then from unit time steps; each fallback warns and is
        recorded on the flow as ``dump_source`` and ``time_source``.

        Sets L to the fluid's domain and clears h_p, plot_structs and the
        cached speed gradient; swarms, time, the immersed mesh and the fluid
        properties are kept.

        Parameters
        ----------
        path : string
            path to the directory holding the ``.vtm.series`` index (typically
            the ``VTK`` directory foamToVTK writes), or to the index file itself
        INUM : int >= 2, True, or None (default)
            max number of splined intervals held at any one time; the number of
            time points held is 1+INUM, and INUM must be at least 2. None splines
            the entire dataset at once and cubically in time; True holds the
            entire dataset too but splines it linearly; an int streams a sliding
            window from storage and splines that linearly. Use an int only
            when the dataset will not fit in memory: streaming it is slower.
        periodic_dim : bool or tuple of 3 bool, default=(False, False, False)
            True if that spatial dimension is periodic, otherwise False
        vel_conv : float, optional
            scalar to multiply the velocity by in order to convert units to
            match the spatial grid units
        require_boundary : bool, default=True
            whether to require a boundary patch on each of the six domain faces.
            True raises when one is missing; False extrapolates the interior out
            to each uncovered face instead, with a warning, and still uses the
            patches that exist.
        periodic_time : True or float, optional
            for data covering one cycle of time-periodic flow, which then
            repeats indefinitely. A number is the period; True infers it from
            the data. A last dump repeating the first is dropped, and the field
            is interpolated from the last dump back to the first. Prints what
            it found.
        '''
        self._refuse_once_tiled('load a fluid')
        self._refuse_while_recording()


        self.flow = fluid.OpenFOAMData(path, INUM, periodic_dim, vel_conv,
                                       require_boundary,
                                       periodic_time=periodic_time)
        self.L = self.flow.L
        self._reset_flow_variables()



    @_provenance.records_provenance('_fluid_provenance', describes='flow')
    def read_vtkxml_fluid_data(self, path, INUM=None,
                               periodic_dim=(False, False, False),
                               vel_conv=None, vec_name=None,
                               time_from_name=None, dt=None, periodic_time=None):
        '''Reads in fluid velocity point data from VTK XML ImageData (``.vti``)
        or RectilinearGrid (``.vtr``) files, such as solver output resampled
        onto a Cartesian grid.

        Times come from a ParaView collection (``.pvd``) indexing the series if
        there is one; failing that, from the ``TimeValue`` in each file, then
        from the filenames through ``time_from_name``, and finally from unit
        time steps, with a warning. ``dt`` gives the interval between dumps
        directly instead. Times are translated so that the first dump
        corresponds to a Planktos environment time of 0.0. A single ``.vti``
        file gives time-invariant flow, for which INUM and dt are ignored.

        A grid one point thick in a dimension is read as 2D data on the others,
        with the velocity component along that dimension dropped. Dumps the
        collection declares but which are not on disk are skipped with a
        warning.

        Sets L to the fluid's domain and clears h_p, plot_structs and the
        cached speed gradient; swarms, time, the immersed mesh and the fluid
        properties are kept.

        Parameters
        ----------
        path : string
            a directory holding a ``.pvd`` collection or ``.vti``/``.vtr``
            files, the ``.pvd`` itself, or a single dump file
        INUM : int >= 2, True, or None (default)
            max number of splined intervals held at any one time; the number of
            time points held is 1+INUM, and INUM must be at least 2. None splines
            the entire dataset at once and cubically in time; True holds the
            entire dataset too but splines it linearly; an int streams a sliding
            window from storage and splines that linearly. Use an int only
            when the dataset will not fit in memory: streaming it is slower.
        periodic_dim : bool or tuple of 3 bool, default=(False, False, False)
            True if that spatial dimension is periodic, otherwise False
        vel_conv : float, optional
            scalar to multiply the velocity by in order to convert units to
            match the spatial grid units
        vec_name : string, optional
            name of the velocity point-data array. Defaults to the array each
            file declares as its active vectors.
        time_from_name : string, optional
            regular expression whose first group is a dump's time within its
            filename, such as ``r'_t([0-9.]+)[.]vti$'``. Used for dump files
            that have no collection and carry no ``TimeValue``.
        dt : float, optional
            interval between consecutive dumps. Each dump's time is ``dt`` times
            its position in the series, counting any dump a collection declares
            but which is absent. Times the files carry must agree with it.
        periodic_time : True or float, optional
            for data covering one cycle of time-periodic flow, which then
            repeats indefinitely. A number is the period; True infers it from
            the data. A last dump repeating the first is dropped, and the field
            is interpolated from the last dump back to the first. Prints what
            it found.
        '''
        self._refuse_once_tiled('load a fluid')
        self._refuse_while_recording()


        self.flow = fluid.VTKXMLData(path, INUM, periodic_dim, vel_conv,
                                     vec_name, time_from_name, dt,
                                     periodic_time=periodic_time)
        self.L = self.flow.L
        self._reset_flow_variables()



    @_provenance.records_provenance('_fluid_provenance', describes='flow')
    def read_comsol_vtu_data(self, filename, periodic_dim=(False, False, False),
                             res=101, linear_interp=False, vel_conv=None,
                             grid_conv=None, periodic_time=None):
        '''Reads fluid velocity data exported from COMSOL Multiphysics, in
        either of two formats, told apart by the file's contents:

        - **VTK XML (.vtu)**, holding the velocity at every time point on the
          FEM mesh, which is regridded onto a regular grid with res points in
          each dimension (see :class:`~planktos.fluid.ComsolVTUData`). Times are
          shifted so that the first is at a Planktos environment time of 0.0.
        - **COMSOL's text grid export**, which COMSOL may also name .vtu,
          holding the velocity at one time on a regular grid, which is read as
          it is (see :class:`~planktos.fluid.ComsolGridData`). If its points
          are cell centers, call :meth:`center_cell_regrid` next.

        The whole export is held in memory. Sets L to the fluid's domain and
        clears h_p, plot_structs and the cached speed gradient; swarms, time,
        the immersed mesh and the fluid properties are kept.

        Parameters
        ----------
        filename : string
            filename of data to read, incl. file extension
        periodic_dim : bool or tuple of 3 bool, default=(False, False, False)
            True if that spatial dimension is periodic, otherwise False
        res : int, default=101
            number of points at which to resolve the flow in each dimension;
            VTK XML only
        linear_interp : bool, default=False
            whether to interpolate in time linearly (True) or with a cubic
            spline (False); VTK XML only
        vel_conv : float, optional
            scalar to multiply the velocity by in order to convert units
        grid_conv : float, optional
            scalar to multiply the grid by in order to convert units; text grid
            only
        periodic_time : True or float, optional
            for data covering one cycle of time-periodic flow, which then
            repeats indefinitely. A number is the period; True infers it from
            the data. A last dump repeating the first is dropped, and the field
            is interpolated from the last dump back to the first. VTK XML only;
            prints what it found.

        Raises
        ------
        FileNotFoundError
            if filename is not a file
        ValueError
            if grid_conv is given for a VTK XML file, or periodic_time for a
            text grid
        '''
        self._refuse_once_tiled('load a fluid')
        self._refuse_while_recording()

        if not Path(filename).is_file():
            raise FileNotFoundError("File {} not found!".format(str(filename)))
        # COMSOL's text exports open with '%' header lines; a VTK XML file
        #   opens with '<'.
        with open(filename, 'rb') as f:
            text_grid = f.read(256).lstrip().startswith(b'%')

        if text_grid:
            if periodic_time is not None and periodic_time is not False:
                raise ValueError('a COMSOL text grid export holds one time, so '
                                 'it cannot be periodic in time.')
            self.flow = fluid.ComsolGridData(filename, periodic_dim, vel_conv,
                                             grid_conv)
        else:
            if grid_conv is not None:
                raise ValueError('grid_conv applies to COMSOL text grid exports '
                                 'only, and {} is not one.'.format(filename))
            self.flow = fluid.ComsolVTUData(filename, periodic_dim, res,
                                            linear_interp, vel_conv,
                                            periodic_time=periodic_time)
        self.L = self.flow.L
        self._reset_flow_variables()



    @_provenance.records_provenance('_netcdf_provenance')
    def load_NetCDF(self, filename):
        '''Load a NetCDF file into the netcdf attribute of the Environment. 
        Does not automatically read in any data.

        Because NetCDF files can contain multiple data sets with different 
        dimension names and associated metadata, and because it may be desirable 
        to explore the data set first and/or load only a subset of the data, 
        this method just loads the Dataset into the Environment object.
        See the documentation/tutorial for netCDF4 on ways to read the metadata
        for the loaded Dataset. See read_NetCDF_flow for reading in data from a 
        loaded NetCDF dataset.

        Note: dynamic loading of fluid data is not currently supported for 
        NetCDF format.

        Parameters
        ----------
        filename : string
            path and filename of the NetCDF file, including extension

        See Also
        --------
        read_NetCDF_flow : read in data from a loaded NetCDF dataset
        '''
        path = Path(filename)
        if not path.is_file(): 
            raise FileNotFoundError("File {} not found!".format(str(filename)))

        self.netcdf = _dataio.load_netcdf(filename)



    @_provenance.records_provenance('_fluid_provenance',
                                preceded_by='_netcdf_provenance',
                                describes='flow')
    def read_NetCDF_flow(self, flow_x, flow_y=None, flow_z=None, vec_idx=None, 
                         dim_reorder=None, x_name=None, y_name=None, z_name=None, 
                         time_name=None, conv_time=False, periodic_time=None):
        '''Read NetCDF fluid data into the environment. Must first have loaded a 
        NetCDF dataset with load_NetCDF.

        Note: dynamic loading of fluid data is not currently supported for 
        NetCDF format.

        The default expectation is that the x, y, and z components of the fluid 
        velocity data are specified in separate Variables. If that is not the 
        case, then the index of the Variable dimension which specifies the 
        component of the vector must be supplied in the parameter vec_idx 
        (base 0). It will be assumed that the ordering in this Dimension is x, 
        y, then z components.

        This method assumes that mesh point values in the x, y, and z directions 
        are given by Variables which have the same name as the Dimensions of the 
        fluid flow Variables. If so, the method will automatically find and load 
        them. Otherwise, strings must be specified for x_name, y_name, and 
        z_name giving the Variable names. The same goes for the time mesh data.

        Times are taken as stored in the time variable, not translated to start
        at 0.0. Set conv_time to convert datetime values to numbers (see Notes).

        If the x coordinate variable has a units attribute, it becomes the
        environment's units.

        Parameters
        ----------
        flow_x : string
            Variable name (or path, if the variable is inside group) to the 
            fluid velocity data for the x-direction, or for all directions.
        flow_y : string, optional
            Variable name (or path, if the variable is inside group) to the 
            fluid velocity data for the y-direction. If all directions are in 
            the same variable, this does not need to be supplied, but vec_idx 
            must be supplied instead.
        flow_z : string, optional
            Similar to flow_y.
        vec_idx : int, optional
            Index of the variable dimension along which the different components 
            of the velocity are given. Leave as None if the components are given 
            in separate variables.
        dim_reorder : tuple or list of ints, optional
            Fluid velocity data is stored within this class in the dimensional 
            ordering ([time], x, y, [z]). If this matches the NetCDF ordering, 
            then no adjustment is necessary. Otherwise, this must be specified 
            as a tuple or list which contains a permutation of [0,1,..,N-1] 
            where N is the number of spatial-temporal dimensions and the numbers 
            correspond to where each dimension of the NetCDF variable should go
            in the Planktos ordering, e.g. [0, 2, 1] for a variable stored as
            (time, y, x). If the NetCDF variable has a dimension
            specifying the component of the fluid velocity, ignore it and do not
            include it in the permutation list.
        x_name : string, optional
            Variable name (or path, if the variable is inside a group) for the 
            coordinate variable corresponding with the x spatial direction. Only 
            necessary if different from the NetCDF Dimension name.
        y_name : string, optional
            Similar to x_name.
        z_name : string, optional
            Similar to x_name.
        time_name : string, optional
            Variable name (or path, if the variable is inside a group) for the 
            coordinate variable corresponding with the time dimension. Only 
            necessary if different from the NetCDF Dimension name.
        conv_time : bool, default=False
            If the time variable is not numerical, set this to True in order to 
            convert from a time format relative to a fixed date using a certain 
            calendar to floating point numerical values. In this case, it will 
            be expected that the time variable is a sequence of datetime 
            objects, so conversion of this variable from a string to the python 
            datetime object may be required first.
            Uses the date2num function provided by cftime. See Notes below for 
            expected formatting in this case.
        periodic_time : True or float, optional
            for data covering one cycle of time-periodic flow, which then
            repeats indefinitely. A number is the period; True infers it from
            the data. A last dump repeating the first is dropped, and the field
            is interpolated from the last dump back to the first. Prints what
            it found.

        See Also
        --------
        load_NetCDF : Load a NetCDF file into the netcdf Environment attribute.

        Notes
        -----
        In order for the date2num conversion to work, units and a calendar must 
        be specified in the coordinate variable for time. Specifically, the 
        attribute of the time variable named "units" must be a string of the 
        form "<time units> since <reference time>". <time units> can be days, 
        hours, minutes, seconds, milliseconds or microseconds. <reference time> 
        is the time origin. months since is allowed only for the 360_day calendar 
        and common_years since is allowed only for the 365_day calendar. The 
        attribute of the time variable named "calendar" must be a string 
        descrbing the calendar to be used in the time calculations. All values 
        in the CF metadata convention are supported. Valid calendars ‘standard’, 
        ‘gregorian’, ‘proleptic_gregorian’ ‘noleap’, ‘365_day’, ‘360_day’, 
        ‘julian’, ‘all_leap’, ‘366_day’. Default is None which means the 
        calendar associated with the first input datetime instance will be used.
        '''
        self._refuse_once_tiled('load a fluid')
        self._refuse_while_recording()

        
        if flow_y is None:
            assert vec_idx is not None, "vec_idx must be specified if there is only one fluid variable"

        # Get the flow data, permuting the axes as necessary. dim_reorder[i] is
        #   where NetCDF axis i goes; np.transpose takes, for each output
        #   axis, the input axis that lands there, which is the inverse.
        if dim_reorder is not None:
            axes = np.argsort(dim_reorder)
        flow = []
        if vec_idx is None:
            if dim_reorder is None:
                flow.append(self.netcdf[flow_x][:])
                flow.append(self.netcdf[flow_y][:])
                if flow_z is not None:
                    flow.append(self.netcdf[flow_z][:])
            else:
                flow.append(np.transpose(self.netcdf[flow_x][:], axes))
                flow.append(np.transpose(self.netcdf[flow_y][:], axes))
                if flow_z is not None:
                    flow.append(np.transpose(self.netcdf[flow_z][:], axes))
        else:
            dim = self.netcdf[flow_x].shape[vec_idx]
            full_flow = np.moveaxis(self.netcdf[flow_x][:], vec_idx, 0)
            if dim_reorder is None:
                for d in range(dim):
                    flow.append(full_flow[d,...])
            else:
                for d in range(dim):
                    flow.append(np.transpose(full_flow[d,...], axes))

        # Detect time dependence and spatial dimension
        ts_dim = len(flow[0].shape)
        if vec_idx is None:
            if flow_z is None:
                time_dep = ts_dim == 3
            else:
                time_dep = ts_dim == 4
        else:
            time_dep = dim != ts_dim
        if time_dep:
            s_dim = ts_dim-1
        else:
            s_dim = ts_dim

        # Get dimension ordering inside NetCDF
        if vec_idx is None and dim_reorder is None:
            dim_order = np.arange(ts_dim)
        elif dim_reorder is None:
            dim_order = np.arange(ts_dim)
            dim_order[vec_idx:] += 1
        else:
            if vec_idx is None:
                dim_idx_reorder = dim_reorder
            else:
                dim_idx_reorder = list(dim_reorder)
                dim_idx_reorder.insert(vec_idx, 99)
            dim_order = []
            for d in range(len(dim_reorder)):
                for idx, val in enumerate(dim_idx_reorder):
                    if d == val:
                        dim_order.append(idx)
                        break

        # Get spatial mesh data
        if time_dep:
            t = 1
        else:
            t = 0
        if x_name is None:
            x_name = self.netcdf[flow_x].dimensions[dim_order[0+t]]
        flow_points_x = self.netcdf[x_name][:]
        try:
            s_units = self.netcdf[x_name].units
        except AttributeError:
            s_units = None
        if y_name is None:
            y_name = self.netcdf[flow_x].dimensions[dim_order[1+t]]
        flow_points_y = self.netcdf[y_name][:]
        if s_dim > 2:
            if z_name is None:
                z_name = self.netcdf[flow_x].dimensions[dim_order[2+t]]
            flow_points_z = self.netcdf[z_name][:]

        # Get time data, converting if necessary
        if time_dep:
            if time_name is None:
                time_name = self.netcdf[flow_x].dimensions[dim_order[0]]
            if conv_time:
                flow_times = date2num(self.netcdf[time_name][:], 
                                      units=self.netcdf[time_name].units, 
                                      calendar=self.netcdf[time_name].calendar)
            else:
                flow_times = self.netcdf[time_name][:]
        else:
            flow_times = None
        
        # Reset LLC to origin
        if s_dim == 2:
            flow_points = (flow_points_x-flow_points_x[0],
                           flow_points_y-flow_points_y[0])
        else:
            flow_points = (flow_points_x-flow_points_x[0],
                           flow_points_y-flow_points_y[0],
                           flow_points_z-flow_points_z[0])
        if s_dim == 2:
            fluid_domain_LLC = (flow_points_x[0], flow_points_y[0])
        else:
            fluid_domain_LLC = (flow_points_x[0], flow_points_y[0], flow_points_z[0])
        # Assigned before anything else on the Environment changes, since
        #   assigning the flow can refuse it (see the flow setter).
        self.flow = fluid.FluidData(flow, flow_points, flow_times, INUM=None,
                                    periodic_dim=False,
                                    fluid_domain_LLC=fluid_domain_LLC,
                                    periodic_time=periodic_time)
        if s_units is not None:
            self.units = s_units
        self.L = [flow_points[dim][-1] for dim in range(s_dim)]
        self._reset_flow_variables()



    @_provenance.note_modifier('_fluid_provenance')
    def center_cell_regrid(self, periodic_dim=(False, False, False)):
        '''Extend fluid data given at cell centers out to the domain boundary.

        Data exported at cell centers stops half a cell short of each face, so
        the loaded domain is one cell narrower in each direction than the
        simulation's. This adds a grid plane half a cell out at both ends of
        every axis and extends the field to it -- linearly, or across the wrap
        on a periodic axis. The grid's lower-left corner stays at the origin,
        ``flow.fluid_domain_LLC`` moves out by the half cell, and L becomes the
        extended domain.

        Call it before loading an immersed mesh, which is placed using the
        fluid's lower-left corner.

        Parameters
        ----------
        periodic_dim : bool or sequence of bool, default=(False, False, False)
            whether each spatial axis is periodic, or every axis; entries past
            the fluid's dimension are ignored. This also becomes the fluid's
            periodic_dim.

        Raises
        ------
        ValueError
            if no fluid is loaded, an immersed mesh is loaded, or the fluid is
            dynamically loaded, so that only a window of it is in memory
        '''
        self._refuse_once_tiled('change the fluid')
        self._refuse_while_recording()
        flow = self.flow
        if flow is None:
            raise ValueError('no fluid is loaded.')
        if self.ibmesh is not None:
            raise ValueError(
                'an immersed mesh is loaded, and it was placed using the '
                "fluid's lower-left corner, which this would move. Call "
                'center_cell_regrid before loading the mesh.')
        if flow.is_windowed:
            raise ValueError(
                'this fluid is dynamically loaded, so only a window of it is '
                'in memory to regrid.')

        ndim = len(flow.flow_points)
        if isinstance(periodic_dim, (bool, np.bool_)):
            periodic_dim = (bool(periodic_dim),)*ndim
        else:
            periodic_dim = tuple(bool(p) for p in periodic_dim)[:ndim]
        data, points = fluid._center_cell_regrid(
            flow.get_raw_loaded_data(), flow.flow_points,
            periodic_dim=list(periodic_dim))
        # The regridded points start half a cell below the old origin; moving
        #   them back to the origin moves the recorded corner out instead.
        old_LLC = (flow.fluid_domain_LLC if flow.fluid_domain_LLC is not None
                   else (0.0,)*ndim)
        LLC = tuple(o + p[0] for o, p in zip(old_LLC, points))
        # A resident time-varying fluid keeps its interpolation in time: cubic
        #   under INUM=None, linear under any other INUM.
        if flow.flow_times is None or flow.INUM is None:
            INUM = None
        else:
            INUM = True
        regridded = fluid.FluidData(data, tuple(p - p[0] for p in points),
                                    flow.flow_times, INUM=INUM,
                                    periodic_dim=periodic_dim,
                                    fluid_domain_LLC=LLC,
                                    periodic_time=flow.period)
        regridded._flat = flow._flat
        self.flow = regridded
        self.L = [p[-1] for p in regridded.flow_points]
        self._reset_flow_variables()


    #######################################################################
    #####                        MESH READERS                         #####
    #####       NOTE: ibmesh must be converted to np.float64!         #####
    #######################################################################


    @_provenance.records_provenance('_ibmesh_provenance', order_against='flow',
                                    describes='ibmesh')
    def read_stl_mesh_data(self, filename, unit_conv=None):
        '''Reads in 3D mesh data from an ascii or binary stl file. Must have
        the numpy-stl library installed. It is assumed that the coordinate
        system of the stl mesh matches the coordinate system of the flow field.
        With a fluid already loaded, the mesh is translated by the offset its
        loader applied (``flow.fluid_domain_LLC``); loaded before the fluid, it
        is not, and shift_ibmesh_to_match_LLC applies that offset afterwards.

        With a 2D fluid loaded, the mesh must be a 2D shape extruded straight
        along the out-of-plane axis, as the geometry of a 2D simulation usually
        is. That axis is z, or, for a 2D fluid read from a 3D grid one point
        thick in some other axis, that axis. The mesh is replaced by the 2D
        shape; any other mesh raises ValueError. A mesh loaded before any fluid
        stays 3D until a 2D fluid is assigned, which does the same.

        Avoid mesh structures that intersect with a periodic boundary; behavior
        related to this is not implemented.

        Parameters
        ----------
        filename : string
            filename of data to read, incl. file extension
        unit_conv : float, optional
            scalar to multiply the mesh by in order to convert units
        '''

        self._refuse_once_tiled('change the immersed mesh')

        path = Path(filename)
        if not path.is_file():
            raise FileNotFoundError("File {} not found!".format(filename))

        ibmesh, max_meshpt_dist = _dataio.read_stl_mesh(filename, unit_conv)
        ibmesh = ibmesh.astype(np.float64)

        if self.flow is not None:
            fitted = self._fit_ibmesh(ibmesh, self.flow)
            if fitted is not ibmesh:
                ibmesh = fitted
                max_meshpt_dist = _geom.max_edge_length(ibmesh)
            # shift coordinates to match any shift that happened in flow data
            if self.flow.fluid_domain_LLC is not None:
                for ii in range(ibmesh.shape[-1]):
                    ibmesh[..., ii] -= self.flow.fluid_domain_LLC[ii]

        self.ibmesh = ibmesh
        self.max_meshpt_dist = max_meshpt_dist
        self.ibmesh_times = None
        self.ibmesh_period = None



    @_provenance.records_provenance('_ibmesh_provenance', order_against='flow',
                                    describes='ibmesh')
    def read_IB2d_mesh_data(self, path, dt=None, print_dump=None, d_start=0, d_finish=None, 
                                brk_idx_list=(), add_idx_list=None, periodic=False, 
                                method='adjacent', res_factor=0.501, res=None,
                                periodic_time=None):
        '''Reads in IB2d folder with vtk mesh data for moving immersed 
        boundaries or either a .vertex file or a single .vtk for a static mesh.

        In the case of a moving immersed boundary, this method assumes filenames 
        are of the format lagsPts.####.vtk and that they contain unstructured 
        grid data (3d with z-direction unused). Adjacent vertex points will be 
        associated by mesh line segments unless excluded in brk_idx_list. 
        Additional segments can be added between vertex points using add_idx_list.

        In the case of a static immersed boundary, different methods can be used 
        to associated vertex pairs as mesh elements. See the options for method 
        below.

        In all cases, avoid mesh structures that intersect with a periodic
        boundary; behavior related to this is not implemented. The mesh is 2D,
        so a 3D fluid already loaded raises ValueError.

        Parameters
        ----------
        path : str
            path to directory with vtk data if importing a moving immersed boundary;
            otherwise, in the case of a static mesh, a single vtk or vertex file 
            to load (including file extension).

        Parameters for moving immersed boundaries
        -----------------------------------------
        dt : float
            dt in input2d; required for a moving mesh
        print_dump : int
            print_dump in input2d; required for a moving mesh
        d_start : int, default=0
            number of first vtk dump to read in. Mesh times start at 0.0 at this
            dump, so give read_IB2d_fluid_data the same d_start.
        d_finish : int, optional
            number of last vtk dump to read in, or None to read to end
        brk_idx_list : iterable of int, optional
            When loading lagsPts files, the default assumption is that each 
            vertex point is connected to the next one via a line segment. If 
            this should not be done in some locations, list the indices of the 
            vertices that are not connected with their successor vertex using 
            the MATLAB convention (indexing starts at 1) or equivalently, list 
            the indices of the vertices that are not connected with their 
            predecessor using Python convention (indexing starts at 0).
        add_idx_list : iterable of 2-tuple of int, optional
            If additional line segments should be added between non-successive
            vertices, list index pairs of the vertices that should be connected
            using the MATLAB convention that indexing starts at 1. An index
            outside 1 to the number of vertices raises ValueError.
        periodic : bool (default: False)
            Whether or not the last vertex point should be considered adjacent 
            to the first.
        periodic_time : True or float, optional
            for a moving mesh covering one cycle of periodic motion, which then
            repeats indefinitely. A number is the period; True infers it from
            the data. A last dump repeating the first is dropped, and the mesh
            is interpolated from the last dump back to the first. Prints what
            it found. A fluid that also repeats must have the same period.

        Parameters for static immersed boundaries
        -----------------------------------------
        method : {'adjacent', 'proximity','hull'} as str, default='adjacent'
            method for associating vertex pairs as individual mesh elements. 
            - 'adjacent' (default): the same method will be used as for moving 
            immersed boundaries. brk_idx_list and add_idx_list can be set to 
            refine the resulting mesh. 
            - 'proximity': any vertices closer than res_factor (default is half 
            + a bit for numerical stability) times the Eulerian mesh resolution 
            are connected linearly. This method gets the Eulerian mesh 
            resolution from the fluid velocity data, so the flow data must be 
            imported first. Alternatively, you can pass in the Eulerian mesh 
            resolution directly to the res parameter to get the mesh in absence 
            of any fluid velocity field. Calculate it from the IB2d input file 
            by taking the domain length and dividing by the number of Eulerian 
            grid points: Lx/Nx and Ly/Ny. The smaller of the two numbers should 
            be used.
            - 'hull': applies ConvexHull triangulation to get the mesh elements. 
            This uses Qhull through Scipy under the hood http://www.qhull.org/.
        res_factor : float, default=0.501
            this times the Eulerian mesh resolution is the radius that will be
            used in the 'proximity' method
        res : float, optional
            use in order to pass the Eulerian mesh resolution in directly, 
            instead of calculating it from a loaded fluid velocity field, in the 
            case of the 'proximity' method
        '''

        self._refuse_once_tiled('change the immersed mesh')
        cyclic = periodic_time is not None and periodic_time is not False

        # Every mesh this reads is 2D.
        if self.flow is not None and self.flow.ndim != 2:
            raise ValueError(
                "A {}D fluid is incompatible with a 2D immersed boundary "
                "mesh.".format(self.flow.ndim))

        path = Path(path)

        def _read_single_file(path_obj):
            filename = str(path_obj)
            if filename.strip()[-4:] == '.vtk':
                points, bounds = _dataio.read_vtk_Unstructured_Grid_Points(filename)
                points = points[:,:2] # remove z-direction
            elif filename.strip()[-7:] == '.vertex':
                points = _dataio.read_IB2d_vertices(filename)
            else:
                raise RuntimeError("File extension for {} not recognized.".format(filename))
            return points

        def _shift_to_fluid_frame(pts):
            '''Translate pts by the offset the fluid's loader applied
            (fluid_domain_LLC), if a fluid is loaded. Mesh files are in the
            fluid's original frame. Every branch below goes through this.'''
            if self.flow is not None and self.flow.fluid_domain_LLC is not None:
                for ii in range(2):
                    pts[:,ii] -= self.flow.fluid_domain_LLC[ii]
            return pts

        def _added_pairs(n_vertices):
            '''add_idx_list as 0-based index pairs, checked against the number
            of vertices.'''
            if add_idx_list is None:
                return []
            pairs = []
            for pair in add_idx_list:
                if len(pair) != 2 or not all(1 <= idx <= n_vertices
                                             for idx in pair):
                    raise ValueError(
                        "add_idx_list entry {} must be a pair of vertex "
                        "indices from 1 to {} (indexing starts at 1, as for "
                        "brk_idx_list).".format(pair, n_vertices))
                pairs.append((pair[0]-1, pair[1]-1))
            return pairs

        ####### Moving immersed boundary data #######
        if path.is_dir(): 
            #infer d_finish
            file_names = [x.name for x in path.iterdir() if x.is_file()]
            if 'lagsPts.' in [x[:8] for x in file_names]:
                u_nums = sorted([int(f[8:12]) for f in file_names if f[:8] == 'lagsPts.'])
                if d_finish is None:
                    d_finish = u_nums[-1]
            else:
                raise FileNotFoundError(f"Could not find lagsPts.####.vtk files in {str(path)}.")
            
            mesh_list = []

            print('Reading vtk mesh data...')

            for n in range(d_start, d_finish+1):
                # Points to desired data viz_IB2d data file
                if n < 10:
                    numSim = '000'+str(n)
                elif n < 100:
                    numSim = '00'+str(n)
                elif n < 1000:
                    numSim = '0'+str(n)
                else:
                    numSim = str(n)

                filename = path / ('lagsPts.' + str(numSim) + '.vtk')
                points, bounds = _dataio.read_vtk_Unstructured_Grid_Points(filename)
                # trim z-direction, match the fluid's frame, and store
                mesh_list.append(_shift_to_fluid_frame(points[:,:2]))

            ### Convert to T x N x 2 x 2 array of mesh elements

            ibmesh = []
            added = _added_pairs(len(mesh_list[0]))

            for t in range(len(mesh_list)):
                ibmesh.append([])
                for n in range(len(mesh_list[0])-1):
                    if n+1 not in brk_idx_list:
                        ibmesh[t].append([mesh_list[t][n,:],mesh_list[t][n+1,:]])
                if periodic:
                    ibmesh[t].append([mesh_list[t][-1,:],mesh_list[t][0,:]])
                for i0, i1 in added:
                    ibmesh[t].append([mesh_list[t][i0,:],mesh_list[t][i1,:]])

            print('Done! Visually check structure with plot_envir().')

            ### Save data
            if d_start != d_finish:
                ibmesh = np.array(ibmesh, dtype=np.float64)
                ibmesh_times = np.arange(d_start,d_finish+1,dtype=np.float64)*print_dump*dt
                # shift time so that ibmesh starts at t=0
                ibmesh_times -= ibmesh_times[0]
                # Settled before anything is stored, so that a refusal leaves
                #   the Environment as it was.
                period = None
                if cyclic:
                    period, closed = fluid._resolve_cycle(
                        ibmesh_times, lambda i: [ibmesh[i]], periodic_time,
                        'immersed mesh', len(ibmesh_times))
                    if closed:
                        ibmesh = ibmesh[:-1]
                        ibmesh_times = ibmesh_times[:-1]
                if self.flow is not None and self.flow.flow_times is not None:
                    self._check_time_periods(self.flow.period, period)
                self.ibmesh = ibmesh
                self.ibmesh_times = ibmesh_times
                self.ibmesh_period = period
                # A moving mesh's element lengths change, so it has no maximum.
                self.max_meshpt_dist = None
            else:
                if cyclic:
                    raise ValueError('a single mesh dump is static, so it '
                                     'cannot be periodic in time.')
                self.ibmesh = np.array(ibmesh[0], dtype=np.float64) # squash t dimension
                self.ibmesh_times = None
                self.ibmesh_period = None
                self.max_meshpt_dist = _geom.max_edge_length(self.ibmesh)

        
        ####### Static immersed boundary data #######
        elif path.is_file():
            if cyclic:
                raise ValueError('a static mesh cannot be periodic in time.')
            ### adjacent method
            if method == 'adjacent':
                print('Reading vertex data and meshing...')
                vertices = _shift_to_fluid_frame(_read_single_file(path))
                ibmesh = []
                for n in range(vertices.shape[0]-1):
                    if n+1 not in brk_idx_list:
                        ibmesh.append([vertices[n,:],vertices[n+1,:]])
                for i0, i1 in _added_pairs(vertices.shape[0]):
                    ibmesh.append([vertices[i0,:],vertices[i1,:]])
                self.ibmesh = np.array(ibmesh, dtype=np.float64)
                print('Done! Visually check structure with plot_envir().')
            
            ### proximity method
            elif method == 'proximity':
                if res is None:
                    assert self.flow is not None, "Must import flow data first!"
                    dists = np.concatenate([self.flow.flow_points[ii][2:-1]
                                            -self.flow.flow_points[ii][1:-2]
                                            for ii in range(2)])
                    Eulerian_res = dists.min()
                else:
                    Eulerian_res = res

                vertices = _shift_to_fluid_frame(_read_single_file(path))
                print("Processing vertex file for pair-wise connections within {}.".format(
                    res_factor*Eulerian_res))
                dist_mat_test = distance.pdist(vertices)<=res_factor*Eulerian_res
                idx = np.array(list(combinations(range(vertices.shape[0]),2)))
                self.ibmesh = np.array([vertices[idx[dist_mat_test,0],:],
                                        vertices[idx[dist_mat_test,1],:]], 
                                        dtype=np.float64)
                self.ibmesh = np.transpose(self.ibmesh,(1,0,2))
                print("Done! Visually check structure with plot_envir().")
                
            ### Convex hull method
            elif method == 'hull':
                vertices = _shift_to_fluid_frame(_read_single_file(path))
                hull = ConvexHull(vertices)
                self.ibmesh = np.array(vertices[hull.simplices], dtype=np.float64)

            ### Catch unknown methods
            else:
                raise RuntimeError(f"method {method} not found!")
            
            # Set maximum distance between mesh points.
            self.max_meshpt_dist = np.linalg.norm(self.ibmesh[:,0,:]
                                                  -self.ibmesh[:,1,:],axis=1).max()
            self.ibmesh_times = None
            self.ibmesh_period = None
        
        
        ####### Neither a directory nor a filename #######
        else:
            raise FileNotFoundError(f"Path {str(path)} not found!")



    @_provenance.note_modifier('_ibmesh_provenance')
    def add_vertices_to_static_2D_ibmesh(self):
        '''Methods for auto-connecting mesh vertices into line segments may
        result in line segments that cross each other away from vertex points.
        This will cause undesirable behavior including mesh crossing. This
        method adds a vertex point at any such intersection to avoid such
        problems.
        
        ONLY SUPPORTED FOR STATIC MESHES! It's impossible to propagate added 
        vertices in time, and this method should only be considered as a quick, 
        temporary patch. The real solution to this problem is removing all 
        extraneous mesh elements and/or using a different routine for connecting 
        vertices.
        '''

        self._refuse_once_tiled('change the immersed mesh')

        if self.ibmesh is None:
            print("No ibmesh found!")
            return
        elif self.ibmesh.shape[1] > 2:
            print("This method does not work for 3D problems!")
            return

        new_ibmesh = [seg for seg in self.ibmesh]

        # we will be altering the mesh as we go, so loop until we have considered
        #   all segments once.
        n = 0
        print("Breaking up intersecting mesh segments...")
        # go until there are no longer at least two segments to consider
        while n+1 < len(new_ibmesh):
            seg = new_ibmesh[n]
            forward_meshes = np.array(new_ibmesh[n+1:])
            # Find all mesh elements that have points within max_meshpt_dist*2
            pt_bool = np.linalg.norm(
                forward_meshes.reshape((forward_meshes.shape[0]*forward_meshes.shape[1],
                                        forward_meshes.shape[2]))-seg[0,:],
                axis=1)<self.max_meshpt_dist*2
            pt_bool = pt_bool.reshape((forward_meshes.shape[0],forward_meshes.shape[1]))
            close_mesh = forward_meshes[np.any(pt_bool,axis=1)]
            intersections = _geom.seg_intersect_2D(seg[0,:], seg[1,:], 
                close_mesh[:,0,:], close_mesh[:,1,:], get_all=True)
            if intersections is None:
                # Nothing to do; increment counter and continue
                n += 1
                continue
            else:
                # Use s_I to order the intersections and then go down the line,
                #   breaking segments into new segments.
                intersections = sorted(intersections, key=lambda x: x[1])
                new_seg_pieces = []
                new_int_pieces = []
                for intersection in intersections:
                    if len(new_seg_pieces) == 0:
                        # first one has P0 as an endpoint
                        new_seg_pieces.append(
                            np.array([seg[0,:],intersection[0]]))
                    else:
                        # each other has the second point of the previous segment
                        #   as an endpoint
                        new_seg_pieces.append(
                            np.array([new_seg_pieces[-1][1,:],intersection[0]]))
                    # now break up the segment that intersected seg
                    new_int_pieces.append(
                        np.array([intersection[2],intersection[0]]))
                    new_int_pieces.append(
                        np.array([intersection[0],intersection[3]]))
                    # and delete the original intersecting segment from the list
                    for ii, elem in enumerate(new_ibmesh[n+1:]):
                        if np.all(elem == np.array([intersection[2],intersection[3]]))\
                            or np.all(elem == np.array([intersection[3],intersection[2]])):
                            new_ibmesh.pop(ii+n+1)
                            break
                # add on the last segment which ends at the other endpoint
                new_seg_pieces.append(
                    np.array([new_seg_pieces[-1][1,:],seg[1,:]]))
                # remove the mesh piece we just examined and replace with the
                #   broken up ones
                new_ibmesh.pop(n)
                new_ibmesh[n:n] = new_seg_pieces
                # add the sliced up intersecting elements to the end
                new_ibmesh += new_int_pieces
                # increment counter by the number of seg pieces we added
                n += len(new_seg_pieces)
        # Done.

        # Get rid of length zero mesh elements, replace ibmesh with new_ibmesh
        new_ibmesh = np.array(new_ibmesh, dtype=np.float64)
        elem_lengths = np.linalg.norm(new_ibmesh[:,1,:]-new_ibmesh[:,0,:],axis=1)
        self.ibmesh = new_ibmesh[elem_lengths>0]



    @_provenance.records_provenance('_ibmesh_provenance', order_against='flow',
                                    describes='ibmesh')
    def read_3D_vertex_data_to_convex_hull(self, filename):
        '''Reads in static 3D vertex data from a vtk file or a vertex file and
        applies ConvexHull triangulation to get a complete, static boundary.
        This uses Qhull through Scipy under the hood http://www.qhull.org/.
        With a fluid already loaded, the hull is fitted and translated to it as
        read_stl_mesh_data describes.
        '''

        self._refuse_once_tiled('change the immersed mesh')

        path = Path(filename)
        if not path.is_file(): 
            raise FileNotFoundError("File {} not found!".format(filename))

        if filename.strip()[-4:] == '.vtk':
            points, bounds = _dataio.read_vtk_Unstructured_Grid_Points(filename)
        elif filename.strip()[-7:] == '.vertex':
            points = _dataio.read_IB2d_vertices(filename)
        else:
            raise RuntimeError("File extension for {} not recognized.".format(filename))

        hull = ConvexHull(points)
        ibmesh = points[hull.simplices].astype(np.float64)

        if self.flow is not None:
            # A 2D fluid takes the hull's cross-section, as for an stl mesh.
            ibmesh = self._fit_ibmesh(ibmesh, self.flow)
            # shift to match any shift that happened in flow data
            if self.flow.fluid_domain_LLC is not None:
                for ii in range(ibmesh.shape[-1]):
                    ibmesh[..., ii] -= self.flow.fluid_domain_LLC[ii]

        self.ibmesh = ibmesh
        self.max_meshpt_dist = _geom.max_edge_length(ibmesh)
        self.ibmesh_times = None
        self.ibmesh_period = None



    @_provenance.note_modifier('_ibmesh_provenance')
    def shift_ibmesh_to_match_LLC(self):
        '''Translate the ibmesh by the offset the fluid's loader applied.

        Fluid loaders move their data so that its lower-left corner is at the
        origin, recording the original corner as ``flow.fluid_domain_LLC``. A
        mesh loaded after the fluid is moved with it; call this after loading
        the fluid when the mesh was loaded first. Called on a mesh that was
        already moved, it moves it a second time. Works on static and moving
        meshes.

        Raises
        ------
        RuntimeError
            if no fluid or no mesh is loaded, or the fluid records no
            fluid_domain_LLC
        '''

        self._refuse_once_tiled('move the immersed mesh')
        if self.flow is None:
            raise RuntimeError("No fluid velocity field loaded.")
        if self.flow.fluid_domain_LLC is None:
            raise RuntimeError("The loaded fluid was not translated, so there "
                               "is no shift to match: it records no original "
                               "lower-left corner (fluid_domain_LLC).")
        if self.ibmesh is None:
            raise RuntimeError("No immersed boundary mesh loaded.")
        # The coordinate axis is the last one in every ibmesh layout -- (N,2,2),
        #   (N,3,3) and moving (T,N,2,2) -- hence the ellipsis.
        for ii in range(len(self.flow.fluid_domain_LLC)):
            self.ibmesh[...,ii] -= self.flow.fluid_domain_LLC[ii]
        # The mesh moved in place, so it is the same array object and the
        #   in-domain check's cache would still accept it.
        self._ibmesh_checked = None


    #######################################################################
    #####               DOMAIN AND BOUNDARY CONDITIONS                #####
    #######################################################################


    def tile_domain(self, x=1, y=1, z=None, tile_ibmesh=True):
        '''Repeat the domain a number of times along each axis.

        The fluid is extended periodically without copying its data: ``L``
        becomes the tiled length, while ``flow.flow_points``, ``flow.fshape``
        and every field the fluid returns stay one stored tile, and positions
        are wrapped onto that tile when the fluid is interpolated.

        Tile last: after loading the fluid and the mesh, before the run starts,
        and before creating swarms whose initial positions should span the
        tiled domain. Once tiled, loading or assigning a fluid or a mesh, or
        moving the mesh, raises ValueError. Tiling all ones does nothing.

        A tiled axis whose opposite edges differ draws a warning giving the
        jump at each seam. So does one not flagged periodic
        (``flow.periodic_dim``) along which the field varies, since the field
        is differenced one-sided at each seam there.

        Parameters
        ----------
        x : int, default=1
            number of tiles along x, counting the stored one
        y : int, default=1
            number of tiles along y, counting the stored one
        z : int, optional
            number of tiles along z, counting the stored one; 3D only
        tile_ibmesh : bool, default=True
            copy the immersed mesh into every tile. Copies are ordered with x
            slowest and the stored tile first, so element ``t*N + e`` is element
            ``e`` of copy ``t`` and ``ib_collision_idx % N`` is the stored
            element. Collision checks cost in proportion to the number of
            copies. Along each tiled axis the mesh must lie strictly inside the
            stored domain. False leaves the mesh as loaded.

        Raises
        ------
        ValueError
            for a count that is not an int >= 1, for z in 2D, if the domain is
            already tiled or the run has started (time_history is not empty),
            or if tile_ibmesh is True and the mesh touches or crosses the
            domain boundary along a tiled axis. Nothing is changed.
        RuntimeError
            while recording
        '''

        if z is not None and len(self.L) == 2:
            raise ValueError("z applies only to a 3D domain; this one is 2D.")
        counts = (x, y) if len(self.L) == 2 else (x, y, 1 if z is None else z)
        if any(int(k) != k or k < 1 for k in counts):
            raise ValueError("Tile counts must be integers of at least 1; got "
                             "{}.".format(tuple(counts)))
        counts = tuple(int(k) for k in counts)
        if all(k == 1 for k in counts):
            return

        self._refuse_while_recording()
        if self._tiling is not None:
            raise ValueError("The domain is already tiled {}; tile_domain can "
                             "be called only once.".format(self._tiling))
        if len(self.time_history) > 0:
            raise ValueError("Tile the domain before the run starts; this one "
                             "has taken {} steps. reset() rewinds it.".format(
                                 len(self.time_history)))

        # Everything that can refuse runs before anything is changed.
        mesh = self.ibmesh
        if tile_ibmesh and mesh is not None:
            mesh = _geom.tile_mesh(mesh, self.L, counts)
        if self.flow is not None:
            self._warn_on_tiling_seams(counts)

        # What a run archive records and restore() replays: the call, and the
        #   stored tile's L, which an analytic flow generator builds its grid
        #   over and the Environment is constructed with.
        self._tiling_record = dict(zip('xyz', counts),
                                   tile_ibmesh=bool(tile_ibmesh),
                                   tile_L=[float(v) for v in self.L])
        self._ibmesh = mesh
        # A new list: the loaders set self.L = self.flow.L, so an in-place
        #   edit would tile the fluid's own L.
        self.L = [L*k for L, k in zip(self.L, counts)]
        self._tiling = counts
        if self.flow is not None:
            self.flow._set_tiling(counts)
        self._reset_flow_deriv()
        print("Domain tiled {}. Planktos domain size is now {}.".format(
              counts, self.L))


    def _warn_on_tiling_seams(self, counts):
        '''Warn, naming the axes, where tiling makes the fluid jump at a seam
        or difference one-sided up to it, judged from the data held in memory.

        A tiled axis whose opposite edges differ jumps at each seam, and the
        largest jump is reported as a share of the largest velocity component.
        Along one not flagged periodic the field is also differenced one-sided
        at each seam, which is said wherever the field varies along that axis.
        '''

        tiled = [d for d, k in enumerate(counts) if k > 1]
        # Close rather than equal, since a solver writing both edges of a
        #   periodic grid may differ in the last bits.
        jump = {}
        varies = set()
        scale = 0.0
        for _, comps in self.flow.iter_resident_dumps():
            for c in comps:
                cmax = np.abs(c).max()
                scale = max(scale, cmax)
                tol = dict(rtol=1e-9, atol=1e-12*cmax)
                for d in tiled:
                    lo, hi = np.take(c, [0], axis=d), np.take(c, [-1], axis=d)
                    if not np.allclose(lo, hi, **tol):
                        jump[d] = max(jump.get(d, 0.0), np.abs(lo - hi).max())
                    if d not in varies and not np.allclose(c, lo, **tol):
                        varies.add(d)

        def named(axes, share):
            return ', '.join('{} ({:.2g}%)'.format('xyz'[d], 100*jump[d]/scale)
                             if share else 'xyz'[d] for d in axes)

        periodic = self.flow.periodic_dim
        flagged = [d for d in sorted(jump) if periodic[d]]
        unflagged = [d for d in sorted(jump) if not periodic[d]]
        # Edges that match on an unflagged axis still difference one-sided,
        #   which matters only where the field changes along the axis.
        one_sided = [d for d in tiled
                     if not periodic[d] and d not in jump and d in varies]
        if flagged:
            warnings.warn(
                "Tiling along {}, where the fluid is flagged periodic but its "
                "opposite edges differ, by up to the percentage shown of the "
                "largest velocity component: the tiled field jumps by that much "
                "at each seam there.".format(named(flagged, True)), UserWarning)
        if unflagged:
            warnings.warn(
                "Tiling along {}, where the fluid is not flagged periodic "
                "(periodic_dim) and its opposite edges differ, by up to the "
                "percentage shown of the largest velocity component: the tiled "
                "field jumps by that much at each seam there, and is "
                "differenced one-sided up to it.".format(named(unflagged, True)),
                UserWarning)
        if one_sided:
            warnings.warn(
                "Tiling along {}, where the fluid is not flagged periodic "
                "(periodic_dim): its opposite edges match, but it is "
                "differenced one-sided up to each seam there. Flag the axis "
                "periodic if the data is.".format(named(one_sided, False)),
                UserWarning)


    def _refuse_once_tiled(self, action):
        '''Raise ValueError if tile_domain has run. ``action`` completes
        "Cannot ..." in the message.'''

        if getattr(self, '_tiling', None) is not None:
            raise ValueError(
                "Cannot {} after tile_domain{}: tiling is the last operation on "
                "the domain. Load the fluid and the mesh first, then "
                "tile.".format(action, self._tiling))



    def _check_ibmesh_in_domain(self):
        '''Raise ValueError unless the immersed mesh lies inside the domain,
        and move vertices within roundoff of a noflux or zero side exactly onto
        it.

        Every vertex of ``self.ibmesh``, in every frame of a moving mesh, must
        lie in [0, L[d]] on each axis d, within tol[d] = 2**-20 * L[d]. On an
        axis side whose boundary is periodic, every vertex must also be more
        than tol[d] from that side. A vertex within tol[d] of a noflux or zero
        side, on either side of it, is moved exactly onto it (to 0 or L[d]),
        so a mesh touches such a side exactly or stays more than tol[d] clear
        of it. A mesh that is not float64 is first replaced by a float64 copy,
        so that L[d] is exact, and a read-only mesh with a vertex to move is
        replaced by a copy; otherwise vertices move in place. Does nothing
        when there is no mesh, or when the mesh's spatial dimension differs
        from the domain's.

        Elements are the convex hulls of their vertices, the domain is a box,
        and interpolate_temporal_mesh is linear in time between frames, so
        vertices in every frame bound the mesh at every time.

        The result is cached on the mesh array's identity, tuple(L) and the
        boundary types; code that changes the mesh in place resets
        ``self._ibmesh_checked``.

        Raises
        ------
        ValueError
            naming the axis, the side and the overshoot, when a vertex lies
            outside the domain or reaches a periodic boundary
        '''

        mesh = self.ibmesh
        if mesh is None:
            return
        D = len(self.L)
        if mesh.shape[-1] != D:
            return
        key = (tuple(float(l) for l in self.L),
               tuple(tuple(self.bndry[d]) for d in range(D)))
        checked = getattr(self, '_ibmesh_checked', None)
        if (checked is not None and checked[0] is mesh
                and checked[1:] == key):
            return

        lo, hi = _vertex_bounds(mesh)
        # Float32 rounding of a coordinate of size L is at most 2**-24*L, so a
        #   float32 mesh meant to touch a side lands within tol.
        tols = [2.0**-20 * float(self.L[d]) for d in range(D)]
        for d in range(D):
            L_d, tol = float(self.L[d]), tols[d]
            ax = 'xyz'[d]
            if lo[d] < -tol:
                raise ValueError(
                    "The immersed mesh extends past the domain boundary "
                    "{} = 0 by {:.6g}. A mesh must lie inside the "
                    "domain.".format(ax, -lo[d]))
            if hi[d] > L_d + tol:
                raise ValueError(
                    "The immersed mesh extends past the domain boundary "
                    "{} = {:.6g} by {:.6g}. A mesh must lie inside the "
                    "domain.".format(ax, L_d, hi[d] - L_d))
            for side, near, edge, vert in ((0, lo[d] <= tol, 0.0, lo[d]),
                                           (1, hi[d] >= L_d - tol, L_d, hi[d])):
                if near and self.bndry[d][side] == 'periodic':
                    raise ValueError(
                        "The immersed mesh reaches the periodic boundary "
                        "{} = {:.6g} (a vertex at {} = {:.6g}). A mesh may touch "
                        "a noflux or zero boundary but must stay clear of a "
                        "periodic one.".format(ax, edge, ax, vert))

        # The checks above leave vertices within tol of a side only on a noflux
        #   or zero side. Moving them exactly onto it makes "on the wall" an
        #   exact test: the 2D sliders treat an element's end lying on a
        #   noflux wall as a joint with the wall (_ibc._wall_directions), and
        #   Swarm._domain_BC_loop relies on the mesh lying in the closed domain
        #   when it rebuilds the part of a step past a wall.
        if mesh.dtype != np.float64:
            mesh = np.asarray(mesh, dtype=np.float64)
            self._ibmesh = mesh
        moves = []
        for d in range(D):
            L_d, tol = float(self.L[d]), tols[d]
            coords = mesh[..., d]
            for near, edge in ((lo[d] <= tol, 0.0), (hi[d] >= L_d - tol, L_d)):
                if near:
                    off = np.abs(coords - edge) <= tol
                    off &= coords != edge
                    if off.any():
                        moves.append((d, off, edge))
        if moves:
            # A read-only mesh (a memory map, say) is moved in a copy.
            if not mesh.flags.writeable:
                mesh = mesh.copy()
                self._ibmesh = mesh
            for d, off, edge in moves:
                mesh[..., d][off] = edge

        self._ibmesh_checked = (mesh,) + key


    def set_boundary_conditions(self, x_bndry, y_bndry, z_bndry=None):
        '''Check and set the agent boundary conditions, self.bndry.

        Parameters
        ----------
        x_bndry, y_bndry, z_bndry : str or pair of str
            one of 'zero', 'noflux' or 'periodic' for both sides of that axis,
            or a pair (low side, high side). None gives the default: 'zero' for
            x and y, 'noflux' for z. The z entry is set in 2D too, where agents
            ignore it.

        Raises
        ------
        NameError
            for a condition not among the three above
        '''

        supprted_conds = ['zero', 'noflux', 'periodic']
        default_conds_x = ('zero', 'zero')
        default_conds_y = ('zero', 'zero')
        default_conds_z = ('noflux', 'noflux')

        self.bndry = []

        if x_bndry is None:
            # default boundary conditions
            self.bndry.append(default_conds_x)
        elif isinstance(x_bndry, str):
            if x_bndry not in supprted_conds:
                self.bndry = [default_conds_x, default_conds_y, default_conds_z]
                raise NameError("X boundary condition {} not implemented.".format(x_bndry))
            self.bndry.append([x_bndry, x_bndry])
        else:
            try:
                iter(x_bndry)
            except TypeError:
                print("x_bndry must be either an iterable or a string.")
                self.bndry = [default_conds_x, default_conds_y, default_conds_z]
                raise
            else:
                if x_bndry[0] not in supprted_conds or x_bndry[1] not in supprted_conds:
                    self.bndry = [default_conds_x, default_conds_y, default_conds_z]
                    raise NameError("x boundary condition {} not implemented.".format(x_bndry))
                else:
                    self.bndry.append(x_bndry)

        if y_bndry is None:
            # default boundary conditions
            self.bndry.append(default_conds_y)
        elif isinstance(y_bndry, str):
            if y_bndry not in supprted_conds:
                self.bndry += [default_conds_y, default_conds_z]
                raise NameError("Y boundary condition {} not implemented.".format(y_bndry))
            self.bndry.append([y_bndry, y_bndry])
        else:
            try:
                iter(y_bndry)
            except TypeError:
                print("y_bndry must be either an iterable or a string.")
                self.bndry += [default_conds_y, default_conds_z]
                raise
            else:
                if y_bndry[0] not in supprted_conds or y_bndry[1] not in supprted_conds:
                    self.bndry += [default_conds_y, default_conds_z]
                    raise NameError("y boundary condition {} not implemented.".format(y_bndry))
                else:
                    self.bndry.append(y_bndry)

        if z_bndry is None:
            # default boundary conditions
            self.bndry.append(default_conds_z)
        elif isinstance(z_bndry, str):
            if z_bndry not in supprted_conds:
                self.bndry.append(default_conds_z)
                raise NameError("Z boundary condition {} not implemented.".format(z_bndry))
            self.bndry.append([z_bndry, z_bndry])
        else:
            try:
                iter(z_bndry)
            except TypeError:
                self.bndry.append(default_conds_z)
                print("z_bndry must be either an iterable or a string.")
                raise
            else:
                if z_bndry[0] not in supprted_conds or z_bndry[1] not in supprted_conds:
                    self.bndry.append(default_conds_z)
                    raise NameError("z boundary condition {} not implemented.".format(z_bndry))
                else:
                    self.bndry.append(z_bndry)


    #######################################################################
    #####                       SWARM FUNCTIONS                       #####
    #######################################################################


    def add_swarm(self, swarm_size=100, **kwargs):
        '''Adds a Swarm to this Environment.

        Parameters
        ----------
        swarm_size : Swarm or int, default=100
            a Swarm to move here, which leaves its previous Environment and is
            projected to 2D if this Environment is 2D; or the number of agents
            in a new Swarm
        **kwargs
            passed to the Swarm constructor for a new Swarm, e.g. init, seed or
            shared_props (see Swarm). Ignored when swarm_size is a Swarm.

        Returns
        -------
        Swarm or None
            the new Swarm, or None when swarm_size is a Swarm
        '''

        if isinstance(swarm_size, planktos.Swarm):
            swarm_size._change_envir(self)
        else:
            return planktos.Swarm(swarm_size, self, **kwargs)
            


    def move_swarms(self, dt=1.0, ib_collisions='default',
                    silent=False):
        '''Move all Swarms in the Environment together over one time step.

        Every Swarm's apply_agent_model runs before any Swarm's positions
        change, so a model reading another Swarm's positions or velocities sees
        them as they were at the start of the step. Boundary conditions then
        apply to every Swarm, and after that every after_move runs, seeing all
        Swarms where the step ended. Changes a model makes to props or
        shared_props are visible at once to models that run after it, in the
        order of Environment.swarms.

        Parameters
        ----------
        dt : float, default=1.0
            length of time step to move all agents
        ib_collisions : {'default', None, 'sliding', 'sticky'}
            Type of interaction with immersed boundaries, for every Swarm. If
            'default', each Swarm uses its own ib_condition. If None, turn off
            all interaction with immersed boundaries. In sliding collisions,
            conduct recursive vector projection until the length of the original
            vector is exhausted. In sticky collisions, just return the point of
            intersection.
        silent : bool, default=False
            If True, suppress printing the updated time.
        '''

        if self.swarms:
            self.swarms[0]._refuse_if_failed()
        # Before any state changes, so a refused step leaves the time and every
        #   history as they were.
        self._check_ibmesh_in_domain()

        # Asked once so that every swarm's history append and this
        #   time_history append are gated on one answer.
        keep_state = self._records_this_step()

        # Each stage runs for every swarm before the next begins: every
        #   apply_agent_model sees all swarms as they were at the start of the
        #   step, and every after_move sees them all where the step ended. The
        #   result is the same whatever order the swarms are in.
        steps = [(s, s._propose_step(dt, ib_collisions)) for s in self.swarms]
        for s, step in steps:
            s._commit_step(step, dt, keep_state)
        planktos._swarm._settle_steps(self, steps, dt, keep_state)

        # update time
        if keep_state:
            self.time_history.append(self.time)
        self.time += dt
        if not silent:
            print('time = {}'.format(np.round(self.time,11)))

        # One environmental time step has completed, with every swarm moved.
        #   This and the end of Swarm.move (when it advances the time itself)
        #   are the only two places that mean that, and so the only two that
        #   fire a capture.
        self._notify_step_complete()



    def reset(self, rm_swarms=False):
        '''Resets environment to time=0. Swarm history will be lost, and all
        Swarms will maintain their last position and velocities.
        If rm_swarms=True, remove all Swarms.

        Raises
        ------
        RuntimeError
            if a recording is active
        '''

        self._refuse_while_recording()
        self.time = 0.0
        self._step_count = 0
        self._capture_phase = 0
        self.time_history = []
        if rm_swarms:
            self.swarms = []
        else:
            for sw in self.swarms:
                # every history goes, not just positions: they are indexed
                #   together (full_vel_history lines up with full_pos_history),
                #   so clearing one and keeping the others leaves them
                #   misaligned for the rest of the session.
                sw.pos_history = []
                sw.vel_history = []
                if sw.props_history is not None:
                    sw.props_history = []



    def define_pic_grid(self, positions, dx, dy, dz=None, return_neighbors=True):
        '''Creates a grid across the domain with cells of size dx by dy for use 
        in a particle-in-cell method. dx and dy should divide the domain evenly 
        in their respective directions and represent the furthest away one needs 
        to look from any individual agent in order to get all neighbor 
        interactions (e.g., a characteristic distance).

        Returns a dictionary of cells in which keys are (i,j) tuples indexing 
        the cells starting at zero from the origin, and the values they point to 
        are lists of agent indices whose positions are within that cell.

        If return_neighbors is True, will also return a dictionary of cell 
        indices in which the values are of agents located either within that 
        cell OR in a neighboring cell. Neighbor cells are the 8 cells vertically 
        or horizontally adjacent or diagonally adjacent (in 2D). Adjacency on the 
        boundaries of the domain depends upon the environment boundary condition: 
        zero or no-flux will treat the edge of the environment as a hard 
        boundary while periodic will wrap around to find neighboring cells.

        Parameters
        ----------
        positions : Nx2 or Nx3 ndarray
            ndarray of agent positions (e.g., Swarm.positions)
        dx : float
            length of grid cell in the x-direction
        dy : float
            length of grid cell in the y-direction
        dz : float, optional
            length of grid cell in the z-direction
        return_neighbors : bool, default=True
            if True, return both a dictionary a dictionary of cells -> agent 
            indices located inside cell AND a dictionary of cells -> agent 
            indices in both cell and neighboring cells

        Returns
        -------
        cells dictionary, or tuple of two dictionaries (cells, neighbors)
        '''

        if dz is not None:
            DIM3 = True
        else:
            DIM3 = False

        Nx = round(self.L[0]/dx)
        Ny = round(self.L[1]/dy)
        if DIM3: Nz = round(self.L[2]/dz)

        assert np.isclose(Nx*dx,self.L[0]), "dx does not divide domain evenly."
        assert np.isclose(Ny*dy,self.L[1]), "dy does not divide domain evenly."
        if DIM3:
            assert np.isclose(Nz*dz,self.L[2]), "dz does not divide domain evenly."

        # Nx2 array of agent position indices
        if DIM3:
            pos_ind = (positions//np.array([dx,dy,dz])).astype(int)
        else:
            pos_ind = (positions//np.array([dx,dy])).astype(int)

        # Form a dictionary of cells
        cells = {}
        for ii in range(positions.shape[0]):
            if tuple(pos_ind[ii,:]) in cells:
                cells[tuple(pos_ind[ii,:])].append(ii)
            else:
                cells[tuple(pos_ind[ii,:])] = [ii]

        if return_neighbors:
            # Form a dictionary of all agents in the cell OR neighbors
            neigh = {}
            if not DIM3:
                for x in range(Nx):
                    for y in range(Ny):
                        if (x,y) in cells:
                            nearby_agents = []
                            # get list of adjacent cells depending on BC
                            idx_list = []
                            # x-1 column
                            if x-1<0 and self.bndry[0][0] == 'periodic':
                                if y-1<0 and self.bndry[1][0] == 'periodic':
                                    idx_list.append((Nx-1,Ny-1))
                                elif y-1>=0:
                                    idx_list.append((Nx-1,y-1))
                                idx_list.append((Nx-1,y))
                                if y+1==Ny and self.bndry[1][1] == 'periodic':
                                    idx_list.append((Nx-1,0))
                                elif y+1!=Ny:
                                    idx_list.append((Nx-1,y+1))
                            elif x-1>=0:
                                if y-1<0 and self.bndry[1][0] == 'periodic':
                                    idx_list.append((x-1,Ny-1))
                                elif y-1>=0:
                                    idx_list.append((x-1,y-1))
                                idx_list.append((x-1,y))
                                if y+1==Ny and self.bndry[1][1] == 'periodic':
                                    idx_list.append((x-1,0))
                                elif y+1!=Ny:
                                    idx_list.append((x-1,y+1))
                            # x column
                            if y-1<0 and self.bndry[1][0] == 'periodic':
                                idx_list.append((x,Ny-1))
                            elif y-1>=0:
                                idx_list.append((x,y-1))
                            idx_list.append((x,y))
                            if y+1==Ny and self.bndry[1][1] == 'periodic':
                                idx_list.append((x,0))
                            elif y+1!=Ny:
                                idx_list.append((x,y+1))
                            # x+1 column
                            if x+1==Nx and self.bndry[0][1] == 'periodic':
                                if y-1<0 and self.bndry[1][0] == 'periodic':
                                    idx_list.append((0,Ny-1))
                                elif y-1>=0:
                                    idx_list.append((0,y-1))
                                idx_list.append((0,y))
                                if y+1==Ny and self.bndry[1][1] == 'periodic':
                                    idx_list.append((0,0))
                                elif y+1!=Ny:
                                    idx_list.append((0,y+1))
                            elif x+1!=Nx:
                                if y-1<0 and self.bndry[1][0] == 'periodic':
                                    idx_list.append((x+1,Ny-1))
                                elif y-1>=0:
                                    idx_list.append((x+1,y-1))
                                idx_list.append((x+1,y))
                                if y+1==Ny and self.bndry[1][1] == 'periodic':
                                    idx_list.append((x+1,0))
                                elif y+1!=Ny:
                                    idx_list.append((x+1,y+1))

                            for idx in idx_list:
                                if idx in cells:
                                    nearby_agents += cells[idx]
                            neigh[(x,y)] = nearby_agents
            # 3D
            else:
                if self.bndry[0][0] == 'periodic':
                    x_list = [Nx-1]; xstrt = 1
                else:
                    x_list = []; xstrt = 0
                x_list += list(range(Nx))
                if self.bndry[0][1] == 'periodic':
                    x_list.append(0); xend = len(x_list)-1
                else:
                    xend = len(x_list)

                if self.bndry[1][0] == 'periodic':
                    y_list = [Ny-1]; ystrt = 1
                else:
                    y_list = []; ystrt = 0
                y_list += list(range(Ny))
                if self.bndry[1][1] == 'periodic':
                    y_list.append(0); yend = len(y_list)-1
                else:
                    yend = len(y_list)

                if self.bndry[2][0] == 'periodic':
                    z_list = [Nz-1]; zstrt = 1
                else:
                    z_list = []; zstrt = 0
                z_list += list(range(Nz))
                if self.bndry[2][1] == 'periodic':
                    z_list.append(0); zend = len(z_list)-1
                else:
                    zend = len(z_list)

                for xid in range(xstrt,xend):
                    for yid in range(ystrt,yend):
                        for zid in range(zstrt,zend):
                            if (x_list[xid],y_list[yid],z_list[zid]) in cells:
                                nearby_agents = []
                                # get list of adjacent cells depending on BC
                                idx_list = []
                                # x-1
                                if xid-1>=0:
                                    if yid-1>=0:
                                        if zid-1>=0:
                                            idx_list.append((x_list[xid-1],y_list[yid-1],z_list[zid-1]))
                                        idx_list.append((x_list[xid-1],y_list[yid-1],z_list[zid]))
                                        if zid+1<len(z_list):
                                            idx_list.append((x_list[xid-1],y_list[yid-1],z_list[zid+1]))
                                    
                                    if zid-1>=0:
                                        idx_list.append((x_list[xid-1],y_list[yid],z_list[zid-1]))
                                    idx_list.append((x_list[xid-1],y_list[yid],z_list[zid]))
                                    if zid+1<len(z_list):
                                        idx_list.append((x_list[xid-1],y_list[yid],z_list[zid+1]))

                                    if yid+1<len(y_list):
                                        if zid-1>=0:
                                            idx_list.append((x_list[xid-1],y_list[yid+1],z_list[zid-1]))
                                        idx_list.append((x_list[xid-1],y_list[yid+1],z_list[zid]))
                                        if zid+1<len(z_list):
                                            idx_list.append((x_list[xid-1],y_list[yid+1],z_list[zid+1]))

                                # x
                                if yid-1>=0:
                                    if zid-1>=0:
                                        idx_list.append((x_list[xid],y_list[yid-1],z_list[zid-1]))
                                    idx_list.append((x_list[xid],y_list[yid-1],z_list[zid]))
                                    if zid+1<len(z_list):
                                        idx_list.append((x_list[xid],y_list[yid-1],z_list[zid+1]))
                                
                                if zid-1>=0:
                                    idx_list.append((x_list[xid],y_list[yid],z_list[zid-1]))
                                idx_list.append((x_list[xid],y_list[yid],z_list[zid]))
                                if zid+1<len(z_list):
                                    idx_list.append((x_list[xid],y_list[yid],z_list[zid+1]))

                                if yid+1<len(y_list):
                                    if zid-1>=0:
                                        idx_list.append((x_list[xid],y_list[yid+1],z_list[zid-1]))
                                    idx_list.append((x_list[xid],y_list[yid+1],z_list[zid]))
                                    if zid+1<len(z_list):
                                        idx_list.append((x_list[xid],y_list[yid+1],z_list[zid+1]))

                                # x+1
                                if xid+1<len(x_list):
                                    if yid-1>=0:
                                        if zid-1>=0:
                                            idx_list.append((x_list[xid+1],y_list[yid-1],z_list[zid-1]))
                                        idx_list.append((x_list[xid+1],y_list[yid-1],z_list[zid]))
                                        if zid+1<len(z_list):
                                            idx_list.append((x_list[xid+1],y_list[yid-1],z_list[zid+1]))
                                    
                                    if zid-1>=0:
                                        idx_list.append((x_list[xid+1],y_list[yid],z_list[zid-1]))
                                    idx_list.append((x_list[xid+1],y_list[yid],z_list[zid]))
                                    if zid+1<len(z_list):
                                        idx_list.append((x_list[xid+1],y_list[yid],z_list[zid+1]))

                                    if yid+1<len(y_list):
                                        if zid-1>=0:
                                            idx_list.append((x_list[xid+1],y_list[yid+1],z_list[zid-1]))
                                        idx_list.append((x_list[xid+1],y_list[yid+1],z_list[zid]))
                                        if zid+1<len(z_list):
                                            idx_list.append((x_list[xid+1],y_list[yid+1],z_list[zid+1]))

                                for idx in idx_list:
                                    if idx in cells:
                                        nearby_agents += cells[idx]
                                neigh[(x_list[xid],y_list[yid],z_list[zid])] = nearby_agents

            return cells, neigh
        return cells 


    #######################################################################
    #####                      RUN RECORDING                          #####
    #######################################################################


    def record(self, path, *, fluid='vort', swarms=None,
               store=('positions',), capture_interval=1,
               chunk_size=100, quiver_shape=_recording.QUIVER_SHAPE,
               plot_all=None):
        '''Start recording the run to an archive directory, and return the handle.

        Recording starts with this call, and from then on a capture is taken at
        every environmental time step, with no change to the run loop. A
        ``with`` block stops recording when it ends::

            with envir.record('run_archive/'):
                for _ in range(steps):
                    swrm.move(dt)

        Without one, call :meth:`stop_recording`.

        Parameters
        ----------
        path : str or Path
            directory to record into, created if missing. If it exists and is
            not empty, the archive goes to a timestamped sibling instead, with
            a warning naming it; the handle's ``.path`` says where the data
            went.

            The exception is an archive this run continues: one whose last
            capture is at this Environment's current time, with every recorded
            swarm exactly where that capture has it, which is where
            ``RunArchive.restore()`` leaves them. The recording is then
            appended to it. ``store``, ``chunk_size``, ``capture_interval`` and
            the recorded fluid quantities must match the archive's, and every
            swarm it holds must still be recorded, or this raises ValueError.
        fluid : {'vort', 'quiver', tuple of both, None}, default='vort'
            which fluid backdrops a later ``Swarm.plot_all`` must be able to
            draw without reading the fluid again. ``'vort'`` writes per-dump
            vorticity only when the source does not provide it and the field
            is not held in memory, so it often writes nothing. Set to None in
            3D, where no backdrop is drawn, and when the environment has no
            fluid.
        swarms : list of Swarm, optional
            which swarms to capture. Defaults to every swarm in the
            environment, including any added later.
        store : tuple of str, default=('positions',)
            what to keep at every capture; must include ``'positions'``.

            - ``'velocities'``, ``'accelerations'``: the per-agent arrays.
              Without velocities, the agent-speed statistics and 2D headings
              that plots use are still recorded, but per-agent velocity at a
              past time is not, and cannot be recovered from positions for an
              agent that collided or wrapped.
            - ``'props'``: the whole props DataFrame, as csv, with any column
              of per-agent ndarrays written beside it.
            - ``'shared_props'``: the shared_props dict. Without it, restoring
              at an earlier capture resumes with the run's final shared_props.
        capture_interval : int, default=1
            capture every *k*-th step. ``time_history``, ``pos_history`` and
            ``vel_history`` keep only the captured states too, so the run looks
            like one taken with a time step *k* times as long. This sets the
            data kept, not a movie's frame rate, which ``Swarm.plot_all`` sets
            afterwards. A non-integer is truncated, with a warning.
        chunk_size : int, default=100
            captures held in memory before a chunk is written; a hard kill
            loses at most these.
        quiver_shape : tuple of 2 int, default=(60, 60)
            target arrow grid for a stored quiver across the (tiled) domain,
            fixed for the run; used only when ``fluid`` includes ``'quiver'``.
            A render that would draw denser arrows uses this grid, with a
            warning.
        plot_all : dict, optional
            keyword arguments for ``Swarm.plot_all``, rendered when a ``with``
            block ends::

                with envir.record('run/', plot_all=dict(movie_filename='out.mkv',
                                                        fluid='vort')):
                    ...

            Renders on a clean exit and when the run raised, but not after a
            ``KeyboardInterrupt``; a failed render warns, and the run's own
            exception still propagates. Needs a recording of exactly one swarm.

        Returns
        -------
        RunRecorder
            usable as a context manager; ``.path`` is the directory written to

        Raises
        ------
        RuntimeError
            if this Environment is already recording, or its fluid is
            dynamically loaded and the window has moved past the first dump
        ValueError
            for a ``store`` entry that is unknown or a missing
            ``'positions'``, a ``capture_interval`` below 1, ``plot_all`` with
            more than one swarm, or a continued archive configured differently
            (see ``path``)
        TypeError
            if ``plot_all`` is not a dict

        Notes
        -----
        **Hold the environment fixed while recording.** The archive records
        the domain, boundary conditions, fluid properties, fluid and mesh as
        they are when recording starts, and ``RunArchive.restore()`` rebuilds
        them from that record. Loading fluid and :meth:`reset` raise while
        recording; :meth:`stop_recording` warns about any other change.

        **Start recording before the fluid window has moved.** Under dynamic
        loading, per-dump fluid quantities are written as each dump arrives,
        and dumps the window has passed are not read again, so this raises once
        the window has moved. Start before the run loop, or load with
        ``INUM=None``.

        **Where vorticity is written.** When it has to be written, vorticity
        goes in the source's own fluid directory in the source's own naming,
        e.g. ``Omega.0042.vtk`` beside ``u.0042.vtk``, where ParaView and the
        solver's tools can read it. Each file is stamped in its header with a
        digest of its field; a stamped file computed from a different field
        (another ``vel_conv``, say) is rewritten, with a warning, and a file
        without the stamp is never overwritten. If that directory is not
        writable, the archive's ``fluid/`` directory is used instead, and
        ``meta.json`` records which. The per-dump component means and extrema
        that plots need are always in the archive.

        See Also
        --------
        flush_recording : write buffered captures without stopping
        stop_recording : flush and unhook
        '''

        if self._recorder is not None:
            raise RuntimeError(
                "This Environment is already recording to {}, and there is "
                "one recorder per Environment. Call envir.stop_recording() "
                "first.".format(self._recorder.path))

        # Under a sliding window, dumps the window has already passed are gone
        #   and are never re-reported, so a recording started after it moved
        #   would have holes in its fluid series -- which would be refused at
        #   render time, i.e. after the run instead of before it.
        if self.flow is not None and self.flow.is_windowed:
            bnds = self.flow.loaded_idx_bnds
            if bnds[0] != 0:
                raise RuntimeError(
                    "Cannot start recording: the fluid is being loaded "
                    "dynamically and its window has already moved past the "
                    "first dump (it now covers indices {}-{}). Dumps the "
                    "window has passed are gone, so the archive's fluid series "
                    "would have holes in it.\n"
                    "Either start recording before the run loop, or load the "
                    "fluid with INUM=None so that all of it stays in "
                    "memory.".format(*bnds))

        if capture_interval < 1:
            raise ValueError('capture_interval must be at least 1')
        if int(capture_interval) != capture_interval:
            warnings.warn("capture_interval={} is not a whole number of "
                          "steps; capturing every {} steps.".format(
                              capture_interval, int(capture_interval)))

        # Captures are counted from the step recording starts at, so that they
        #   are evenly spaced even when recording begins mid-run.
        self._capture_interval = int(capture_interval)
        self._capture_phase = self._step_count
        try:
            self._recorder = _recording.RunRecorder(
                self, path, swarms=swarms, store=store, chunk_size=chunk_size,
                fluid=fluid, quiver_shape=quiver_shape, plot_all=plot_all,
                capture_interval=self._capture_interval)
        except BaseException:
            # Nothing is recording, so nothing may be gated.
            self._capture_interval = 1
            raise
        # The resolved path, not the one asked for: recording into a non-empty
        #   directory redirects to a timestamped sibling.
        self._archive_path = self._recorder.path

        # Printed rather than warned: it says what is happening, not that
        #   anything is wrong.
        print('{} {} to {}.'.format(
            'Appending' if self._recorder.appending else 'Recording',
            ', '.join(store), self._archive_path))
        return self._recorder



    def flush_recording(self):
        '''Write buffered captures to disk, and keep recording; e.g. before
        plotting partway through a run. A no-op if nothing is recording.'''

        if self._recorder is not None:
            self._recorder.flush()



    def stop_recording(self):
        '''Flush and unhook. Idempotent, and a no-op if nothing is recording.

        Warns, naming what changed, if the domain, boundary conditions, fluid
        properties, fluid or mesh differ from when recording started, since
        ``RunArchive.restore()`` rebuilds them as they were then.

        The archive on disk is readable whether or not this is called; without
        it, the captures since the last chunk was written are lost.
        '''

        if self._recorder is not None:
            self._recorder.stop()



    def _records_this_step(self):
        '''Whether the state of the step now being taken is kept, in the
        histories and in the archive alike. Always True unless recording with
        a capture_interval above 1.'''

        # One answer gates both the history appends and the archive capture,
        #   which is what makes capture j exactly full_pos_history[j].
        return (self._step_count - self._capture_phase) % self._capture_interval == 0


    def _notify_step_complete(self):
        '''Count a completed environmental time step, and capture it if it is
        kept. Called at the end of :meth:`move_swarms`, and of ``Swarm.move``
        when it advances the time itself.'''

        # The counter advances first, so the predicate is asked about the state
        #   the step just produced. Swarm.move asks it at the start of a step,
        #   about the state that step began from: the two ends of a step, and
        #   the same set of states.
        self._step_count += 1
        if self._recorder is not None and self._records_this_step():
            self._recorder._capture()


    def _refuse_while_recording(self):
        '''Raise RuntimeError if a recording is active.

        Called by the operations that would invalidate an archive already being
        written: reset(), which rewinds the clock; every fluid setter and the
        flow setter, which replace the grid and timeline the archive fixed when
        it started; and moving a recorded swarm out of the environment, which
        the format cannot express.
        '''

        if self._recorder is not None:
            raise RuntimeError(
                "This is not allowed while recording to {}. An archive fixes "
                "the domain, the fluid grid, and the timeline when recording "
                "starts; resetting the clock, loading new fluid, or moving a "
                "swarm out partway through would leave it describing a run "
                "that no longer exists.\n"
                "Call envir.stop_recording() first to proceed.".format(self._recorder.path))


    #######################################################################
    #####                FLUID AND MESH INTERPOLATION                 #####
    #######################################################################


    def interpolate_temporal_flow(self, t_index=None, time=None):
        '''Interpolate the flow in time, cubically or linearly as the fluid's
        INUM sets (see FluidData). Defaults to the current time, self.time.

        Parameters
        ----------
        t_index : int, optional
            interpolate at self.time_history[t_index]; takes precedence over
            time
        time : float, optional
            interpolate at this time

        Returns
        -------
        list of ndarrays, one per velocity component

        Raises
        ------
        RuntimeError
            if there is no flow, or it is time-invariant
        '''

        if self.flow is None:
            raise RuntimeError("Cannot temporally interpolate None flow.")
        if self.flow.flow_times is None:
            raise RuntimeError("Cannot temporally interpolate steady-state flow.")

        if t_index is None and time is None:
            time = self.time
        elif t_index is not None:
            time = self.time_history[t_index]

        return self.flow(time)



    def interpolate_flow(self, positions, flow=None, flow_points=None, 
                         time=None, method='linear'):
        '''Spatially interpolate the fluid velocity field (or another flow field) 
        at the supplied positions. If flow is None and self.flow is time-varying,
        the flow field will be interpolated in time first, using the current 
        environmental time, or a different time if provided.

        Assumes the edge of the fluid grid in all dimensions lies on the domain 
        boundary, and that the lower-left corner of the domain is always the 
        origin.

        Parameters
        ----------
        positions : array
            NxD locations at which to interpolate the flow field, where D is the 
            dimension of the system.
        flow : list-like of arrays, optional
            The fluid velocity data, with each array representing one spatial 
            component of the velocity vector. The first dimension of each array 
            is time if the fluid velocity field is time varying. If None, the 
            environmental flow field is used. Interpolated in time if necessary.
        flow_points : list-like of 1-D arrays, optional
            The set of coordinates along each dimension that defines the mesh
            grid for the fluid velocity field. If None, the environmental flow
            points is used. If flow is passed in on a grid other than the
            environmental one, its coordinates must be passed in here too.
        time : float, optional
            if None, the present time. Otherwise, the flow field will be
            interpolated to the time given based on the Environment flow_times.
            This is only supported for environmental flow fields (not ones 
            passed in as an argument).
        method : string, default='linear'
            spatial interpolation method to be passed to 
            scipy.interpolate.interpn. Anything but splinef2d is supported.

        '''

        if method == 'splinef2d':
            raise RuntimeError('Extrapolation is not supported in splinef2d.'+
                               ' This is needed for RK4 solvers, and so is not'+
                               ' a supported method in interpolate_flow.')
        
        if flow is None:
            if self.flow.flow_times is None:
                # non time-varying flow
                flow = self.flow
            else:
                # time-varying flow
                flow = self.interpolate_temporal_flow(time=time)

        if flow_points is None:
            flow_points = self.flow.flow_points

        # Treat potential periodicity in fluid domain
        if self._tiling is not None:
            # A tiled axis wraps by the tiled extent first, exactly as
            #   interpolating the materialized tiled field would, and then onto
            #   the stored tile, which makes the two agree for every position,
            #   outside the domain included. Other axes are treated as below.
            mod_positions = np.array(positions)
            for n, k in enumerate(self._tiling):
                L_tile = flow_points[n][-1]
                if k > 1:
                    mod_positions[:,n] = positions[:,n] % (L_tile*k) % L_tile
                elif self.flow.periodic_dim[n]:
                    mod_positions[:,n] = positions[:,n] % L_tile
        elif any(self.flow.periodic_dim):
            mod_positions = np.array(positions)
            for n,dim_bool in enumerate(self.flow.periodic_dim):
                if dim_bool:
                    # Assumes left side is 0, and domain edge == fluid grid edge.
                    # Wrap against the grid actually being interpolated on -- the
                    # environment's, unless a different one was passed in.
                    mod_positions[:,n] = positions[:,n] % flow_points[n][-1]
        else:
            mod_positions = positions
        
        # interpolate positions not outside periodic bounds
        x_vel = interpolate.interpn(flow_points, flow[0],
                                    mod_positions, method=method, 
                                    bounds_error=False, fill_value=None)
        y_vel = interpolate.interpn(flow_points, flow[1],
                                    mod_positions, method=method, 
                                    bounds_error=False, fill_value=None)
        if len(flow) == 3:
            z_vel = interpolate.interpn(flow_points, flow[2],
                                        mod_positions, method=method, 
                                        bounds_error=False, fill_value=None)
            return np.array([x_vel, y_vel, z_vel]).T
        else:
            return np.array([x_vel, y_vel]).T



    def interpolate_temporal_mesh(self, time=None, t_index=None):
        '''Linearly interpolate mesh vertices in time. Defaults to interpolating 
        at the current time, given by self.time.
        
        Parameters
        ----------
        time : float, optional
            interpolate at this time
        t_index : int, optional
            interpolate at self.time_history[t_index]; takes precedence over
            time

        Returns
        -------
        ndarray
            the mesh at that time, Nx2x2; constant outside ibmesh_times, or
            for a mesh that repeats (ibmesh_period), the mesh at the same phase
            of its cycle
        '''

        if self.ibmesh is None or self.ibmesh.ndim < 4:
            raise RuntimeError("Cannot temporally interpolate None or static mesh.")

        if t_index is None and time is None:
            time = self.time
        elif t_index is not None:
            time = self.time_history[t_index]

        if self.ibmesh_period is not None:
            # The same phase of the cycle. Past the last mesh, it moves back
            #   to the first, which it reaches a period after the first.
            t0 = self.ibmesh_times[0]
            time = t0 + float(np.mod(time - t0, self.ibmesh_period))
            if time > self.ibmesh_times[-1]:
                t = ((time - self.ibmesh_times[-1])
                     / (t0 + self.ibmesh_period - self.ibmesh_times[-1]))
                return _geom.mesh_between(self.ibmesh[-1,...],
                                          self.ibmesh[0,...], t)

        # Enforce constant extrapolation
        if time <= self.ibmesh_times[0]:
            return self.ibmesh[0,...]
        elif time >= self.ibmesh_times[-1]:
            return self.ibmesh[-1,...]
        else:
            loc = np.searchsorted(self.ibmesh_times, time)
            # could be equal to val on right, but not on left.
            if time == self.ibmesh_times[loc]:
                return self.ibmesh[loc,...]
            else:
                # interpolate and return
                t = (time - self.ibmesh_times[loc-1])/\
                    (self.ibmesh_times[loc] - self.ibmesh_times[loc-1])
                return _geom.mesh_between(self.ibmesh[loc-1,...],
                                          self.ibmesh[loc,...], t)


    #######################################################################
    #####                 CALCULATIONS AND ANALYSIS                   #####
    #######################################################################


    def get_mean_fluid_speed(self):
        '''Return the mean fluid speed at the current time, temporally
        interpolating the flow field if necessary.'''

        DIM3 = (len(self.L) == 3)

        if self.flow.flow_times is None:
            # temporally constant flow
            flow_now = self.flow
        else:
            # temporal flow. interpolate in time, and then in space.
            flow_now = self.interpolate_temporal_flow()

        comps = [flow_now[n] for n in range(3 if DIM3 else 2)]
        fluid_speed = np.sqrt(sum(c**2 for c in comps))

        if self._tiling is not None:
            # the mean over the tiled grid
            return self.flow._tiled_mean(fluid_speed)
        return np.mean(fluid_speed)



    def calculate_mag_gradient(self):
        '''Calculate and store the gradient of the magnitude of the fluid velocity
        at the current time, along with the time at which it was calculated.
        Gradient is calculated via second order accurate central differences
        (using numpy) with second order accuracy at the boundaries and saved in
        case it is needed again. A periodic dimension is differenced across the
        wrap instead, since the field continues past the edge there. Stored on
        ``flow.flow_points``, the stored tile when tiled.'''

        TIME_DEP = self.flow.flow_times is not None
        if not TIME_DEP:
            speed = np.sqrt(np.sum(np.array(self.flow)**2, axis=0))
        else:
            # first, interpolate flow in time. Then calculate gradient.
            speed = np.sqrt(np.sum(
                        np.array(self.interpolate_temporal_flow())**2, axis=0))
        # Per axis, since periodicity is per axis: a periodic axis is
        #   differenced across the wrap.
        flow_grad = [fluid._spatial_gradient(speed, self.flow.flow_points[d], d,
                                             self.flow.periodic_dim[d],
                                             edge_order=2)
                     for d in range(len(self.flow.flow_points))]
        # save the newly calculate gradient
        self.mag_grad = flow_grad
        self.mag_grad_time = self.time



    def get_vorticity(self, t_indx=None, time=None, t_n=None):
        '''Calculate the vorticity of the fluid velocity field at a given time.

        With no time argument, the vorticity is at the current time. If more
        than one is given, the first in the order below is used.

        Parameters
        ----------
        t_indx : int, optional
            index into self.time_history
        time : float, optional
            the time
        t_n : int, optional
            index into self.flow.flow_times

        Returns
        -------
        ndarray (i,j) in 2D, the out-of-plane component; a tuple of three
        (i,j,k) ndarrays in 3D. On ``flow.flow_points``: the stored tile when
        tiled.
        '''

        if t_indx is not None:
            time = self.time_history[t_indx]
        elif t_indx is None and time is None and t_n is None:
            if self.flow.flow_times is not None:
                time = self.time

        return self.flow.get_vorticity(time, t_n)



    def get_dudt(self, t_indx=None, time=None):
        '''Return the derivative of the fluid velocity with respect to time,
        by default at the current time. See FluidData.get_dudt for how it is
        computed under each interpolation in time.

        Parameters
        ----------
        t_indx : int, optional
            evaluate at self.time_history[t_indx]; takes precedence over time
        time : float, optional
            evaluate at this time

        Returns
        -------
        list of ndarrays, one per velocity component, on ``flow.flow_points``:
        the stored tile when tiled
        '''

        if t_indx is None and time is None:
            time = self.time
        elif t_indx is not None:
            time = self.time_history[t_indx]

        return self.flow.get_dudt(time)



    def calculate_DuDt(self, t_indx=None, time=None):
        '''Return the material derivative of the fluid velocity, by default at
        the current time. Time arguments do not apply to time-invariant flow.

        .. math::

            \\frac{D\\mathbf{u}}{Dt} = \\mathbf{u}_t +
            (\\nabla\\mathbf{u})\\mathbf{u}

        Spatial gradients are second-order central differences, second-order
        at the boundaries too, and across the wrap on periodic axes. See
        FluidData.calculate_DuDt.

        Parameters
        ----------
        t_indx : int, optional
            evaluate at self.time_history[t_indx]; takes precedence over time
        time : float, optional
            evaluate at this time

        Returns
        -------
        list of ndarrays, one per velocity component, on ``flow.flow_points``:
        the stored tile when tiled
        '''

        if self.flow.flow_times is None:
            # Time-invariant flow is the same at every time.
            return self.flow.calculate_DuDt()
        if t_indx is None and time is None:
            time = self.time
        elif t_indx is not None:
            time = self.time_history[t_indx]

        return self.flow.calculate_DuDt(time)


    @property
    def Re(self):
        '''Return the Reynolds number at the current time. Must have set 
        self.U, self.char_L and self.nu. Reynolds number is U*char_L/nu.'''

        return self.U*self.char_L/self.nu



    def calculate_FTLE(self, grid_dim=None, testdir=None, t0=0, T=0.1, dt=0.001,
                       ode_gen=None, props=None, t_bound=None, swrm=None,
                       backward=False):
        '''Calculate the FTLE field over the integration from time t0 to time T
        on a discrete grid with given dimensions. The calculation will
        be conducted with respect to the fluid velocity field loaded in this 
        environment and either tracer particle movement (default), an ode specifying
        deterministic equations of motion, or other arbitrary particle movement 
        as specified by a Swarm object's apply_agent_model method and updated in 
        discrete time intervals of length dt.

        This method will set the following Environment attributes:
        - Environment.FTLE_largest
        - Environment.FTLE_smallest
        - Environment.FTLE_loc
        - Environment.FTLE_loc_end
        - Environment.FTLE_t0
        - Environment.FTLE_T
        - Environment.FTLE_grid_dim
        - Environment.FTLE_backward

        All FTLE calculations will be done using a Swarm object. This means that:
        
        1) The boundary conditions specified by this environment will be respected.
        2) Immersed boundaries (if any are loaded into this environment) will be 
           treated as impassable to all particles and movement vectors crossing these 
           boundaries will be projected onto them.

        If passing in a set of ode or finding the FTLE field for tracer particles, 
        an RK45 solver will be used. Otherwise, integration will be via the 
        Swarm object's apply_agent_model method.

        If both ode and swrm arguments are None, the default is to calculate the 
        FTLE based on massless tracer particles.

        **Points whose neighbors leave the domain early.** The FTLE at a grid
        point is found by central differences against its immediate neighbors.
        Where one of them leaves the domain before T, the point's FTLE is taken
        over the shorter interval from t0 to the last time its whole stencil
        was present, and normalized by that interval rather than by T - t0. A
        field containing such points is therefore not computed over one uniform
        integration time; the returned last_time array identifies them. A point
        is masked only when no stencil can be formed: when both neighbors in
        some direction are gone, or when the one that remains is the point
        itself.

        Parameters
        ----------
        grid_dim : tuple of int 
            size of the grid in each dimension (x, y, [z]). Defaults to the 
            fluid grid, across the tiled domain when tiled.
        testdir : str
            grid points can heuristically be removed from the interior of 
            immersed structures. To accomplish this, a line will be drawn from 
            each point to a domain boundary. If the number of intersections
            is odd, the point is considered interior and masked. See grid_init 
            for details - this argument sets the direction that the line 
            will be drawn in (e.g. 'x1' for positive x-direction, 'y0' for 
            negative y-direction). If None, do not perform this check and use 
            all gridpoints.
        t0 : float, default=0
            start time of the integration
        T : float, default=0.1
            end time of the integration, which must be greater than t0. A
            longer integration is better (up to a point), unless the smallest
            FTLE is wanted and agents are leaving the domain.
        dt : float, default=0.001
            if solving ode or tracer particles, this is the time step for 
            checking boundary conditions. If passing in a Swarm object,
            this argument represents the length of the Euler time steps.
            When T - t0 is not a multiple of dt, the last step is shortened
            to end at T.
        ode_gen : function handle, optional
            functional handle for an ode generator that takes
            in a Swarm object and returns an ode function handle with
            call signature ODEs(t,x), where t is the current time (float) 
            and x is a 2*NxD array with the first N rows giving v=dxdt and 
            the second N rows giving dvdt. D is the spatial dimension of 
            the problem. See the ODE generator functions in motion.py for 
            examples of format. 
            The ODEs will be solved using RK45 with a newly created Swarm 
            specified on a grid throughout the domain.
        props : dict, optional 
            dictionary of properties for the Swarm that will be created to solve 
            the odes. Effectively, this passes parameter values into the ode 
            generator. If unspecified, will default to the values for the first 
            agent in the props of the Swarm provided.
        t_bound : float, optional
            if solving ode or tracer particles, this is the bound on
            the RK45 integration step size. Defaults to dt/100.
        swrm : Swarm object, optional
            Swarm object with user-defined movement rules as
            specified by the apply_agent_model method. This allows for arbitrary
            FTLE calculations through subclassing and overriding this method.
            Steps of length dt are taken from t0 to T (see dt). The Swarm
            object itself will not be altered; a shallow
            copy will be created for the purpose of calculating the FTLE on
            a grid.
        backward : bool, default=False
            If True, compute the backward-time FTLE: integrate the flow map
            backward over [t0, t0-(T-t0)] and store the result in FTLE_largest
            (whose ridges are attracting LCS). Implemented as forward integration
            of the reversed flow, so the velocity is sampled at mirrored times
            (constant-extrapolated outside flow_times). Only supported for tracer
            particles -- ode_gen/swrm are rejected, since reverse-time integration
            of dissipative (e.g. inertial-particle drag) dynamics is ill-posed.
            Moving immersed boundaries are not supported in either direction.

        Returns
        -------
        Swarm object
            used to calculate the FTLE
        list
            list of dt integration steps
        ndarray
            array the same size as the point grid giving the last time
            in the integration before each point exited the domain. Where this
            is less than T, that point (and any point using it as a stencil
            neighbor) reports the FTLE over the shorter window -- see the
            discussion of early exits above.

        Raises
        ------
        ValueError
            if T is not greater than t0
        NotImplementedError
            for backward=True with ode_gen or swrm, and for a moving immersed
            boundary mesh
        '''

        ###########################################################
        ######              Setup Swarm object               ######
        ###########################################################
        ### GUARDS ###
        # The integration extent must be positive; otherwise no steps run and the
        #   FTLE computation would fail later on an empty position history.
        if not T > t0:
            raise ValueError("T must be greater than t0 (positive integration "
                             "extent); for backward-time FTLE use backward=True "
                             "with T > t0, not a negative T.")
        # Backward-time FTLE is the forward integration of the reversed flow, which
        #   is only well-posed for tracer particles. Inertial/custom dynamics are
        #   dissipative (the drag term flips sign under time reversal and becomes
        #   anti-dissipative), so backward integration of those is unstable.
        if backward and (ode_gen is not None or swrm is not None):
            raise NotImplementedError(
                "Backward-time FTLE is only supported for tracer particles "
                "(ode_gen=None, swrm=None). Reverse-time integration of inertial/"
                "custom dynamics with drag is ill-posed.")
        # FTLE does not advance self.time during integration, so a moving immersed
        #   mesh would be silently frozen at its current-time position. Refuse
        #   rather than return a wrong field. Static meshes (ndim 3) are fine.
        if self.ibmesh is not None and self.ibmesh_times is not None:
            raise NotImplementedError(
                "FTLE does not support moving immersed boundaries (the mesh would "
                "be frozen at its t0 position during integration). Use a static "
                "mesh, or compute FTLE on a fluid-only copy of the environment.")
        # Before the FTLE swarm is created or the time changes.
        self._check_ibmesh_in_domain()

        if grid_dim is None:
            grid_dim = tuple(len(pts) for pts in self.flow.tiled_points)

        if len(grid_dim) == 3:
            print("Warning: FTLE has not been well tested for 3D cases!")

        if swrm is None:
            s = planktos.Swarm(envir=self, shared_props=props, init='grid', 
                      grid_dim=grid_dim, testdir=testdir)
            # NOTE: Swarm has been appended to this environment!
        else:
            # Get a shallow copy of the Swarm passed in
            s = copy.copy(swrm)
            # Add Swarm to Environment and re-initialize swarm positions
            self.add_swarm(s)
            s.positions = s.grid_init(*grid_dim, testdir=testdir)
            # Give the copy its own history lists. copy.copy is shallow, so
            # without this the FTLE integration appends grid-sized entries to
            # the caller's Swarm -- which this method promises not to alter.
            s.pos_history = []
            s.vel_history = []
            if s.props_history is not None:
                s.props_history = []
            if self.flow is not None:
                s.velocities = ma.array(s.get_fluid_drift(), mask=s.positions.mask.copy())
            else:
                s.velocities = ma.array(np.zeros((s.positions.shape[0], len(self.L))), 
                                        mask=s.positions.mask.copy()) 
            s.accelerations = ma.array(np.zeros((s.positions.shape[0], len(self.L))),
                                        mask=s.positions.mask.copy())
            # The velocities just set carry no drift (see Swarm.__init__).
            s._model_end_velocity = None
            s._velocity_drift = None
            # Re-initialize props based off of the first agent
            new_props = pd.DataFrame()
            for prop in s.props:
                new_props[prop] = [s.props[prop][0] for ii in range(s.positions.shape[0])]
            s.props = new_props
            # Re-initialize ib_collision_idx
            s.ib_collision_idx = np.full(s.positions.shape[0], -1)

        # get an array to record the corresponding last time for these positions
        last_time = ma.masked_array(np.ones(s.positions.shape[0])*t0, mask=s.positions[:,0].mask.copy())
        last_time.harden_mask()

        ###########################################################
        ######              Solve for positions              ######
        ###########################################################

        ###### OPTION A: Solve ODEs if no Swarm object was passed in ######

        prnt_str = "Solving for positions from time {} to time {}:".format(t0,T)
        # NOTE: the scipy.integrate solvers convert masked arrays into ndarrays, 
        #   removing the mask entirely. We want to integrate only over the non-masked
        #   components for efficiency.
        if swrm is None:
            ### SETUP SOLVER ###
            if ode_gen is None:
                ode_fun = motion.tracer_particles(s, incl_dvdt=False)
                print("Finding {}D FTLE based on tracer particles.".format(len(grid_dim)))
            else:
                ode_fun = ode_gen(s)
                print("Finding {}D FTLE based on supplied ODE generator.".format(len(grid_dim)))
            if backward:
                # Backward-time FTLE = forward integration of the reversed flow.
                # The loop variable t still advances over [t0, T]; sample the
                # velocity at the mirrored real time 2*t0 - t and negate it, so
                # dx/dt = -u(x, 2*t0 - t) gives the backward flow map from t0. All
                # downstream bookkeeping/eigenvalue code is unchanged.
                _fwd_ode = ode_fun
                ode_fun = lambda t, x: -_fwd_ode(2*t0 - t, x)
            print(prnt_str)

            # keep a list of all times solved for 
            #   (time history normally stored in Environment class)
            time_list = []
            step_times = _step_times(t0, T, dt)

            ### SOLVE ###
            for current_time, new_time in zip(step_times[:-1], step_times[1:]):
                step = new_time - current_time
                ### TODO: REDO THIS SOLVER!!!!!!!!
                if ode_gen is None:
                    if not ma.is_masked(s.positions):
                        y = s.positions
                    else:
                        y = s.positions[~s.positions[:,0].mask,:]
                else:
                    if not ma.is_masked(s.positions):
                        y = np.concatenate((s.positions, s.velocities))
                    else:
                        y = np.concatenate((s.positions[~s.positions[:,0].mask,:], 
                                            s.velocities[~s.velocities[:,0].mask,:]))
                try:
                    # solve
                    y_new = motion.RK45(ode_fun, current_time, y, new_time, first_step=t_bound)
                except Exception as err:
                    print('RK45 solver returned an error at time {} with step_size {}.'.format(
                          current_time, step))
                    raise

                # Save current position to put in the history, and hand the
                #   same array to the boundary stage below as this step's
                #   movement start point (see Swarm.__init__).
                old_positions = s.positions.copy()
                old_velocities = s.velocities.copy()
                s._prev_positions = old_positions
                s._prev_velocities = old_velocities

                # pull solution into Swarm object's position/velocity attributes
                if ode_gen is None:
                    s.positions[~ma.getmaskarray(s.positions[:,0]),:] = y_new
                    # A first-order ODE has no velocity state: record the
                    #   displacement over the step, as Swarm.move does.
                    s.velocities[:,:] = (s.positions - old_positions)/step
                else:
                    N = round(y_new.shape[0]/2)
                    s.positions[~ma.getmaskarray(s.positions[:,0]),:] = y_new[:N,:]
                    s.velocities[~s.velocities[:,0].mask,:] = y_new[N:,:]

                # Update history
                s.pos_history.append(old_positions)
                s.vel_history.append(old_velocities)
                # apply boundary conditions
                old_mask = s.positions.mask.copy()
                s.apply_boundary_conditions(step)
                # copy time to non-masked locations
                last_time[~ma.getmaskarray(s.positions[:,0])] = new_time
                
                # check if there were any boundary exits.
                #   if so, save this state. Also, always keep the first state
                #   with the grid information.
                if np.any(old_mask != s.positions.mask) or current_time == t0:
                    # if anybody left, record the previous time in the history
                    #   as the last moment before disappearance.
                    time_list.append(current_time)
                else:
                    # if nobody left the domain, get rid of the state from the 
                    #   position history to save space
                    s.pos_history.pop()

                # if all agents have left the domain, quit early
                if np.all(s.positions.mask):
                    print('FTLE solver quit early at time {} after all agents left the domain.'.format(current_time))
                    break

                if new_time == T:
                    time_list.append(new_time)
                print('t={}'.format(new_time))

            # DONE SOLVING

        ###### OPTION B: Run apply_agent_model on supplied Swarm object ######

        else:
            print("Finding {}D FTLE based on supplied Swarm object.".format(len(grid_dim)))
            print(prnt_str)
            # save this environment's time history
            envir_time = self.time
            envir_time_history = list(self.time_history)
            # now track this Swarm's time
            self.time = t0
            self.time_history = []

            # This loop advances self.time itself rather than through
            #   _notify_step_complete, so a recording captures none of it.
            for new_time in _step_times(t0, T, dt)[1:]:
                step = new_time - self.time
                # Save current position to put in the history, and hand the
                #   same array to the boundary stage below as this step's
                #   movement start point (see Swarm.__init__).
                old_positions = s.positions.copy()
                old_velocities = s.velocities.copy()
                s._prev_positions = old_positions
                s._prev_velocities = old_velocities
                # Conditionally save props to put in the history too
                if s.props_history is not None:
                    old_props = s.props.copy()
                
                # Update positions
                s._model_end_velocity = None
                new_positions = s.apply_agent_model(step)
                s.positions[:,:] = new_positions

                # Update history
                s.pos_history.append(old_positions)
                s.vel_history.append(old_velocities)
                if s.props_history is not None:
                    s.props_history.append(old_props)

                # The model's end velocity; apply_boundary_conditions
                #   modifies it at boundaries and sets accelerations.
                s.velocities[:,:] = s._step_end_velocity(new_positions, old_positions, step)
                # Apply boundary conditions.
                s.apply_boundary_conditions(step)
                # Update time
                self.time_history.append(self.time)
                self.time = new_time
                # copy time to non-masked locations
                last_time[~ma.getmaskarray(s.positions[:,0])] = self.time

                print('t={}'.format(self.time))

                # if all agents have left the domain, quit early
                if np.all(s.positions.mask):
                    print('FTLE solver quit early at time {} after all agents left the domain.'.format(self.time))
                    break

            # DONE SOLVING

            # record and reset environment time
            time_list = list(self.time_history)
            time_list.append(self.time)
            self.time = envir_time
            self.time_history = envir_time_history

        ###########################################################
        ######         Calculate FTLE at each point          ######
        ###########################################################

        # a list of times solved for is given by time_list
        # all positions are recorded in s.pos_history with s.positions for last time
        # last times before leaving the domain given by last_time
        print('Calculating FTLE field...')

        ### COLLECT FACTS ABOUT GRID GEOMETRY ###

        dx = self.L[0]/(grid_dim[0]-1)
        dy = self.L[1]/(grid_dim[1]-1)
        if len(self.L) > 2:
            dz = self.L[2]/(grid_dim[2]-1)
            DIM = 3
        else:
            DIM = 2
        
        ### MASK ALL POINTS THAT EXITED IMMEDIATELY ###

        last_time[last_time==t0] = ma.masked
        # reshape for sanity's sake.
        last_time = np.reshape(last_time,grid_dim)

        ### INITIALIZE SOLUTION STRUCTURES ###

        FTLE_largest = ma.masked_array(np.zeros_like(last_time), mask=last_time.mask.copy())
        FTLE_largest.harden_mask()
        FTLE_largest.set_fill_value(0)
        FTLE_smallest = ma.masked_array(np.zeros_like(last_time), mask=last_time.mask.copy())
        FTLE_smallest.harden_mask()
        FTLE_smallest.set_fill_value(0)

        ### LOOP OVER ALL GRID POINTS ###

        grid_loc_iter = np.ndindex(last_time.shape)
        for grid_loc in grid_loc_iter:

            # if the central point is masked, skip this calculation.
            #  (inside a structure or non-repairable edge point)
            if last_time.mask[grid_loc]:
                continue

            ### LAYOUT STENCIL ###
            if DIM == 2:
                diff_list = np.array([[-1,0],[1,0],[0,-1],[0,1]], dtype=int)
            else:
                diff_list = np.array([[-1,0,0],[1,0,0],[0,-1,0],[0,1,0],[0,0,-1],[0,0,1]], dtype=int)

            # first, deal with edge of domain cases
            for dim, loc in enumerate(grid_loc):
                    if loc == 0:
                        diff_list[dim*2,:] *= 0
                    elif loc == grid_dim[dim]-1:
                        diff_list[dim*2+1,:] *= 0
            
            # check for masked neighbors
            neigh_list = np.array(grid_loc, dtype=int) + diff_list
            cont = False # if non-repairable, make true and continue to next pt
            for n in range(0,diff_list.shape[0],2):
                mask_list = last_time.mask[tuple(neigh_list[n:n+2].T)]
                # if both points are masked, mask this point and skip
                if np.all(mask_list):
                    FTLE_largest[grid_loc] = ma.masked
                    FTLE_smallest[grid_loc] = ma.masked
                    cont = True
                    break
                # if only one point is masked, switch difference calculation
                #   unless the central point is already being used, in which case skip
                if np.any(mask_list):
                    if np.any(diff_list[n:n+2].sum(axis=1) == 0):
                        FTLE_largest[grid_loc] = ma.masked
                        FTLE_smallest[grid_loc] = ma.masked
                        cont = True
                        break
                    else:
                        diff_list[n:n+2][mask_list] *= 0
            if cont:
                continue
            # reform neigh_list
            neigh_list = np.array(grid_loc, dtype=int) + diff_list

            ### GET TIME AND POSITION INFO ###

            # find the time before the first neighbor (or current loc) exited
            t_calc = last_time[tuple(neigh_list.T)].min()
            t_idx = time_list.index(t_calc)

            # The flow map below spans t0 to t_calc, which ends before T wherever
            # a stencil point left the domain early. The FTLE divides by this.
            elapsed = t_calc - t0
            if not elapsed > 0:
                # Unreachable: points with last_time == t0 were masked before
                # this loop, and a masked stencil point either gives a one-sided
                # difference or masks this point. "not > 0" catches NaN too.
                FTLE_largest[grid_loc] = ma.masked
                FTLE_smallest[grid_loc] = ma.masked
                continue

            # get relevant position list
            if t_idx < len(s.pos_history):
                pos = s.pos_history[t_idx]
            else:
                pos = s.positions

            # get stencil spacing and flattened indices
            x_mult = abs((neigh_list[1,:]-neigh_list[0,:]).sum())
            y_mult = abs((neigh_list[3,:]-neigh_list[2,:]).sum())
            if DIM==2:
                flat_neigh = np.ravel_multi_index((neigh_list[:,0],neigh_list[:,1]),grid_dim)
            else:
                flat_neigh = np.ravel_multi_index((neigh_list[:,0],neigh_list[:,1],neigh_list[:,2]),grid_dim)
                z_mult = abs((neigh_list[5,:]-neigh_list[4,:]).sum())

            ### CENTRAL DIFFERENCE GRADIENT ###

            dXdx = (pos[flat_neigh[1],0]-pos[flat_neigh[0],0])/(x_mult*dx)
            dXdy = (pos[flat_neigh[3],0]-pos[flat_neigh[2],0])/(y_mult*dy)
            dYdx = (pos[flat_neigh[1],1]-pos[flat_neigh[0],1])/(x_mult*dx)
            dYdy = (pos[flat_neigh[3],1]-pos[flat_neigh[2],1])/(y_mult*dy)

            if DIM == 3:
                # calculate 3D central difference gradient
                dXdz = (pos[flat_neigh[5],0]-pos[flat_neigh[4],0])/(z_mult*dz)
                dYdz = (pos[flat_neigh[5],1]-pos[flat_neigh[4],1])/(z_mult*dz)
                dZdx = (pos[flat_neigh[1],2]-pos[flat_neigh[0],2])/(x_mult*dx)
                dZdy = (pos[flat_neigh[3],2]-pos[flat_neigh[2],2])/(y_mult*dy)
                dZdz = (pos[flat_neigh[5],2]-pos[flat_neigh[4],2])/(z_mult*dz)

                phi = np.array([[dXdx, dXdy, dXdz],
                                [dYdx, dYdy, dYdz],
                                [dZdx, dZdy, dZdz]])
            else:
                # form up 2D central difference gradient
                phi = np.array([[dXdx, dXdy],
                                [dYdx, dYdy]])

            ### CALCULATE FTLE ###

            # The stretching accumulated over t0 to t_calc, as a rate over that
            # same interval.
            w,_ = np.linalg.eigh(phi.T@phi)
            if w[-1] <= 0:
                FTLE_largest[grid_loc] = ma.masked
            else:
                FTLE_largest[grid_loc] = log(sqrt(w[-1]))/elapsed
            if w[0] <= 0:
                FTLE_smallest[grid_loc] = ma.masked
            else:
                FTLE_smallest[grid_loc] = log(sqrt(w[0]))/elapsed

        ###### Save and cleanup ######
        self.FTLE_largest = FTLE_largest
        self.FTLE_smallest = FTLE_smallest
        self.FTLE_loc = s.pos_history[0]
        self.FTLE_loc_end = s.positions
        self.FTLE_t0 = t0
        self.FTLE_T = T
        self.FTLE_grid_dim = grid_dim
        self.FTLE_backward = backward

        ###### Print stats ######
        print("Out of {} total points, {} exited the domain during integration.".format(
              last_time.size, np.sum(last_time<T)))

        return self.swarms.pop(), time_list, last_time


    #######################################################################
    #####                         SAVING DATA                         #####
    #######################################################################


    def save_2D_vorticity(self, path, name, time_history=True, flow_times=False):
        '''Save the vorticity of a 2D fluid velocity field as one or more vtk 
        files (one for each time point). A tiled domain writes its stored tile.

        Parameters
        ----------
        path : string
            location to save file(s)
        name : string
            prefix name for file(s)
        time_history : bool
            if True, save vorticity data for each time step in the simulation 
            history. Only for time-varying fluid.
        flow_times : bool
            if True, save vorticity data for each time at which the fluid 
            velocity data is explicitly specified.
        '''

        # The writer expects coordinate arrays (flow_points), not domain lengths.
        flow_points = self.flow.flow_points

        # Static flow: a single file, no temporal interpolation. (The time-varying
        # vorticity accessors assume a time axis and error when flow_times is None.)
        if self.flow.flow_times is None:
            vort = self.get_vorticity()
            _dataio.write_vtk_2D_rectilinear_grid_scalars(
                path, name, vort, flow_points, None, self.time)
            return

        if time_history:
            for cyc, time in enumerate(self.time_history):
                vort = self.get_vorticity(t_indx=cyc)
                _dataio.write_vtk_2D_rectilinear_grid_scalars(path, name, vort, flow_points, cyc, time)
            cycle = len(self.time_history)
        else:
            cycle = None
        if flow_times:
            if time_history:
                out_name = 'omega'
            else:
                out_name = name
            for cyc, time in enumerate(self.flow.flow_times):
                vort = self.get_vorticity(t_n=cyc)
                _dataio.write_vtk_2D_rectilinear_grid_scalars(path, out_name, vort, flow_points, cyc, time)
        if time_history or not flow_times:
            vort = self.get_vorticity(time=self.time)
            _dataio.write_vtk_2D_rectilinear_grid_scalars(path, name, vort, flow_points, cycle, self.time)



    def save_fluid(self, path, name, time_history=True, flow_times=False):
        '''Save the fluid velocity field as one or more vtk files (one for each 
        time point). A tiled domain writes its stored tile.

        Parameters
        ----------
        path : str
            directory in which to store the files. if it does not exist, it will 
            be created
        name : str
            prefix to put on filenames
        time_history : bool
            if True, save for each time step in the simulation history, 
            interpolating as needed. Only for time-varying fluid.
        flow_times : bool
            if True, save at each time for which the fluid velocity data is 
            explicitly specified.
        '''

        # The writer expects coordinate arrays (flow_points), not domain lengths.
        flow_points = self.flow.flow_points

        # Static flow: a single file, no temporal interpolation
        # (interpolate_temporal_flow assumes a time axis and errors when
        # flow_times is None).
        if self.flow.flow_times is None:
            static_flow = [self.flow[n] for n in range(len(self.flow))]
            _dataio.write_vtk_rectilinear_grid_vectors(
                path, name, static_flow, flow_points, None, self.time)
            return

        if time_history:
            for cyc, time in enumerate(self.time_history):
                flow = self.interpolate_temporal_flow(t_index=cyc)
                _dataio.write_vtk_rectilinear_grid_vectors(path, name, flow, flow_points, cyc, time)
            cycle = len(self.time_history)
        else:
            cycle = None
        if flow_times:
            if time_history:
                out_name = 'U'
            else:
                out_name = name
            for cyc, time in enumerate(self.flow.flow_times):
                flow = self.interpolate_temporal_flow(time=time)
                _dataio.write_vtk_rectilinear_grid_vectors(path, out_name, flow, flow_points, cyc, time)
        if time_history or not flow_times:
            flow = self.interpolate_temporal_flow(time=self.time)
            _dataio.write_vtk_rectilinear_grid_vectors(path, name, flow, flow_points, cycle, self.time)


    #######################################################################
    #####                           PLOTTING                          #####
    #######################################################################


    def _plot_setup(self, fig, nohist=False):
        ''' Setup figures for plotting 
        '''

        ########## 2D plot ##########
        if len(self.L) == 2:
            if nohist:
                ax = plt.axes(xlim=(0, self.L[0]), ylim=(0, self.L[1]))
            else:
                # chop up the axes to include histograms
                left, width = 0.1, 0.65
                bottom, height = 0.1, 0.65
                bottom_h = left_h = left + width + 0.02

                rect_scatter = [left, bottom, width, height]
                rect_histx = [left, bottom_h, width, 0.2]
                rect_histy = [left_h, bottom, 0.2, height]

                ax = plt.axes(rect_scatter, xlim=(0, self.L[0]), 
                            ylim=(0, self.L[1]))
                axHistx = plt.axes(rect_histx)
                axHisty = plt.axes(rect_histy)

                # no labels on histogram next to scatter plot
                nullfmt = NullFormatter()
                axHistx.xaxis.set_major_formatter(nullfmt)
                axHisty.yaxis.set_major_formatter(nullfmt)

                # set histogram limits/ticks
                axHistx.set_xlim(ax.get_xlim())
                axHistx.set_ylim(bottom=0)
                axHisty.set_ylim(ax.get_ylim())
                axHisty.set_xlim(left=0)
                int_ticks = MaxNLocator(nbins='auto', integer=True)
                pruned_ticks = MaxNLocator(prune='lower', nbins='auto',
                                        integer=True, min_n_ticks=3)
                axHistx.yaxis.set_major_locator(int_ticks)
                axHisty.xaxis.set_major_locator(pruned_ticks)

                # at this point we have a good looking image, but the aspect ratio
                #   is wrong. Adjust to make it right:
                old_ax_position = np.array(ax.get_position().get_points())
                ax.set_aspect('equal') # this should only shrink the plot?
                ax_position = ax.get_position().get_points()
                if ax_position[0,0] != old_ax_position[0,0] or\
                    ax_position[1,0] != old_ax_position[1,0]:
                    # x extents have moved
                    old_xhist_pos = axHistx.get_position().get_points()
                    # specify new position in terms of [left, bottom, width, height]
                    bottom = old_xhist_pos[0,1]
                    height = old_xhist_pos[1,1] - old_xhist_pos[0,1]
                    left = ax_position[0,0]
                    width = ax_position[1,0] - ax_position[0,0]
                    axHistx.set_position([left, bottom, width, height])
                elif ax_position[0,1] != old_ax_position[0,1] or\
                    ax_position[1,1] != old_ax_position[1,1]:
                    # y extents have moved
                    old_yhist_pos = axHisty.get_position().get_points()
                    # specify new position in terms of [left, bottom, width, height]
                    left = old_yhist_pos[0,0]
                    width = old_yhist_pos[1,0] - old_yhist_pos[0,0]
                    bottom = ax_position[0,1]
                    height = ax_position[1,1] - ax_position[0,1]
                    axHisty.set_position([left, bottom, width, height])


            # add a grassy porous layer background (if porous layer present).
            #   A private fixed-seed generator draws it, so the picture is the
            #   same every time and numpy's global random state is untouched.
            if self.h_p is not None:
                grass = np.random.default_rng(0).random(80)*self.L[0]
                for g in grass:
                    ax.axvline(x=g, ymax=self.h_p/self.L[1], color='.5', zorder=0.5)

            # plot any ghost structures
            for plot_func, args in zip(self.plot_structs, 
                                       self.plot_structs_args):
                if args is None:
                    plot_func(ax, args)
                else:
                    plot_func(ax, *args)

            # plot ibmesh
            if self.ibmesh is not None:
                if self.ibmesh.ndim < 4:
                    # no time dependence
                    line_segments = LineCollection(self.ibmesh)
                else:
                    # time dependent mesh. interpolate at current time.
                    mesh = self.interpolate_temporal_mesh()
                    line_segments = LineCollection(mesh)
                line_segments.set_color(self.ibmesh_color)
                mesh_col = ax.add_collection(line_segments)
            else:
                mesh_col = None

            # include tick labels for endpoints
            xticks = ax.get_xticks()
            yticks = ax.get_yticks()
            if xticks[-1] > self.L[0]:
                xticks[-1] = np.around(self.L[0], 3)
                ax.set_xticks(xticks)
            if yticks[-1] > self.L[1]:
                yticks[-1] = np.around(self.L[1], 3)
                ax.set_yticks(yticks)

            if nohist:
                return ax, mesh_col
            else:
                return ax, mesh_col, axHistx, axHisty


        ########## 3D plot ##########
        else:
            if nohist:
                ax = fig.add_subplot(projection='3d')
            else:
                # chop up axes for a tight layout with histograms
                left_s, width_s = 0.025, 0.45
                bottom_s, height_s = 0.05, 0.9
                bottom_z, bottom_y, bottom_x = 0.05, 0.375, 0.7
                height_h, left_h, width_h = 0.25, 0.575, 0.4

                rect_scatter = [left_s, bottom_s, width_s, height_s]
                rect_histx = [left_h, bottom_x, width_h, height_h]
                rect_histy = [left_h, bottom_y, width_h, height_h]
                rect_histz = [left_h, bottom_z, width_h, height_h]

                # create scatter plot
                ax = fig.add_subplot(121, projection='3d')
                ax.set_title('Organism positions')
                # No real solution to 3D aspect ratio...
                #ax.set_aspect('equal','box')

                # histograms
                int_ticks = MaxNLocator(nbins='auto', integer=True)
                axHistx = plt.axes(rect_histx)
                axHistx.set_xlim((0, self.L[0]))
                axHistx.set_ylim(bottom=0)
                axHistx.yaxis.set_major_locator(int_ticks)
                axHistx.set_ylabel('X    ', rotation=0)
                axHisty = plt.axes(rect_histy)
                axHisty.set_xlim((0, self.L[1]))
                axHisty.set_ylim(bottom=0)
                axHisty.yaxis.set_major_locator(int_ticks)
                axHisty.set_ylabel('Y    ', rotation=0)
                axHistz = plt.axes(rect_histz)
                axHistz.set_xlim((0, self.L[2]))
                axHistz.set_ylim(bottom=0)
                axHistz.yaxis.set_major_locator(int_ticks)
                axHistz.set_ylabel('Z    ', rotation=0)

            # 3D plot labels and limits
            ax.set_xlim((0, self.L[0]))
            ax.set_ylim((0, self.L[1]))
            ax.set_zlim((0, self.L[2]))
            ax.set_xlabel('X')
            ax.set_ylabel('Y')
            ax.set_zlabel('Z')

            # add a grassy porous layer background (if porous layer present).
            #   A private fixed-seed generator, as in 2D.
            if self.h_p is not None:
                grass = np.random.default_rng(0).random((120,2))
                grass[:,0] *= self.L[0]
                grass[:,1] *= self.L[1]
                for g in grass:
                    ax.plot([g[0],g[0]], [g[1],g[1]], [0,self.h_p],
                            'k-', alpha=0.5)

            # plot any structures
            for plot_func, args in zip(self.plot_structs, 
                                       self.plot_structs_args):
                plot_func(ax, *args)

            # plot ibmesh
            if self.ibmesh is not None:
                structures = mplot3d.art3d.Poly3DCollection(self.ibmesh)
                structures.set_color(self.ibmesh_color)
                structures.set_alpha(0.3)
                mesh_col = ax.add_collection3d(structures)
            else:
                mesh_col = None

            # include tick labels for endpoints
            xticks = ax.get_xticks()
            yticks = ax.get_yticks()
            zticks = ax.get_zticks()
            if xticks[-1] > self.L[0]:
                xticks[-1] = np.around(self.L[0], 3)
                ax.set_xticks(xticks)
            if yticks[-1] > self.L[1]:
                yticks[-1] = np.around(self.L[1], 3)
                ax.set_yticks(yticks)
            if zticks[-1] > self.L[2]:
                zticks[-1] = np.around(self.L[2], 3)
                ax.set_zticks(zticks)

            if nohist:
                return ax, mesh_col
            else:
                return ax, mesh_col, axHistx, axHisty, axHistz



    def plot_envir(self, figsize=None):
        '''Plot the environment without the flow, e.g. to verify ibmesh
        formed correctly, dimensions are correct, etc.'''

        if figsize is None:
            if len(self.L) == 2:
                aspectratio = self.L[0]/self.L[1]
                if aspectratio > 1:
                    x_length = np.min((6*aspectratio,12))
                    y_length = 6
                elif aspectratio < 1:
                    x_length = 6
                    y_length = np.min((6/aspectratio,8))
                else:
                    x_length = 6
                    y_length = 6
                # with no histogram plots, can adjust other length in edge cases
                if x_length == 12:
                    y_length = 12/aspectratio
                elif y_length == 8:
                    x_length = 8*aspectratio
                fig = plt.figure(figsize=(x_length,y_length))
            else:
                fig = plt.figure()
        else:
            fig = plt.figure(figsize=figsize)
        self._plot_setup(fig, nohist=True)
        plt.show()



    def plot_flow(self, time=None, downsamp=5, interval=500, figsize=None, **kwargs):
        '''Plot the velocity field of the fluid at a given time, or animate it
        over every time in flow_times if time is None.

        For densely sampled velocity fields, specify an int for downsamp to plot
        every nth vector in each direction.

        For time dependent velocity fields, interval is the delay between plotting
        of each time's flow data, in milliseconds. Defaults to 500.

        Extra keyword arguments will be passed to pyplot's quiver.

        2D arrow lengths are scaled by the largest velocity components among
        the dumps loaded so far: the whole dataset, unless INUM is an int. An
        animation of a dynamically loaded fluid reads every dump.
        '''

        if self.flow is None:
            self.plot_envir(figsize=figsize)
            return

        if downsamp is None:
            M = 1
        else:
            assert isinstance(downsamp, int), "downsamp must be int or None"
            assert downsamp>0, "downsamp must be a positive int (min 1)"
            M = downsamp

        # Every M-th point of the grid, across the tiled domain when tiled.
        pts = [fp[::M] for fp in self.flow.tiled_points]
        def arrows(field):
            return [self.flow.tiled_strided(f, (M,)*len(self.L)) for f in field]

        def animate(n, quiver, kwargs):
            time = self.flow.flow_times[n]
            time_text.set_text('time = {:.2f}'.format(time))
            if len(self.L) == 2:
                u, v = arrows(self.flow(time))
                quiver.set_UVC(u.T, v.T)
            else:
                quiver = ax.quiver(x,y,z,*arrows(self.flow(time)), **kwargs)
                fig.canvas.draw()
            return [quiver, time_text]
        
        def animate_mvib(n, quiver, mesh_col, kwargs):
            time = self.flow.flow_times[n]
            time_text.set_text('time = {:.2f}'.format(time))
            if len(self.L) == 2:
                u, v = arrows(self.flow(time))
                quiver.set_UVC(u.T, v.T)
            else:
                quiver = ax.quiver(x,y,z,*arrows(self.flow(time)), **kwargs)
                fig.canvas.draw()
            ibmesh = self.interpolate_temporal_mesh(time=self.flow.flow_times[n])
            mesh_col.set_segments(ibmesh)
            return [quiver, mesh_col, time_text]

        if figsize is None:
            if len(self.L) == 2:
                aspectratio = self.L[0]/self.L[1]
                if aspectratio > 1:
                    x_length = np.min((6*aspectratio,12))
                    y_length = 6
                elif aspectratio < 1:
                    x_length = 6
                    y_length = np.min((6/aspectratio,8))
                else:
                    x_length = 6
                    y_length = 6
                # with no histogram plots, can adjust other length in edge cases
                if x_length == 12:
                    y_length = 12/aspectratio
                elif y_length == 8:
                    x_length = 8*aspectratio
                fig = plt.figure(figsize=(x_length,y_length))
            else:
                fig = plt.figure()
        else:
            fig = plt.figure(figsize=figsize)
        ax, mesh_col = self._plot_setup(fig, nohist=True)

        ########## 2D Plot #########
        if len(self.L) == 2:
            max_u, max_v = self.flow.fmax
            max_mag = np.linalg.norm(np.array([max_u,max_v]))
            if self.flow.flow_times is None:
                # Single-time plot of time-invarient flow
                u, v = arrows(self.flow)
                ax.quiver(pts[0], pts[1], u.T, v.T, scale=max_mag*5, **kwargs)
            elif time is not None:
                # Single-time plot with time specified
                u, v = arrows(self.flow(time))
                ax.quiver(pts[0], pts[1], u.T, v.T, scale=max_mag*5, **kwargs)
                # Check for moving immersed boundary
                if mesh_col is not None and self.ibmesh.ndim == 4:
                        ibmesh = self.interpolate_temporal_mesh(time=time)
                        mesh_col.set_segments(ibmesh)
            else:
                # Animation plot
                # create quiver object
                u, v = arrows(self.flow(self.flow.flow_times[0]))
                quiver = ax.quiver(pts[0], pts[1], u.T, v.T,
                                   scale=max_mag*5, **kwargs)
                # textual info
                time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes,
                                    fontsize=12)
        ########## 3D Plot #########        
        else:
            x, y, z = np.meshgrid(*pts, indexing='ij')
            max_u, max_v, max_w = self.flow.fmax
            max_mag = np.linalg.norm(np.array([max_u,max_v,max_w]))
            if self.flow.flow_times is None:
                # Single-time plot of time-invarient flow
                ax.quiver(x,y,z,*arrows(self.flow), **kwargs)
            elif time is not None:
                # Single-time plot with time specified
                    ax.quiver(x,y,z,*arrows(self.flow(time)), **kwargs)
            else:
                # Animation plot
                quiver = ax.quiver(x,y,z,*arrows(self.flow(self.flow.flow_times[0])),
                                         **kwargs)
                # textual info
                time_text = ax.text2D(0.02, 1, 'time = {:.2f}'.format(
                                  self.flow.flow_times[0]),
                                  transform=ax.transAxes, animated=True,
                                  verticalalignment='top', fontsize=12)

        if self.flow.flow_times is not None and time is None:
            frames = range(len(self.flow.flow_times))
            if mesh_col is not None and self.ibmesh.ndim == 4:
                anim = animation.FuncAnimation(fig, animate_mvib, frames=frames,
                                            fargs=(quiver,mesh_col,kwargs),
                                            interval=interval, repeat=False,
                                            blit=True)
            else:
                anim = animation.FuncAnimation(fig, animate, frames=frames,
                                            fargs=(quiver,kwargs),
                                            interval=interval, repeat=False,
                                            blit=True)

        plt.show()



    def plot_2D_vort(self, t=None, clip=None, interval=500, figsize=None):
        '''Plot the vorticity of a 2D fluid at the given time t or at all
        times if t is None. This method will calculate the vorticity on the fly.

        Clip will limit the extents of the color scale.

        For time dependent velocity fields, interval is the delay between plotting
        of each time's flow data, in milliseconds. Defaults to 500.
        '''

        # Locate the flow field that will need plotting, or None if not
        #   time-dependent or we are going to plot all of them.
        assert len(self.L) == 2, "Flow field must be 2D!"

        def animate(n, pc, time_text):
            vort = self.flow.materialize_tiled(self.get_vorticity(t_n=n))
            time_text.set_text('time = {:.3f}'.format(self.flow.flow_times[n]))
            pc.set_array(vort.T)
            pc.changed()
            pc.autoscale()
            cbar.update_normal(pc)
            fig.canvas.draw()
            return [pc, time_text]
        
        def animate_mvib(n, pc, mesh_col, time_text):
            vort = self.flow.materialize_tiled(self.get_vorticity(t_n=n))
            time_text.set_text('time = {:.3f}'.format(self.flow.flow_times[n]))
            ibmesh = self.interpolate_temporal_mesh(time=self.flow.flow_times[n])
            mesh_col.set_segments(ibmesh)
            pc.set_array(vort.T)
            pc.changed()
            pc.autoscale()
            cbar.update_normal(pc)
            fig.canvas.draw()
            return [pc, mesh_col, time_text]

        if figsize is None:
            aspectratio = self.L[0]/self.L[1]
            if aspectratio > 1:
                x_length = np.min((6*aspectratio,12))
                y_length = 6
            elif aspectratio < 1:
                x_length = 6
                y_length = np.min((6/aspectratio,8))
            else:
                x_length = 6
                y_length = 6
            # with no histogram plots, can adjust other length in edge cases
            if x_length == 12:
                y_length = 12/aspectratio
            elif y_length == 8:
                x_length = 8*aspectratio + 0.75 # leave room for colorbar
            fig = plt.figure(figsize=(x_length,y_length))
        else:
            fig = plt.figure(figsize=figsize)
        ax, mesh_col = self._plot_setup(fig, nohist=True)
        ax.set_aspect('equal')

        # The grid across the tiled domain when tiled; vorticity is replicated
        #   onto it.
        pts = self.flow.tiled_points
        if clip is not None:
            norm = colors.Normalize(-abs(clip),abs(clip),clip=True)
        else:
            norm = None

        if self.flow.flow_times is None:
            # Single-time plot from single-time flow
            vort = self.flow.materialize_tiled(self.get_vorticity())
            pc = ax.pcolormesh(pts[0], pts[1],
                          vort.T, shading='gouraud', cmap='RdBu', norm=norm)
            axbbox = ax.get_position().get_points()
            cbaxes = fig.add_axes([axbbox[1,0]+0.01, axbbox[0,1], 0.02, axbbox[1,1]-axbbox[0,1]])
            fig.colorbar(pc, cax=cbaxes)
        elif t is not None:
            if mesh_col is not None and self.ibmesh.ndim == 4:
                ibmesh = self.interpolate_temporal_mesh(time=t)
                mesh_col.set_segments(ibmesh)
            vort = self.flow.materialize_tiled(self.get_vorticity(time=t))
            pc = ax.pcolormesh(pts[0], pts[1],
                          vort.T, shading='gouraud', cmap='RdBu', norm=norm)
            ax.text(0.02, 0.95, 'time = {:.3f}'.format(t), transform=ax.transAxes, fontsize=12)
            axbbox = ax.get_position().get_points()
            cbaxes = fig.add_axes([axbbox[1,0]+0.01, axbbox[0,1], 0.02, axbbox[1,1]-axbbox[0,1]])
            fig.colorbar(pc, cax=cbaxes)
        else:
            # Animation plot
            # create pcolormesh object
            # vort = self.get_vorticity(t_n=0)
            pc = ax.pcolormesh([pts[0]], pts[1],
                           np.zeros((len(pts[0]), len(pts[1]))).T, shading='gouraud',
                           cmap='RdBu', norm=norm)
            axbbox = ax.get_position().get_points()
            cbaxes = fig.add_axes([axbbox[1,0]+0.01, axbbox[0,1], 0.02, axbbox[1,1]-axbbox[0,1]])
            cbar = fig.colorbar(pc, cax=cbaxes)
            # textual info
            time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes,
                                fontsize=12)
            frames = range(len(self.flow.flow_times))
            if mesh_col is not None and self.ibmesh.ndim == 4:
                anim = animation.FuncAnimation(fig, animate_mvib, frames=frames,
                                            fargs=(pc,mesh_col,time_text),
                                            interval=interval, repeat=False,
                                            blit=False, save_count=len(frames))
            else:
                anim = animation.FuncAnimation(fig, animate, frames=frames,
                                            fargs=(pc,time_text),
                                            interval=interval, repeat=False,
                                            blit=False, save_count=len(frames))
        plt.show()



    def plot_2D_FTLE(self, smallest=False, clip_l=None, clip_h=None, figsize=None):
        '''Plot the FTLE field as generated by the calculate_FTLE method. The field 
        will be hard to visualize in 3D, so only 2D is implemented here. For 3D 
        visualization, output the field as a vtk and visualize using VisIt, ParaView, 
        etc.

        TODO: Show a video of 2D slices as a plot of 3D FTLE

        Parameters
        ----------
        smallest : bool, default=False
            If true, plot the negative of the smallest-eigenvalue FTLE (the
            contraction exponent of the forward map). NOTE: this is not a true
            backward-time field; for attracting Lagrangian Coherent Structures,
            compute calculate_FTLE(..., backward=True) and plot the (largest)
            backward field instead (see Haller and Sapsis 2011). Otherwise, plot
            the largest FTLE -- forward-time ridges are repelling LCS; if the
            stored field was computed with backward=True, its ridges are
            attracting LCS.
        clip_l : float, optional
            lower clip value (below this value, mask points)
        clip_h : float, optional
            upper clip value (above this value, mask points)
        figsize : tuple, optional
            matplotlib figsize
        '''

        if self.FTLE_loc is None:
            print("Error: must generate FTLE field first! Use the calculate_FTLE method of this class.")
            return
        if len(self.L) > 2:
            print("This method is only valid for 2D environments.")
            return

        if figsize is None:
            aspectratio = self.L[0]/self.L[1]
            if aspectratio > 1:
                x_length = np.min((6*aspectratio,12))
                y_length = 6
            elif aspectratio < 1:
                x_length = 6
                y_length = np.min((6/aspectratio,8))
            else:
                x_length = 6
                y_length = 6
            # with no histogram plots, can adjust other length in edge cases
            if x_length == 12:
                y_length = 12/aspectratio
            elif y_length == 8:
                x_length = 8*aspectratio  + 0.75 # leave room for colorbar
            fig = plt.figure(figsize=(x_length,y_length))
        else:
            fig = plt.figure(figsize=figsize)
        ax, mesh_col = self._plot_setup(fig, nohist=True)
        ax.set_aspect('equal')
        if smallest:
            FTLE = -self.FTLE_smallest
        else:
            FTLE = self.FTLE_largest
        if clip_l is not None:
            FTLE = ma.masked_where(FTLE < clip_l, FTLE)
        if clip_h is not None:
            FTLE = ma.masked_where(FTLE > clip_h, FTLE)
        # if clip_l is not None or clip_h is not None:
        #     norm = colors.Normalize(clip_l,clip_h,clip=True)
        # else:
        #     norm = None
        

        if smallest:
            grid_x, grid_y = np.mgrid[0:self.L[0]:self.FTLE_grid_dim[0]*1j,
                                      0:self.L[1]:self.FTLE_grid_dim[1]*1j]
            valid_points_x = self.FTLE_loc_end[~self.FTLE_loc_end[:,0].mask,0]
            valid_points_y = self.FTLE_loc_end[~self.FTLE_loc_end[:,1].mask,1]
            valid_vals = FTLE.flatten()[~self.FTLE_loc_end[:,0].mask]
            grid_sFTLE = interpolate.griddata((valid_points_x,valid_points_y),
                                              valid_vals, (grid_x,grid_y),
                                              method='cubic')
            pcm = ax.imshow(grid_sFTLE.T, extent=(0,self.L[0],0,self.L[1]), origin='lower')
            plt.title('Negative smallest fwrd-time FTLE field, $t_0$={}, $\\Delta t$={}.\n'.format(
                    self.FTLE_t0, self.FTLE_T)+
                    'Interpolated from {} out of {} starting points left in domain.'.format(
                        np.sum(~self.FTLE_loc_end[:,0].mask),self.FTLE_loc_end.shape[0]))
        else:
            grid_x = np.reshape(self.FTLE_loc[:,0].data, self.FTLE_grid_dim)
            grid_y = np.reshape(self.FTLE_loc[:,1].data, self.FTLE_grid_dim)
            pcm = ax.pcolormesh(grid_x, grid_y, FTLE, shading='gouraud', 
                                cmap='plasma')
            _dir = 'bckwrd' if self.FTLE_backward else 'fwrd'
            plt.title('Largest {}-time FTLE field, $t_0$={}, $\\Delta t$={}.'.format(
                    _dir, self.FTLE_t0, self.FTLE_T))
        axbbox = ax.get_position().get_points()
        cbaxes = fig.add_axes([axbbox[1,0]+0.01, axbbox[0,1], 0.02, axbbox[1,1]-axbbox[0,1]])
        plt.colorbar(pcm, cax=cbaxes)
        plt.show()

