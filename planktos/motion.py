'''
Library for different sorts of particle motion, including implementations of
various numerical methods for relevant equations of motion. Most of these will 
take in a Swarm object from which information about the particles
and their environment can be accessed along with relevant parameters. They will 
then return the new particle positions or Delta x after a time dt, depending on
implementation.

Created on Tues Jan 24 2017

Author: Christopher Strickland

Email: cstric12@utk.edu
'''

__author__ = "Christopher Strickland"
__email__ = "cstric12@utk.edu"
__copyright__ = "Copyright 2017, Christopher Strickland"

import numpy as np
import numpy.ma as ma
from scipy.integrate import solve_ivp
    

#############################################################################
#                                                                           #
#                           ODE AND SDE SOLVERS!                            #
#                                                                           #
#############################################################################

# These all expect a 2NxD or NxD array.

# TODO: diffusion in porous media https://en.wikipedia.org/wiki/Diffusion#Diffusion_in_porous_media

def RK45(fun, t0, y0, tf, **kwargs):
    '''This is now a wrapper around scipy.integrate.solve_ivp, calling the 
    Runge-Kutta Dormand-Prince [1]_ solver (variable time-step solver) by default.
    It offers a more robust solution than the former, custom implementation.
    
    The passed in ode function (fun) must have call signature (t,x) where x is
    a 2-D array with a number of columns equal to the spatial dimension. The
    number of rows is arbitrary and need not equal the agent count: use N rows
    (one per agent) for a first-order system, or stack positions on velocities
    as a 2N-row state for a second-order system (as inertial_particles and
    Environment.calculate_FTLE do). RK45 returns the final state with the same
    shape as y0.
    The solver will run to tf and then return. It is expected that boundary
    conditions will be checked after this routine within a Swarm object before
    the next time step.

    Keyword arguments will be passed to solve_ivp. Important ones include 
    atol and rtol; please see the documentation for scipy.integrate.solve_ivp 
    for further info. Default values: rtol=1e-3 and atol=1e-6.

    Parameters
    ----------
    fun : callable
        Right-hand side of the ODE system. The call signature must be fun(t, y), 
        where t is a scalar (time) and y is an NxD array where D is the 
        dimension of the system.
    t0 : float
        initial time.
    y0 : ndarray of shape (N,D)
        initial state.
    tf : float
        final time, e.g. time to integrate to.

    Returns
    -------
        y : ndarray with shape matching y0
            new state at time tf

    Raises
    ------
    RuntimeError
        If solve_ivp reports that the integration failed.

    References
    ----------
    .. [1] Dormand, J.R., Prince, P.J. (1980). A family of embedded Runge-Kutta 
       formulae, *Journal of Computational and Applied Mathematics*, 6(1), 19-26.
    '''

    if not isinstance(y0,np.ndarray) or len(y0.shape) != 2:
        raise TypeError("y0 must be an ndarray of shape (N,D)")
    N,D = y0.shape
    vecfun = lambda t,x: fun(t,x.reshape(N,D)).flatten()

    result = solve_ivp(vecfun, (t0, tf), y0.flatten(), vectorized=False, **kwargs)

    if not result.success:
        raise RuntimeError(f'RK45 integration failed: {result.message}')

    return result.y[:,-1].reshape(N,D)



def Euler_brownian_motion(swarm, dt, positions=None, velocities=None, 
                          mu=None, ode=None, sigma=None):
    '''Uses the Euler-Maruyama method to solve the Ito SDE
    
        .. math::
        
            dX_t = \\mu(X_t,t) dt + \\sigma(t) dW_t

    where :math:`\\mu` is the drift and :math:`\\sigma` is the diffusion.
    :math:`\\mu` can be specified directly as a constant or via an ode, or both.
    If both are omitted, the default is to use the mu property of the Swarm
    object plus the local fluid drift. If an ode is given but mu is not, the
    the mu property of the Swarm will be added to the ode velocity term before
    solving (however, the Swarm mu is zero by default).
    
    :math:`\\sigma` can be provided a number of ways (see below), and can be 
    dependent on time or agent if passed in directly. This solver is only order 
    0.5 if :math:`\\sigma` is dependent on spatial position, so this is not
    directly supported.

    When the whole swarm is stepped (positions is None) with an ode or a
    2N-row mu, Swarm.move records the step's end velocity, the velocity rows
    plus dt times the acceleration rows, as the Swarm's velocities. This
    holds only if apply_agent_model returns this function's array unchanged;
    otherwise move warns once and records the displacement over dt, as it
    does for every other call.

    Parameters
    ----------
    swarm : Swarm object
    dt : float
        time step to take
    positions : NxD ndarray, optional
        the starting positions of all agents that will take the Euler step. If 
        None, the current position of all agents in the Swarm will be used. Note 
        that if positions is provided and mu and/or sigma are not provided, mu 
        and sigma must be the same for all agents in the Swarm - otherwise, if 
        they are properties that differ by agent, it will be impossible to pair 
        positions with corresponding individual values for mu and sigma.
    velocities : NxD ndarray, optional
        the starting velocities of all agents that will take the Euler step. If 
        None, the current velocities of all agents in the Swarm will be used. 
        This is only necessary if an ode is supplied, and it is ignored if 
        positions is None.
    mu : 1D array of length D, array of shape NxD, or array of shape 2NxD, optional
        drift velocity as a 1D array of length D (spatial dimension), an array 
        of shape NxD (where N is the number of agents), or as an array of shape 
        2NxD, where N is the number of agents and D is the spatial dimension. 
        In the last case, the first N rows give the velocity and the second N 
        rows are the acceleration. In this case, a Taylor series method Euler 
        step will be used. If no mu and no ode is given, a default brownian 
        drift of Swarm.get_prop('mu') + the local fluid drift will be used. 
        If mu=None but an ode is given, the default for mu will be 
        Swarm.get_prop('mu') alone, as fluid interaction is assumed to be 
        handled by the ode. Note that the default Swarm value for mu is zeros, 
        so the ode will specify the entire drift term unless mu is set to 
        something else.
    ode : callable, optional
        an ODE function for mu with call signature func(t,x), where t is the 
        current time and x is a 2NxD array of positions/velocities.
        It must return a 2NxD array of velocities/accelerations. See mu for
        information on default behavior if this is not specified. When the
        whole swarm is stepped, the velocities in x are swarm.velocities less
        the mu this function added to them on the previous step.
    sigma : array, optional
        Brownian diffusion coefficient matrix. If None, use the 'cov' property 
        of the Swarm object, or lacking that, the 'D' property. For convenience, 
        :math:`\\sigma` can be provided in several ways:

        - As a covariance matrix stored in Swarm.get_prop('cov'). This is the 
          default. The matrix given by this Swarm property is assumed
          to be defined by :math:`\\sigma\\sigma^T` and independent of time or
          spatial location. The result of using this matrix is that the 
          integrated Wiener process over an interval dt has covariance 
          Swarm.get_prop('cov')*dt, and this will be fed directly into the 
          random number generator to produce motion with these characteristics.
          It should be a square matrix with the length of each side equal to 
          the spatial dimension, and be symmetric.
        - As a diffusion tensor (matrix). The diffusion tensor is given by
          :math:`D = 0.5*\\sigma\\sigma^T`, so it is really just half the
          covariance matrix. This is the diffusion tensor as given in the
          Fokker-Planck equation or the heat equation. As in the case of the
          covariance matrix, it is assumed constant in time and space, and
          should be specified as a Swarm property with the name 'D'. Again,
          it will be fed directly into the random number generator. 
          It should be a square matrix with the length of each side equal to 
          the spatial dimension, and be symmetric.
        - Given directly as an argument to this function. In this case, it should
          be an DxD array, or an NxDxD array where N is the number of
          agents and D the spatial dimension. Since this is an Euler step 
          solver, sigma is assumed constant across dt.

    Returns
    -------
    NxD array (N number of agents, D spatial dimension)
        New agent positions after the Euler step.
    
    Notes
    -----
    TODO: If sigma is spatially dependent, in order to maintain strong order 1 
    convergence we need the method due to Milstein (1974) (see Kloeden and Platen). 
    This might be useful for turbulant models, or models where the energy of the 
    random walk is dependent upon local fluid properties. This would be 
    particularly useful in the case of media with different densities or in 
    the case of a chemical concentration that excites or depresses behavior. 
    When implementing, the details of this function will need to be changed to
    directly accept a spatially varying sigma. We should implement a 
    Stratonovich function call at that time too, because with a spatially 
    dependent sigma, Ito and Stratonovich are no longer equivalent.
    '''
    
    # get critical info about number of agents and dimension of domain
    if positions is not None:
        if positions.ndim == 1:
            # one agent case
            positions = np.array([positions,])
        n_agents = positions.shape[0]
        n_dim = positions.shape[1]
    else:
        n_agents = swarm.positions.shape[0]
        n_dim = swarm.positions.shape[1]

    # parse mu and ode arguments
    if mu is None and ode is None:
        # default mu is mean drift plus local fluid velocity
        try:
            stoc_mu = swarm.get_prop('mu') + swarm.get_fluid_drift(positions=positions)
        except ValueError:
            print("Mu must be explicitly passed (or constant among agents).")
            raise

    elif mu is None:
        stoc_mu = swarm.get_prop('mu')
        if stoc_mu.ndim > 1 and positions is not None:
            raise ValueError("Mu must be explicitly passed (or constant among agents).")
    else:
        if mu.ndim == 1:
            assert len(mu) == n_dim, "mu must be specified all spatial dimensions"
        else:
            assert mu.shape == (n_agents, n_dim)\
                or mu.shape == (n_agents*2, n_dim),\
                "mu must have shape N_agents x N_dim or 2*N_agents x N_dim"
        stoc_mu = mu

    # Swarm.move records the end velocity of the Taylor step taken below,
    #   handed over in swarm._model_end_velocity, when the whole swarm is
    #   stepped. A first-order step (no ode, and mu without acceleration rows)
    #   leaves end_vel None, and move records the displacement over dt.
    whole_swarm = positions is None
    end_vel = None
    # The part of end_vel that is drift added to dx/dt rather than the ODE's
    #   own velocity state, (N, D), or None when there is no ODE.
    end_drift = None

    ##### Take Euler step in deterministic part, possibly with Taylor series #####
    if ode is not None:
        assert callable(ode), "ode must be a callable function with signature ode(t,x)."
        # assume that ode returns a vector of shape 2NxD
        if positions is None:
            # swarm.velocities is the velocity recorded at the end of the last
            #   step. Where that was this function's end_vel, it includes the
            #   drift added to dx/dt on that step, which Swarm keeps as
            #   _velocity_drift; the ODE's velocity state is the rest.
            vel_state = swarm.velocities
            prev_drift = getattr(swarm, '_velocity_drift', None)
            if prev_drift is not None and prev_drift.shape == vel_state.shape:
                vel_state = vel_state - prev_drift
            ode_mu = ode(swarm.envir.time, ma.concatenate((swarm.positions,vel_state)))
        else:
            assert velocities is not None, "Velocities must be specified with ode"
            ode_mu = ode(swarm.envir.time, ma.concatenate((positions,velocities)))
        if stoc_mu.ndim == 1 or stoc_mu.shape[0] == n_agents:
            ode_mu[:n_agents] += stoc_mu
            vel_drift = stoc_mu
        else:
            ode_mu += stoc_mu
            vel_drift = stoc_mu[:n_agents]
        # Take Euler step with Taylor series
        mu = dt*ode_mu[:n_agents] + (dt**2)/2*ode_mu[n_agents:]
        # The step is the quadratic x0 + t*f + t**2/2*a over [0, dt], with
        #   f = ode_mu[:N] and a = ode_mu[N:]. Its derivative at t = dt is the
        #   end velocity. For a model with dx/dt equal to its velocity state v,
        #   this is v + drift + dt*a.
        end_vel = ode_mu[:n_agents] + dt*ode_mu[n_agents:]
        end_drift = np.array(np.broadcast_to(ma.getdata(vel_drift),
                                             (n_agents, n_dim)), dtype=float)
    else:
        if stoc_mu.ndim == 1 or stoc_mu.shape[0] == n_agents:
            mu = dt*stoc_mu
        else:
            mu = dt*stoc_mu[:n_agents] + (dt**2)/2*stoc_mu[n_agents:]
            end_vel = stoc_mu[:n_agents] + dt*stoc_mu[n_agents:]

    # mu is now a differentiated 1D array of length n_dim or an array of shape 
    #   n_agents x n_dim. We dropped any acceleration terms (no longer needed).

    # Depending on the type of diffusion coefficient/covariance passed in,
    #   do different things to evaluate the diffusion part
    if sigma is None:
        try:
            # go ahead and multiply cov by dt to get the final covariance for
            #   this time step.
            cov = dt*swarm.get_prop('cov')
        except KeyError:
            try:
                # convert D to cov and multiply by dt
                cov = dt*2*swarm.get_prop('D')
            except KeyError as ke:
                raise type(ke)('When sigma=None, swarm must have either a '+
                               'cov or D property in swarm.shared_props or swarm.props.')
        if cov.ndim == 2: # Single cov matrix
            if positions is None:
                positions = swarm.positions
            if not np.isclose(cov.trace(),0):
                # mu already multiplied by dt
                new_positions = positions + mu +\
                    swarm.rndState.multivariate_normal(np.zeros(n_dim), cov, n_agents)
            else:
                # mu already multiplied by dt
                new_positions = positions + mu
        else: # vector of cov matrices
            if positions is not None:
                assert cov.shape[0] == n_agents, "sigma length must match positions length"
            else:
                positions = swarm.positions
            move = np.zeros_like(positions)
            for ii in range(n_agents):
                if mu.ndim > 1:
                    this_mu = mu[ii,:]
                else:
                    this_mu = mu
                if not np.isclose(cov[ii,:].trace(),0):
                    move[ii,:] = this_mu +\
                        swarm.rndState.multivariate_normal(np.zeros(n_dim), cov[ii,:])
                else:
                    move[ii,:] = this_mu
            new_positions = positions + move
    else:
        # passed in sigma
        if positions is None:
            positions = swarm.positions
        if sigma.ndim == 2: # Single sigma for all agents
            # mu already multiplied by dt
            new_positions = positions + mu +\
                sigma @ swarm.rndState.multivariate_normal(np.zeros(n_dim), dt*np.eye(n_dim))
        else: # Different sigma for each agent
            move = np.zeros_like(positions)
            for ii in range(n_agents):
                if mu.ndim > 1:
                    this_mu = mu[ii,:]
                else:
                    this_mu = mu
                move[ii,:] = this_mu +\
                    sigma[ii,...] @ swarm.rndState.multivariate_normal(np.zeros(n_dim), dt*np.eye(n_dim))
            new_positions = positions + move

    # Swarm._step_end_velocity uses end_vel only if apply_agent_model returns
    #   this same array object, so the end velocity and the positions it was
    #   computed with cannot come apart. A step of some agents (positions
    #   given) is part of a custom model and hands nothing over.
    if whole_swarm and end_vel is not None:
        swarm._model_end_velocity = (new_positions, end_vel, end_drift)
    return new_positions


#############################################################################
#                                                                           #
#                        ODE GENERATOR FUNCTIONS                            #
#  These functions generate a handle to an ODE for use within a stochastic  #
#    solver or RK45, which is a wrapper around scipy.integrate.solve_ivp    #
#                                                                           #
#############################################################################


def inertial_particles(swarm):
    '''Function generator for ODEs governing small, rigid, spherical particles 
    whose dynamics can be described by the linearized Maxey-Riley equation [2]_
    described in Haller and Sapsis (2008) [3]_. 
    
        .. math::
            \\frac{d\\mathbf{v}}{dt} &= \\frac{3R}{2}\\frac{D\\mathbf{u}}{Dt} -
            \\mu(\\mathbf{v}-\\mathbf{u}) +
            \\left(1-\\frac{3R}{2}\\right)\\mathbf{g} \\\\
            \\text{with}& \\\\
            \\frac{D\\mathbf{u}}{Dt} &= \\mathbf{u}_t + 
            (\\nabla\\mathbf{u})\\mathbf{u}
    
    Critically, it is assumed that 
    :math:`\\mu = R/St` is much greater than 1, where R is the density ratio 
    :math:`R=2\\rho_f/(\\rho_f+2\\rho_p)`, and St is the Stokes number.

    Parameters
    ----------
    swarm : Swarm object

    Returns
    -------
    callable, func(t,x)

    Notes
    -----
    Requires that the following are specified in either Swarm.shared_props
    (if uniform across agents) or Swarm.props (for individual variation):

    - rho or R: particle density or density ratio, respectively.
      if supplying R, 0<R<2/3 corresponds to aerosols, R=2/3 is
      neutrally buoyant, and 2/3<R<2 corresponds to bubbles.
    - diam: diameter of particle

    Requires that the following are specified in the fluid environment:

    - char_L: characteristic length scale for Reynolds number calculation
    - nu: kinematic viscosity
    - U: characteristic fluid speed
    - g: acceleration due to gravity (set by default to 9.80665)
    - rho: fluid density (unless R is specified in swarm)

    References
    ----------
    .. [2] Maxey, M.R. and Riley, J.J. (1983). Equation of motion for a small rigid
      sphere in a nonuniform flow. Phys. Fluids, 26(4), 883-889.
    .. [3] Haller, G. and Sapsis, T. (2008). Where do inertial particles go in
      fluid flows? Physica D: Nonlinear Phenomena, 237(5), 573-583.
    '''
    
    ##### Check for presence of required physical parameters #####
    try:
        R = swarm.get_prop('R')
    except KeyError:
        try:
            rho_p = swarm.get_prop('rho')
            rho_f = swarm.envir.rho
            R = 2*rho_f/(rho_f+2*rho_p)
        except KeyError:
            raise KeyError("Could not find required physical property R or rho in Swarm object.")

    try:
        a = swarm.get_prop('diam')*0.5 # radius of particles
    except KeyError:
        raise KeyError("Could not find required physical property 'diam' in Swarm object.")

    assert swarm.envir.char_L is not None, "Characteristic length scale in envir not specified."
    L = swarm.envir.char_L
    assert swarm.envir.U is not None, "Characteristic fluid speed in envir not specified."
    assert swarm.envir.nu is not None, "Kinematic viscosity in envir not specified."
    
    g = swarm.envir.g

    def ODEs(t,x):
        '''Given a current time and array of shape 2NxD, where the first N entries
        are the particle positions and the second N entries are the particle
        velocities and D is the dimension, return a 2NxD array representing the
        derivatives of position and velocity as given by the linearized
        Maxey-Riley equation described in Haller and Sapsis (2008).
        
        This x will need to be flattened into a 2*N*D 1D array for use
        in a scipy solver. A decorator is provided for this purpose.
        
        Parameters
        ----------
        t : float
            current time
        x : 2NxD array (N number of agents, D spatial dimension)
            particle positions and velocities at time t

        Returns
        ------- 
        a 2NxD array that gives dxdt=v then dvdt
        '''

        N = round(x.shape[0]/2)
        fluid_vel = swarm.get_fluid_drift(t,x[:N])
        DuDt = swarm.get_DuDt(t,x[:N])
        Re = swarm.envir.Re # Reynolds number
        St = 2/9*(a/L)**2*Re # Stokes number
        mu = R/St

        dvdt = 3*R/2*DuDt - mu*(x[N:]-fluid_vel) + (1 - 3*R/2)*g
        return ma.concatenate((x[N:],dvdt))

    # Return equations
    return ODEs

                                                   

def highRe_massive_drift(swarm):
    '''Function generator for ODEs governing high Re massive drift with
    drag as formulated by Nathan et al. [4]_. Assumes Re > 10 and neutrally
    buoyant particles of mass :math:`m` and cross-sectional area :math:`A`.
    The acceleration of each particle is its drag per unit mass,

        .. math::
            \\frac{d\\mathbf{v}}{dt} = \\frac{\\rho C_d A}{m}
            ||\\mathbf{u}-\\mathbf{v}||(\\mathbf{u} -\\mathbf{v})

    where :math:`\\mathbf{v}` is the particle velocity, :math:`\\mathbf{u}`
    the fluid velocity, :math:`\\rho` the fluid density and :math:`C_d` the
    drag coefficient. As in [4], :math:`C_d` absorbs the factor 1/2 of the
    usual drag law, so it is half the conventional coefficient (0.235 rather
    than 0.47 for a sphere).

    Parameters
    ----------
    swarm : Swarm object

    Returns
    -------
    callable, func(t,x)

    Notes
    -----
    Requires that the following are specified in either Swarm.shared_props
    (if uniform across agents) or Swarm.props (for individual variation):

    - m: mass of each agent
    - Cd: Drag coefficient acting on cross-sectional area
    - cross_sec: cross-sectional area of each agent

    Requires that the following are specified in the fluid environment:

    - rho: fluid density

    References
    ----------
    .. [4] R. Nathan, G.G. Katul, G. Bohrer, A. Kuparinen, M.B. Soons, 
      S.E. Thompson, A. Trakhtenbrot, H.S. Horn (2011). Mechanistic models of 
      seed dispersal by wind. Theoretical Ecology, 4(2), 113-132
    '''

    ##### Get required physical parameters #####
    m = swarm.get_prop('m')
    Cd = swarm.get_prop('Cd')
    assert swarm.envir.rho is not None, "rho (fluid density) not specified"
    rho = swarm.envir.rho
    cross_sec = swarm.get_prop('cross_sec')
    # Drag per unit mass and per unit squared slip speed. A column, so that a
    #   per-agent value (length N, from Swarm.props) scales its agent's row.
    k = np.reshape(rho*Cd*cross_sec/m, (-1, 1))

    # Get acceleration of each agent in neutral buoyancy
    def ODEs(t,x):
        '''Given a current time and array of shape 2NxD, where the first N entries
        are the particle positions and the second N entries are the particle
        velocities and D is the dimension, return a 2NxD array representing the
        derivatives of position and velocity for high Re massive drift.

        This x will need to be flattened into a 2*N*D 1D array for use
            in a scipy solver. A decorator is provided for this purpose.
        
        Parameters
        ----------
        t : float
            current time
        x : 2NxD array (N number of agents, D spatial dimension)
            particle positions and velocities at time t

        Returns
        ------- 
        a 2NxD array that gives dxdt=v then dvdt
        '''

        N = round(x.shape[0]/2)
        fluid_vel = swarm.get_fluid_drift(t,x[:N])

        # ||u - v|| per agent, broadcast across the spatial dimension.
        diff = np.linalg.norm(x[N:]-fluid_vel,axis=1)
        dvdt = k*(fluid_vel-x[N:])*diff[:,None]

        return ma.concatenate((x[N:],dvdt))

    # Return equations
    return ODEs



def tracer_particles(swarm, incl_dvdt=True):
    '''Function generator for ODEs describing tracer particles.

    Parameters
    ----------
    swarm : Swarm object
    incl_dvdt : bool, default=True
        Whether or not to include equations for dvdt so that x has shape 2NxD 
        matching most other ODEs (dvdt will just be given as 0).
        If False, will expect an NxD array for x instead of a 2NxD array.

    Returns
    -------
    callable, func(t,x)
    '''

    def ODEs(t,x):
        '''Return ODEs for tracer particles
        
        This x will need to be flattened into a N*D 1D array for use in a scipy 
        solver. A decorator is provided for this purpose.
        
        Parameters
        ----------
        t : float
            current time
        x : 2NxD array (N number of agents, D spatial dimension)
            particle positions and velocities at time t

        Returns
        ------- 
        a 2NxD array that gives dxdt=v then dvdt
        '''

        if not incl_dvdt:
            return swarm.get_fluid_drift(t,x)
        else:
            N = round(x.shape[0]/2)
            return np.concatenate((swarm.get_fluid_drift(t,x[:N]),np.zeros((N,x.shape[1]))))

    # Return equations
    return ODEs
    