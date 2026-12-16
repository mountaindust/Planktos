Quickstart
==========

**Note**: that the vtk library takes a long time to load the first time you try to 
import it. This means that Planktos might hang for quite some time when it tries 
to import this library for the very first time, but the problem should not 
repeat after that.

Dependencies and installation
-----------------------------

Installing FFmpeg
~~~~~~~~~~~~~~~~~

Before using Planktos, FFmpeg must be installed and accessible via the `$PATH` 
environment variable in order to save video files of simulation results.

There are a variety of ways to install FFmpeg, such as the 
`official download links <https://ffmpeg.org/download.html>`_, or using your 
package manager of choice (e.g. "sudo apt install ffmpeg" on Debian/Ubuntu, 
"brew install ffmpeg" on OS X, etc.).

Regardless of how FFmpeg is installed, you can check if your environment path is 
set correctly by running the "ffmpeg" command from the terminal, in which case 
the version information should appear, as in the following example (truncated 
for brevity): ::

    $ ffmpeg
    ffmpeg version 4.3.1 Copyright (c) 2000-2020 the FFmpeg developers
      built with gcc 10.2.1 (GCC) 20200726

**Note**: The actual version information displayed here may vary from one 
system to another; but if a message such as "ffmpeg: command not found" appears 
instead of the version information, FFmpeg is not properly installed.

Installing Package Dependencies
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Using Miniforge as your Python distribution (instead of Anaconda Python) is 
highly recommended since this library heavily depends upon packages only available 
through the conda-forge package repository, and conda-forge has largely become 
incompatible with packages provided in the default Anaconda channel. In either 
case, make sure you have the most updated version of conda before installing.

If Planktos crashes on import or when plotting, the problem almost always stems 
from the following places:
1. VTK. It sometimes will crash with a seg fault right as you import it, even in 
a clean Anaconda/Miniforge installation.
2. matplotlib's backend, especially Qt or Pyside, which are needed on MacOS for 
proper video rendering.

This is especially true on MacOS - Apple's operating system has always had
terrible issues with plotting libraries in Python. If you hit trouble there, make
sure you are using only PyQt5 and do not have any PyQt6 or Pyside6 libraries
installed. Do not use VTK older than 9.2, which is incompatible with newer
versions of numpy. Newer VTK releases are fine; development is currently done on
9.4.2.

The dependencies are as follows, with the minimum supported version of each. If
you are using Miniforge, conda-forge is the default channel and you can install
vtk with just the command `conda install vtk`. Otherwise, it is recommended to
install as much as possible using the conda-forge channel via the command
`conda install conda-forge::<pkg name>`.

- Python 3.8+
- numpy >= 1.19
- scipy >= 1.10.1 (earlier versions have a broken interpn)
- matplotlib >= 3.0
- pandas
- vtk >= 9.2 ::

    conda install conda-forge::vtk

- pyvista >= 0.44 (from conda-forge. Note: pyvista may install vtk as a
    dependency, but the version could be years old and broken in modern versions
    of numpy. This may be an instance of conda-forge and default Anaconda channel
    incompatibility).
- numpy-stl >= 2.16.3 (if loading stl data). Again, get it from conda-forge.
- netCDF4 >= 1.5.7 (if loading netCDF data)
- pytest (if running tests)

These minimums are the ones declared in setup.cfg, so they are what `pip install`
will enforce. Development is currently done on Python 3.12.

If you get _image DLL errors from pillow when trying to load matplotlib.pyplot, 
try using pip to reinstall pillow using `pip install -U pillow`.

It is also highly recommended to install the jupyter package, which includes 
ipython and the necessary libraries to use jupyter lab.

Installing Planktos
~~~~~~~~~~~~~~~~~~~

Once these are installed, Planktos can be installed from source using `pip` on 
Python >= 3.8 from the Planktos directory. Navigate to the Planktos directory in 
a terminal and use the command: ::

    pip install .

Non-optional dependencies (other than FFmpeg) should automatically be installed.

Planktos is still in active development and updates occur often. You should 
therefore pull the source repo often and then reinstall using the same command. 
To avoid needing to reinstall each time you pull the repo, you can instead 
install Planktos in "editable" mode (requires pip version >= 21.1): ::

    pip install -e .

Planktos can then be imported like any other Python package from any directory.
Either way, uninstall with: ::

    pip uninstall planktos

**Once you have installed, verify that things work** by trying to run 
01_basic_2d.py in the examples folder. If it crashes, see the Dependencies 
section above for troubleshooting.

Getting started
---------------

If you use this software in your research, please cite it via the following paper: 

Strickland, W.C., Battista, N.A., Hamlet, C.L., Miller, L.A. (2022), 
Planktos: An agent-based modeling framework for small organism movement and 
dispersal in a fluid environment with immersed structures. 
*Bulletin of Mathematical Biology*, 84(72). 

A suggested BibTeX entry is included in the file 
:download:`Planktos.bib <../Planktos.bib>`.

There are several working examples in the examples folder. Start with
01_basic_2d.py and 02_recording_and_3d.py, which are annotated minimal simulations.
03_ind_var.py demonstrates individual variation between agents, and
04_agent_behavior.py, 05_ode_gen.py, 13_vicsek_model_2d.py, and
14_vicsek_model_3d.py demonstrate subclassing of the apply_agent_model method
for user-defined agent behavior. 12_poisson_search.py implements an intermittent
search strategy via Poisson process state switching.

Several examples show how to import vertex data (from IB2d and IBAMR),
automatically create immersed boundaries out of this data, and then simulate
agent movement with these meshes as solid boundaries which the agents respect:
06_ib2d_ibmesh.py and 08_ib2d_sticky.py in 2D, 07_IBAMR_ibmesh.py using VTK data
obtained from IBAMR (pulled from the tests/IBAMR_test_data folder), and
10_sticky_seafan_3d.py in 3D. In particular, 09_ib2d_mvbnd_sticky.py is the
showcase for **2D moving immersed boundaries**; it requires externally
downloaded data, so see the file header for the link. Finally,
11_produce_ftle_2d.py demonstrates FTLE computation. 07_IBAMR_ibmesh.py and
10_sticky_seafan_3d.py also demonstrate domain tiling, which builds an array of
cylinders out of one.

More examples will be added as functionality is added. To run any of these
examples, change your working directory to the examples directory and then run
the desired script.

An important note about immersed boundary meshes: it is assumed that segments
of the boundary do not cross except at vertices. This is to keep computational
speed up and numerical complexity down. So, especially if you are auto-creating
boundaries from vertex data, be sure and check that boundary segments are not
intersecting each other away from specified vertices! A quick way to do this is
to call Environment.plot_envir() after the mesh import is done to zoom in and 
visually check that the boundary formed correctly and doesn't cross itself in 
unexpected ways. There is also a method of the Environment class called
add_vertices_to_static_2D_ibmesh which will add vertices at all 2D mesh crossing points,
however it's use is discouraged because it results in complex vertices that 
attach more than two mesh segments and leftover segments that do not contribute 
to the dynamics at all. Do not expect meshes resulting from this method to have 
undergone rigorous testing, and running the method will add significant 
computational overhead due to the need to search for collisions with each 
additional line segment. Finally, the mesh must lie inside the domain. It may
touch a noflux or zero boundary (w.r.t. agents), but not a periodic one; moving
agents raises a ValueError otherwise.

Research that utilizes this framework can be seen in:  

- Ozalp, Miller, Dombrowski, Braye, Dix, Pongracz, Howell, Klotsa, Pasour, 
  Strickland (2020). Experiments and agent based models of zooplankton movement 
  within complex flow environments, *Biomimetics*, 5(1), 2.

Overview
--------

Currently, Planktos has built-in capabilities to load either time-independent or
time-dependent 2D or 3D fluid velocity data specified on a rectilinear grid. It
reads legacy VTK as written by IB2d and IBAMR, OpenFOAM's VTK exports
(``foamToVTK``), VTK XML image and rectilinear-grid series (``.vti``/``.vtr``,
with or without a ParaView ``.pvd`` index), COMSOL exports (VTK XML ``.vtu``, or
COMSOL's text grid format), and NetCDF.
A few analytical 1D flow fields are also available and can be
generated in either 2D or 3D environments; these include Brinkman flow, two layer
channel flow, and canopy flow. A periodic domain can also be tiled, with its
immersed mesh, without copying the fluid data. Mesh data must be time-invariant
in 3D but can be time-varying in 2D. They are loaded via
IB2d/IBAMR-style vertex data (2D) or via stl file in 3D. An stl file that is a
straight extrusion, as a 2D simulation's geometry usually is, can also be used
with 2D fluid data: it is reduced to the outline it was extruded from.
More (open source) formats may be considered if requested. Mesh data must lie
inside the domain, touching only noflux or zero boundaries; this is checked when
agents move.

Time-dependent fluid data, 3D especially, is often too large to hold in memory.
Every fluid reader therefore takes an ``INUM`` argument. By default the whole
dataset is loaded; an integer instead keeps only a sliding window of time points
in memory and loads more from storage as the simulation advances. The price is
interpolation in time, which becomes linear rather than cubic -- see
:ref:`inum-tradeoff` for the tradeoff and what it was measured to cost.

For agents, there is support for individual variation though a pandas Dataframe 
property of the Swarm class (Swarm.props). Individual agents have access to the 
local flow field through interpolation of the spatial-temporal fluid velocity grid. 
Specifically, Planktos interpolates linearly in space, and in time with a cubic
spline when the whole dataset is in memory or linearly when it is streamed. In addition to more custom behavior, an Ito SDE solver 
(Euler-Maruyama method) is included for movement specified as an SDE of the type 

.. math::
    dX_t = \mu dt + \sigma dW_t 

and inertial particle behavior for dynamics described by the linearized 
Maxey-Riley equation [1]_. These two may be combined, and other, user-supplied 
ODEs can also be fed into the drift term of the Ito SDE. Finally, agents will
treat immersed boundary meshes as solid barriers. The way an agent responds upon
encountering a mesh is configurable per Swarm via the ``ib_condition`` parameter,
and per move via ``move(..., ib_collisions=...)``:

* ``'sliding'`` (the default): there is no flux normal to the boundary, and any
  remaining movement for that step is projected onto the mesh. This is a
  recursive vector projection, so an agent that is slid into a further boundary
  is handled correctly.
* ``'sticky'``: the agent stops at the point of intersection for that step.
  Sticky interactions are supported on moving boundaries as well as static ones.
* ``None``: immersed boundaries are ignored entirely.

Elastic boundary conditions are not currently supported. Both concave and convex
mesh joints are handled, and pains have been taken to make the projection
algorithm as numerically stable as possible.

Collision detection is the main runtime bottleneck when immersed meshes are
present, and it can optionally be parallelized across agents. Attach any worker
pool exposing a ``.map`` method (``multiprocessing.Pool``,
``concurrent.futures.ProcessPoolExecutor``, or ``ThreadPoolExecutor``) to a Swarm
via the ``pool`` parameter. The default of ``None`` runs serially and reproduces
the unparallelized behavior exactly. Parallelization is mainly beneficial for the
expensive moving-boundary case; for cheap static-mesh collisions the per-agent
dispatch overhead can outweigh the work, so benchmark before relying on it.

Multiple agent species (Swarms) may share a single Environment. Advance them
together with ``Environment.move_swarms``; calling ``Swarm.move`` directly raises
once there is more than one Swarm, since a single Swarm cannot advance the
environment clock while the others stand still. ``move_swarms`` moves the Swarms
simultaneously: every Swarm's agent model sees the others as they were at the
start of the time step, and every ``after_move`` sees them all where the step
ended. Each Swarm keeps its own agent model, properties, history and immersed
boundary condition, so different species can use entirely different behaviors,
and a new Swarm can join a running simulation at any time, its history starting
when it does. There is no built-in mechanism for agents in one Swarm to sense or
interact with agents in another; a subclass can reach the other Swarms through
``self.envir.swarms`` and implement this itself. Each Swarm plots on its own --
plotting multiple Swarms together on the same axes is not yet implemented (see
`issue #49 <https://github.com/mountaindust/Planktos/issues/49>`_), and
``Environment.record(plot_all=...)`` needs a recording of a single Swarm.
Recording captures every Swarm by default. When reading a recording back, address
Swarms by index, as every Swarm has the same default name, and note that
``restore`` can rebuild a Swarm subclass only if it can import it, so define
subclasses in a module rather than in the script that runs the simulation.

The number of agents in a Swarm is fixed when it is created, but which of them
are in the domain can change. ``Swarm.retire`` takes agents out of the domain,
as leaving through a boundary does -- e.g. agents captured by an immersed
structure -- and ``Swarm.release`` brings agents that are out of the domain back
in at given positions. Together they model a population that changes, such as a
continuous inflow through a boundary: create the Swarm with as many agents as
are ever in the domain at once, retire the ones that have not arrived yet, and
release rows as agents arrive, reusing the rows of agents that have left. Call
both from ``after_move`` when recording.

Beyond simulation, some analysis tools are available. Vorticity of the velocity
field can be computed, saved, and plotted via ``Environment.get_vorticity``,
``save_2D_vorticity``, and ``plot_2D_vort``.
Finite-time Lyapunov exponent fields are computed with
``Environment.calculate_FTLE`` and drawn with ``plot_2D_FTLE``. Forward-time FTLE
can be calculated for tracer particles, for user-supplied equations of motion
(including inertial particles), or for arbitrary agent behavior given by a Swarm
subclass; backward-time FTLE, requested with ``backward=True``, is supported for
tracer particles only. FTLE calculations respect static immersed boundaries, but
moving meshes are not supported.

Single-time and animation plotting of results is available in 2D and 3D.
``Swarm.plot_all`` animates a completed run, saving it to a movie file if given
a filename. Its timing is set by two independent quantities: ``fps``, the frames
per second of the video (how *smooth* it is), and ``playback_rate``, the seconds
of simulated time per second of video (how *fast* it plays). The default
``playback_rate=1`` is real time, taking simulated time to be in seconds as it
is throughout Planktos. Frames are placed ``playback_rate/fps`` apart in
simulated time, each showing the recorded state nearest to it. When
``playback_rate/fps`` is smaller than the time between recorded states
(the timestep ``dt``, unless a recording keeps only every *k*-th step), states
repeat across frames, with a warning: the movie keeps its speed, but its motion
steps once per recorded state. Smooth slow motion therefore calls for a smaller
``dt``, not a higher ``fps``. Passing an explicit list of state indices as
``frames`` overrides this selection.

A run can also be streamed to disk as it proceeds, with ``Environment.record``.
``planktos.load_run`` reads the result back, in the same session or a later
one, and ``RunArchive.restore`` rebuilds the Environment and Swarms from it to
continue the run where it left off. Both ``Swarm.plot`` and ``Swarm.plot_all``
draw the fluid of a recorded run from what the recording wrote, so plotting a
dynamically loaded run does not stream the dataset a second time; nothing needs
adding to the plotting call. See :doc:`api/RunArchive`.

.. [1] Haller, G. and Sapsis, T. (2008). Where do inertial particles go in
   fluid flows? Physica D: Nonlinear Phenomena, 237(5), 573-583.

Workflow
--------

This is outlined in more detail within the tutorial examples, but briefly, the 
following workflow is used to create simulations in Planktos:
1. Create an Environment object and load the fluid velocity data and any 
immersed mesh structures into it. Specify boundary conditions. Verify everything 
looks correct by plotting the environment.
2. Create a class for the agents you would like to simulate by subclassing 
planktos.Swarm. Create a model for your agents by implementing a method within 
your class called apply_agent_model. This method must expect the size of the 
time step as an argument and return the new positions of the agents as given 
by whatever model the user implements within the method. Boundary conditions will 
be automatically handled by Planktos after this method returns and therefore the 
user should NOT set the agent positions manually. apply_agent_model should also 
update agent states in any way necessary for the model. If such an update requires 
knowledge of the agents' final position after boundary interactions, the after_move 
method can be used, which is called only after everything else within the timestep 
has been done.
3. Create a Swarm object from your class and call its move method in a loop to
run the simulation, inside ``with envir.record(...)`` to stream it to disk.
4. Plot the results or export the data to examine elsewhere.