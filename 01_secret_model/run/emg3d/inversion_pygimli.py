r"""
Secret model: inversion with pyGIMLi
====================================

A 3D inversion of the noisy CSEM data of the secret model, using emg3d as
forward modeller within the inversion framework of `pyGIMLi
<https://www.pygimli.org>`_. The same inversion with SimPEG is given in
``inversion_simpeg.py``. Both follow the examples in the `emg3d gallery
<https://emsig.xyz/emg3d-gallery/gallery/inversion>`_, which are smaller and
therefore a better start.

Everything that does not depend on pyGIMLi is in ``iemg3d.py``: data, meshes,
the emg3d simulation with its derivatives, figures, and result files. Here is
what is specific to pyGIMLi: the connection to emg3d, the regularization, and
the inversion.

"""
import iemg3d  # First, as it sets the number of threads

import emg3d
import numpy as np
import pygimli as pg
from IPython.display import display

pg.setThreadCount(1)  # The parallelization is over sources and frequencies

###############################################################################
# Coarse, fine, or all
# --------------------
#
# The switch between three inversions:
#
# - **coarse**: 4, 16, 64 Hz; every second station; cells of 200 m; modelling
#   error of 10 % for E and 5 % for B.
# - **fine**: 1, 4, 16, 64 Hz; all stations; cells of 100 m; modelling error of
#   5 % for E and B.
# - **all**: as fine, but with all 21 frequencies from 1 to 1024 Hz.
#
# The saved notebook is the coarse one. The run times and the required memory
# are in the README.

MODEL = 'coarse'  # 'coarse', 'fine', or 'all'
WORKERS = 6       # Parallel solves, about 1 GB each

cfg = iemg3d.settings(MODEL)
iemg3d.persistent_pool(WORKERS)       # Keep the worker processes alive
guard = iemg3d.MemoryGuard(limit=cfg['memory'])  # Stops if it needs more
cfg

###############################################################################
# Data
# ----
#
# ``create_survey`` reads the noisy data and converts them to the units and
# signs of emg3d.
#
# - The **standard deviation** is the error of the data file plus 5-10 % of the
#   amplitude, for the errors of our modelling. It is set for each datum, so
#   the survey shows no ``noise_floor`` and no ``relative_error``.
# - **Excluded** are data with an amplitude of less than half their error in
#   the file, as emg3d does it for synthetic data, and data closer than 300 m
#   to the wire.
#
# **Topography is neglected**: the surface is flat, at z = 0. The topography
# varies by 70 m in the survey area and changes the data by 1-3 %
# (``iemg3d.topography_effect``), which is less than their errors. Only the
# final model is draped on it, for the 3D view and the result files.

survey = iemg3d.create_survey(
    cfg['frequencies'], every=cfg['every'], floor_e=cfg['floor_e'],
    floor_b=cfg['floor_b'])
survey

###############################################################################
# The observed amplitudes of one source and frequency (black: sources).

fig = iemg3d.plot_survey(survey)

###############################################################################
# Model and emg3d simulation
# --------------------------
#
# emg3d computes the fields not on the mesh of the inversion, but on a finer
# one for each frequency. In the survey area, its cells are 100 m wide and 25 m
# high below 200 Hz, and 50 m wide and 12.5 m high above. It extends far beyond
# the survey area, as the fields decay slowly in the air and along the surface.
#
# We invert for the logarithm of the resistivity, :math:`m = \ln\rho`, of the
# cells below the surface, which keeps the resistivities positive. Here,
# pyGIMLi takes the logarithm, including the chain rule, so emg3d works with
# resistivities; in the SimPEG example, emg3d does. We start from 100 Ωm.

grid = iemg3d.model_grid(cfg['width'])
res_start = iemg3d.start_model(grid, 100)

forward = iemg3d.Forward(
    iemg3d.create_simulation(
        survey, grid, res_start, mapping='Resistivity', workers=WORKERS),
    res_start,
)

# Starting model, data, and standard deviation as real vectors
m0 = forward.to_vector(res_start)
d_obs = forward.to_real(survey.data.observed.data)
d_std = np.tile(survey.standard_deviation.data[forward.finite], 2)

print(f"{forward.n_data} data, {forward.n_params} parameters")

###############################################################################
# The inversion mesh, and the distinct computational meshes.

print("Inversion mesh")
display(grid)
for mesh, frequencies in iemg3d.distinct_meshes(survey):
    names = ", ".join(f"{f:g}" for f in frequencies)
    print(f"Computational mesh for {names} Hz")
    display(mesh)

###############################################################################
# The starting model on the computational mesh of 16 Hz, in the survey area.
# The whole mesh is much larger, so that the fields are small at its boundary.

fig = iemg3d.plot_slicer(
    *iemg3d.computational_model(forward, 'Tx1', 'f16'),
    title='Starting model on the computational mesh of 16 Hz',
    mesh_lines=True)

###############################################################################
# emg3d as a forward operator
# ---------------------------
#
# A forward operator in pyGIMLi needs a ``response``, which returns the
# predicted data, and a Jacobian. We do not compute the Jacobian, but wrap its
# products with vectors, which ``iemg3d.Forward`` provides, in a matrix class
# with the methods ``mult`` and ``transMult``.
#
# - **Scaling**: pyGIMLi needs data with values around 1. With values as small
#   as the ones in V/m it underestimates the misfit and stops too early. We
#   divide the data by their standard deviation, which also brings E and H to
#   the same scale. The standard deviation of the scaled data is 1.
# - **Fewer computations**: at the beginning of each step, pyGIMLi multiplies
#   the Jacobian with a vector of zeros, and it computes the gradient twice. We
#   catch both, as each product takes several seconds to a minute.


class Jacobian(pg.Matrix):
    """Products with the Jacobian of the scaled data, computed with emg3d."""

    def __init__(self, forward, std):
        """Store the forward operator and the standard deviation."""
        super().__init__()
        self.forward = forward
        self.std = std
        self.last = None  # Input and output of the last transMult

    def rows(self):
        """Number of data (real and imaginary parts)."""
        return self.forward.n_data

    def cols(self):
        """Number of free parameters."""
        return self.forward.n_params

    def mult(self, vector):
        """Jacobian times vector."""
        vector = np.array(vector)
        if not vector.any():
            return np.zeros(self.rows())
        return self.forward.jvec(vector)/self.std

    def transMult(self, vector):
        """Transposed Jacobian times vector."""
        vector = np.array(vector)
        if self.last is None or not np.allclose(
                vector, self.last[0], rtol=1e-12, atol=0):
            self.last = vector, self.forward.jtvec(vector/self.std)
        return self.last[1]


class ForwardOperator(pg.Modelling):
    """Forward operator of pyGIMLi using emg3d."""

    def __init__(self, forward, std, mesh):
        """Forward operator of iemg3d, standard deviation, pyGIMLi mesh."""
        super().__init__()
        self.forward = forward
        self.std = std
        self.setMesh(mesh)  # Used for the regularization
        self.jac = Jacobian(forward, std)
        self.setJacobian(self.jac)

    def response(self, model):
        """Return the predicted data, divided by the standard deviation."""
        return self.forward(model)/self.std

    def createJacobian(self, model):
        """Nothing to create, but the fields have to be up to date."""
        self.forward.update(model)
        self.jac.last = None


# The cells below the surface (marker 1) are free; the air (marker 0) is
# background, which is not part of the inversion.
mesh = pg.createGrid(x=grid.nodes_x, y=grid.nodes_y, z=grid.nodes_z)
mesh.setCellMarkers(forward.active.astype(int))

fop = ForwardOperator(forward, d_std, mesh)
fop.setRegionProperties(0, background=True)

###############################################################################
# Check the Jacobian
# ~~~~~~~~~~~~~~~~~~
#
# The two products must be consistent, :math:`w^T(Jv) = v^T(J^Tw)`, and agree
# with the finite difference of the data of two models. Differences of about
# 1 % come from the tolerances of the solver, which are loose to save time;
# with tight ones, the first two numbers agree to five digits. The gradient of
# the inversion is computed with a tighter tolerance than this test.

iemg3d.check_jacobian(forward, m0, d_std)

###############################################################################
# Regularization and inversion
# ----------------------------
#
# We minimize
#
# .. math::
#
#     \phi(m) = \phi_d(m) + \lambda\,\phi_m(m) ,
#
# where :math:`\phi_d` is the data misfit and :math:`\phi_m` the
# regularization, with a Gauss-Newton scheme and a line search. We use typical
# settings of pyGIMLi, as in the emg3d gallery, and do not try to reproduce the
# SimPEG example:
#
# - The regularization is the first derivative (``cType=1``) in all directions,
#   the differences between neighbouring cells. Different from the SimPEG
#   example, it considers neither the size of the cells nor their sensitivity.
# - The resistivities are limited to 1-10,000 Ωm; pyGIMLi then uses a
#   logarithmic transform with these bounds. The limits are wide, they only
#   exclude unrealistic values.
# - :math:`\lambda` starts at 30, and is multiplied with 0.6 after each step.
# - Each step is solved with at most ten iterations of the conjugate gradient
#   method.
# - The inversion stops when the data are fitted within their errors,
#   :math:`\chi^2 = \phi_d/N \le 1`, when the objective function decreases by
#   less than 1 %, or after 30 iterations.

inversion = pg.Inversion(fop=fop)
inversion.inv.setMaxCGLSIter(10)
inversion.setRegularization(1, cType=1, limits=[1, 10000])
fop.regionManager()  # Applies the region properties

# Every iteration is printed and saved
progress = iemg3d.Progress(
    f"pygimli_{MODEL}", forward, d_obs, d_std, cfg, guard)
inversion.setPostStep(
    lambda i, inv: progress(inv.model, np.array(inv.response)*d_std))

model = np.array(inversion.run(
    d_obs/d_std,
    absoluteError=np.ones(d_obs.size),
    startModel=m0,
    isReference=True,  # Starting model is also the reference model
    lam=30,
    lambdaFactor=0.6,
    maxIter=30,
    verbose=False,
))

###############################################################################
# Results
# -------
#
# Depth slices (black: sources) and sections. Do not interpret the model below
# about 1 km: the sensitivity is low there, and the regularization stretches
# the structures downwards.

res = forward.resistivity(model)
fig = iemg3d.plot_model(grid, res)

###############################################################################
# The same model in the 3D slicer. If you run the notebook, you can scroll over
# a slice to move through the model.

fig = iemg3d.plot_slicer(
    grid, res, title='Inversion result', x=-700, y=200, z=-350)

###############################################################################
# 3D view
# ~~~~~~~
#
# The model draped on the topography, down to 1 km depth. The shape of the
# bodies depends on the two thresholds. The buttons switch between this run and
# the fine result; a click on the legend hides a part.
#
# GitHub does not show interactive figures: open the notebook in Jupyter or in
# `nbviewer
# <https://nbviewer.org/github/3dem-connect/3dem-benchmarks/blob/edit/01_secret_model/run/emg3d/inversion_pygimli.ipynb>`_.

LABEL = '02_01_2027_CSEM_start100_pygimli'  # Name of the fine result
if MODEL == 'all':
    LABEL += '_all'

models = {f"This run ({MODEL})": iemg3d.drape(grid, res)}
fine = iemg3d.EXPORT/f"{LABEL}.vts"
if MODEL == 'coarse' and fine.exists():
    models['Fine'] = iemg3d.read_model(fine)
iemg3d.show_3d(iemg3d.view_3d(models))

###############################################################################
# Data fit
# ~~~~~~~~
#
# RMS for each component and frequency, and the data along one line.

predicted = forward(model)
iemg3d.print_rms(
    iemg3d.rms_table(forward, predicted, d_obs, d_std), cfg['frequencies'])

fig = iemg3d.plot_data_fit(
    forward,
    {'Starting model': (forward(m0), 'C7:'), 'Inversion': (predicted, 'C3-')},
    d_obs, d_std)

###############################################################################
# Result files
# ~~~~~~~~~~~~
#
# The coarse model is not written to ``inversion_results/emg3d``.

if MODEL != 'coarse':
    iemg3d.export(f"pygimli_{MODEL}", LABEL, WORKERS)

###############################################################################

emg3d.Report(['pygimli', 'pgcore'])
