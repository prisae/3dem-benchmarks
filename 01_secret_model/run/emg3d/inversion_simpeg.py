r"""
Secret model: inversion with SimPEG
===================================

A 3D inversion of the noisy CSEM data of the secret model, using emg3d as
forward modeller within the new, modular inversion framework of `SimPEG
<https://simpeg.xyz>`_. The same inversion with pyGIMLi is given in
``inversion_pygimli.py``. Both follow the examples in the `emg3d gallery
<https://emsig.xyz/emg3d-gallery/gallery/inversion>`_, which are smaller and
therefore a better start.

Everything that does not depend on SimPEG is in ``iemg3d.py``: data, meshes,
the emg3d simulation with its derivatives, figures, and result files. Here is
what is specific to SimPEG: the connection to emg3d, the regularization, and
the inversion.

.. warning::

    The new inversion framework is **not stable yet**. It is under development
    in the repository `simpeg/inversion-design-ideas
    <https://github.com/simpeg/inversion-design-ideas>`_, and will eventually
    land in SimPEG. Its interface can change at any time. This example was
    written with version ``v0.0.1``.

"""
import iemg3d  # First, as it sets the number of threads

import warnings

import emg3d
import numpy as np
import inversion_ideas as ii
from IPython.display import display
from scipy.sparse import diags_array
from scipy.sparse.linalg import LinearOperator

# We limit the conjugate gradient iterations on purpose, no need for a warning.
warnings.filterwarnings('ignore', message='Conjugate gradient',
                        category=ii.errors.ConvergenceWarning)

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
# cells below the surface, which keeps the resistivities positive. Here, emg3d
# takes the logarithm, including the chain rule, through its ``mapping``; in
# the pyGIMLi example, pyGIMLi does. We start from 100 Ωm.

grid = iemg3d.model_grid(cfg['width'])
res_start = iemg3d.start_model(grid, 100)

forward = iemg3d.Forward(
    iemg3d.create_simulation(
        survey, grid, res_start, mapping='LnResistivity', workers=WORKERS),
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
# emg3d as a simulation of the framework
# --------------------------------------
#
# A simulation in the framework needs the number of parameters and data, a
# ``__call__`` that returns the predicted data, and a ``jacobian``. We do not
# compute the Jacobian, but wrap its products with vectors, which
# ``iemg3d.Forward`` provides, in a ``LinearOperator``.


class Simulation(ii.base.Simulation):
    """Simulation of the inversion framework using emg3d."""

    def __init__(self, forward):
        """Store the forward operator."""
        self.forward = forward

    @property
    def n_params(self):
        """Number of free parameters."""
        return self.forward.n_params

    @property
    def n_data(self):
        """Number of data (real and imaginary parts)."""
        return self.forward.n_data

    def __call__(self, model):
        """Return the predicted data."""
        return self.forward(model)

    def jacobian(self, model):
        """Return the Jacobian of this model as a linear operator."""
        model = model.copy()

        def matvec(vector):
            self.forward.update(model)
            return self.forward.jvec(vector)

        def rmatvec(vector):
            self.forward.update(model)
            return self.forward.jtvec(vector)

        return LinearOperator(
            shape=(self.n_data, self.n_params),
            matvec=matvec,
            rmatvec=rmatvec,
            dtype=np.float64,
        )


simulation = Simulation(forward)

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
# Regularization
# --------------
#
# We minimize
#
# .. math::
#
#     \phi(m) = \phi_d(m) + \beta\,\phi_m(m) ,
#
# where :math:`\phi_d` is the data misfit and :math:`\phi_m` the
# regularization: the flatness in all directions, and a very small part of
# smallness (closeness to the starting model).
#
# The regularization of each cell is weighted with the square root of its
# sensitivity, as in the gallery. There, the sensitivity is computed exactly,
# with one ``jtvec`` per datum, which is not feasible here; we estimate it with
# twelve random vectors (see ``iemg3d.hessian_diagonal``).

diagonal = iemg3d.hessian_diagonal(forward, m0, d_std)
weights = iemg3d.sensitivity_weights(
    diagonal, grid.cell_volumes[forward.active])

regularization = ii.create_tikhonov_regularization(
    grid, active_cells=forward.active, cell_weights=weights,
    reference_model=m0, alpha_s=1e-6, alpha_x=1.0, alpha_y=1.0, alpha_z=1.0)

###############################################################################
# Inversion
# ---------
#
# One Gauss-Newton step per :math:`\beta`, which is then divided by three. The
# starting :math:`\beta` is relative to the ratio of the traces of the two
# Hessians, :math:`2J^TW^TWJ` and the one of the regularization.
#
# Each step is solved with at most twelve iterations of the conjugate gradient
# method. The diagonal of the Hessian, which we have from the sensitivity, is a
# good preconditioner. The inversion stops when the data are fitted within
# their errors, :math:`\chi = \phi_d/N < 1`, or after eight iterations.

data_misfit = ii.DataMisfit(d_obs, d_std, simulation)

diagonal_reg = regularization.hessian(m0).diagonal()
beta_start = 30*2*diagonal.sum()/diagonal_reg.sum()
beta = ii.hyperparams.CooledMultiplier(beta_start, cooling_factor=3)
preconditioner = diags_array(1/(2*diagonal + beta_start/8*diagonal_reg))

inversion = ii.Inversion(
    data_misfit + beta*regularization,
    m0,
    minimizer=ii.minimize.GaussNewtonConjugateGradient(
        maxiter=1, cg_rtol=0.1, cg_kwargs={'maxiter': 12}),
    minimizer_kwargs={'preconditioner': preconditioner},
    directives=[beta.update],
    stopping_criterion=ii.conditions.ChiTarget(data_misfit),
    max_iterations=8,
    log=False,
)

# Run the inversion; every iteration is printed and saved
progress = iemg3d.Progress(
    f"simpeg_{MODEL}", forward, d_obs, d_std, cfg, guard)
for model in inversion:
    progress(model)

###############################################################################
# Results
# -------
#
# Depth slices (black: sources) and sections. Do not interpret the model below
# about 1 km: the sensitivity is low there, and the regularization stretches
# the structures downwards.

res = forward.resistivity(inversion.model)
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
# <https://nbviewer.org/github/3dem-connect/3dem-benchmarks/blob/edit/01_secret_model/run/emg3d/inversion_simpeg.ipynb>`_.

LABEL = '02_01_2027_CSEM_start100_simpeg'  # Name of the fine result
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

predicted = forward(inversion.model)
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
    iemg3d.export(f"simpeg_{MODEL}", LABEL, WORKERS)

###############################################################################

emg3d.Report(['inversion_ideas', 'simpeg'])
