"""
Inversion with emg3d: the parts that do not depend on the inversion framework
=============================================================================

Helper functions for the CSEM inversion of the 3D-EM Connect secret model with
emg3d as forward modeller. They are used by both examples,

- ``inversion_simpeg.py``: SimPEG(emg3d), and
- ``inversion_pygimli.py``: pyGIMLi(emg3d),

which only contain what is specific to SimPEG and pyGIMLi. This file is to be
imported, it does nothing if it is run.

Contents:

1. Settings: the coarse, the fine, and the all inversion
2. Data and survey
3. Meshes, models, and emg3d simulation
4. Forward operator: predicted data, and products with the Jacobian
5. Helpers for the inversion: sensitivity, RMS, progress
6. Checks: half-space, Jacobian, topography, synthetic model
7. Figures
8. Result files
9. Resources: worker processes and memory

**Coordinates.** x is east, y is north, z is up, in metres from the origin of
the survey.

**Flat surface.** The topography is neglected: the surface is flat at z=0, and
z is the negative depth below the topography. The topography varies by 70 m in
the survey area and changes the data by 1-3 % (:func:`topography_effect`),
which is less than the errors. It is only used to drape the final model.

**Units.** Data are in V/m (E) and A/m (H), with the signs of emg3d;
resistivities are in Ohm.m.

"""
import atexit
import json
import os
import threading
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# One thread per process, as we run several solves in parallel. This has to be
# set before numba and NumPy are loaded, so import iemg3d before them.
for _name in ['NUMBA_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS']:
    os.environ.setdefault(_name, '1')

import emg3d  # noqa: E402
import matplotlib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import psutil  # noqa: E402
from emg3d import _multiprocessing  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from scipy.constants import mu_0  # noqa: E402
from scipy.interpolate import RegularGridInterpolator  # noqa: E402
from scipy.sparse import csr_array, eye_array  # noqa: E402

# Folders
HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent/'data'                          # Benchmark data
RESULTS = HERE/'results'                                  # Every iteration
EXPORT = HERE.parent.parent/'inversion_results'/'emg3d'   # Final results

# Survey
ORIGIN = np.array([500000.0, 331593.1795450])  # UTM 31N
LENGTH = 3000.0       # The data are normalized by the length of the wires (m)
SRC_DEPTH = 0.1       # Sources and receivers are just below the surface (m)
REC_DEPTH = 1.0
RES_AIR = 1e8

# For each component: the types of the real and the imaginary part in the data
# file, the factor from the file to V/m or A/m, and azimuth and dip.
#
# Signs: emg3d computes H from curl E = i w mu H, in coordinates with z up.
# With its time dependence exp(iwt), this is minus the physical H (as if z was
# down; see "coordinate system" in the gallery of empymod). Bx and By of the
# data are the physical fields (east, north), hence the minus. Bz of the data
# is positive *downwards*, contrary to the README of the benchmark (up), so its
# two minus signs cancel.
#
# The data alone confirm it: with Bx and By east and north, the energy flux
# E x H points into the ground at all stations; and Bz from the curl of the
# measured Ex and Ey (Faraday's law) has the opposite sign of the Bz data.
COMPONENTS = {
    'Ex': ((1, 2), LENGTH, 0, 0),
    'Ey': ((3, 4), LENGTH, 90, 0),
    'Bx': ((11, 12), -LENGTH/mu_0, 0, 0),
    'By': ((13, 14), -LENGTH/mu_0, 90, 0),
    'Bz': ((15, 16), LENGTH/mu_0, 0, 90),
}


###############################################################################
# 1. Settings
# -----------

SETTINGS = {
    # Small enough to play with
    'coarse': {
        'frequencies': [4, 16, 64],     # Hz
        'every': 2,                     # Every n-th station of a line
        'width': 200,                   # Horizontal cell width, inversion (m)
        'floor_e': 0.10,                # Modelling error, relative to the
        'floor_b': 0.05,                # amplitude of E and B
        'memory': 12,                   # Stop above this memory (GB)
    },
    # The results in inversion_results/emg3d
    'fine': {
        'frequencies': [1, 4, 16, 64],
        'every': 1,
        'width': 100,
        'floor_e': 0.05,
        'floor_b': 0.05,
        'memory': 16,
    },
    # All frequencies of the data
    'all': {
        'frequencies': [1, 1.4142136, 2, 2.8284271, 4, 5.6568542, 8, 11.313708,
                        16, 22.627417, 32, 45.254834, 64, 90.509668, 128,
                        181.01934, 256, 362.03867, 512, 724.07734, 1024],
        'every': 1,
        'width': 100,
        'floor_e': 0.05,
        'floor_b': 0.05,
        'memory': 30,
    },
}


def settings(name):
    """Return the settings of the 'coarse', 'fine', or 'all' inversion.

    Only the data selection, the modelling error, and the inversion mesh
    differ. The computational mesh of a frequency is always the same, so the
    coarse inversion is not less accurate, it just resolves less.

    Parameters
    ----------
    name : {'coarse', 'fine', 'all'}
        Which inversion.

    Returns
    -------
    settings : dict
        A copy of ``SETTINGS[name]``, so it can be modified.

    """
    if name not in SETTINGS:
        raise ValueError(f"Model must be one of {list(SETTINGS)}, not {name}.")
    return SETTINGS[name].copy()


###############################################################################
# 2. Data and survey
# ------------------

def _read_zip(path, suffix):
    """Return {name: text} of the files with this suffix in a zip file."""
    with zipfile.ZipFile(path) as z:
        return {n: z.read(n).decode() for n in sorted(z.namelist())
                if n.endswith(suffix) and '__MACOSX' not in n}


def read_emdata(path=DATA/'csem'/'csem_noisy_v1.zip'):
    """Read an ``emdata`` file, and convert it to the units and signs of emg3d.

    An ``emdata`` file consists of blocks, each with a title that ends with the
    number of its rows. The rows of the data block are: type (component, real
    or imaginary), frequency, source, receiver, value, error.

    Parameters
    ----------
    path : str or Path
        Zip file which contains the ``emdata`` file. By default the noisy CSEM
        data of the benchmark; also our result files have this format.

    Returns
    -------
    frequencies : ndarray
        Frequencies (Hz).
    xy : ndarray of shape (nrec, 2)
        Coordinates of the receivers (m).
    data : dict
        {component: (data, error)}, both of shape (nsrc, nrec, nfreq). Data are
        complex; the errors are the standard deviation of the real part, which
        is the same as the one of the imaginary part. Missing errors are NaN.

    """
    lines = next(iter(_read_zip(path, '.emdata').values())).splitlines()

    def block(title, skip):
        """Rows of a block, which start `skip` lines after the title."""
        i = next(k for k, line in enumerate(lines) if line.startswith(title))
        n = int(lines[i].split()[-1])
        return [line.split() for line in lines[i+skip:i+skip+n]]

    frequencies = np.array([float(r[0]) for r in
                            block('# CSEM Frequencies', 1)])
    xy = np.array([r[:2] for r in block('# CSEM Receivers', 2)], dtype=float)
    rows = np.array(block('# Data', 2), dtype=float)

    data = {}
    for comp, (types, factor, _, _) in COMPONENTS.items():
        values = np.zeros((4, len(xy), frequencies.size), dtype=complex)
        errors = np.full(values.shape, np.nan)
        for typ, unit in zip(types, (1, 1j)):  # Real, imaginary
            r = rows[rows[:, 0] == typ]
            ind = tuple((r[:, k] - 1).astype(int) for k in (2, 3, 1))
            values[ind] += unit*factor*r[:, 4]
            errors[ind] = abs(factor)*r[:, 5]
        data[comp] = values, errors

    return frequencies, xy - ORIGIN, data


def read_wires():
    """Return the end points (x0, x1, y0, y1) of the four source wires (m)."""
    wires = [np.array(text.split(), float).reshape(-1, 3)
             for text in _read_zip(DATA/'csem'/'tx.zip', '.dat').values()]
    return [(w[0, 0], w[-1, 0], w[0, 1], w[-1, 1]) for w in wires]


def read_topography():
    """Return a function that gives the elevation (m) at x, y.

    Linear interpolation of the digital elevation model of the benchmark around
    the survey; constant outside. The simulations use a flat surface, the
    topography is only used for the result files, the 3D view, and for the
    check :func:`topography_effect`.
    """
    text = next(iter(_read_zip(DATA/'topo.zip', '.asc').values()))
    lines = text.splitlines()
    head = {k: float(v) for k, v in (line.split() for line in lines[:6])}
    dem = np.loadtxt(lines[6:])[::-1]  # The file starts in the north

    x = head['xllcorner'] - ORIGIN[0] + head['cellsize']*np.arange(
        dem.shape[1])
    y = head['yllcorner'] - ORIGIN[1] + head['cellsize']*np.arange(
        dem.shape[0])
    ix, iy = abs(x) < 4500, abs(y) < 4500
    x, y, dem = x[ix], y[iy], dem[np.ix_(iy, ix)].T
    assert dem.min() > 0  # No missing values

    interpolator = RegularGridInterpolator((x, y), dem)

    def elevation(px, py):
        return interpolator((np.clip(px, *x[[0, -1]]),
                             np.clip(py, *y[[0, -1]])))

    return elevation


def wire_offset(xy, wire):
    """Return the shortest distance of points to a wire (m).

    Parameters
    ----------
    xy : ndarray of shape (n, 2)
        Coordinates of the points.
    wire : tuple
        End points of the wire, (x0, x1, y0, y1).

    """
    start, end = np.array(wire)[[0, 2]], np.array(wire)[[1, 3]]
    along = end - start
    # Relative position on the wire of its closest point
    t = np.clip((xy - start) @ along/(along @ along), 0, 1)
    return np.linalg.norm(xy - start - t[:, None]*along, axis=1)


def create_survey(frequencies, every=2, floor_e=0.10, floor_b=0.05,
                  min_offset=300.0, min_snr=0.5):
    """Create the emg3d survey with the noisy data of the benchmark.

    The standard deviation is given for each datum,
    :math:`\\sqrt{e^2 + (r|d|)^2}`, and consists of

    - the error :math:`e` of the data file. It is the same for all components
      of a field at a station, about 3.5-5 % of its *total* amplitude plus a
      constant. For a component that is much weaker than the others, this is a
      lot. We therefore set the standard deviation, and not the ``noise_floor``
      and ``relative_error`` of emg3d, which are relative to the component; and
    - the error of our modelling (mesh, flat surface), :math:`r`, relative to
      the amplitude of the component.

    Data which are not used are set to NaN; emg3d ignores them. As in emg3d for
    synthetic data (``Survey.add_noise``), these are data

    - closer than ``min_offset`` to the source, where the computational mesh is
      too coarse; and
    - with an amplitude of less than half the noise floor, where the noise
      floor is the error of the data file.

    Parameters
    ----------
    frequencies : list
        Frequencies to use (Hz); they must be in the data.
    every : int
        Use every n-th station of the (north-south) lines.
    floor_e, floor_b : float
        Relative error for the electric and the magnetic data.
    min_offset : float
        Minimum distance to the wire (m).
    min_snr : float
        Minimum ratio of the amplitude to the error of the data file.

    Returns
    -------
    survey : emg3d.Survey
        Sources 'Tx1' to 'Tx4'; frequencies 'f4', 'f16', ...; each component of
        a station is a receiver, e.g., 'Ex-0001', in the order of
        ``COMPONENTS``.

    """
    all_frequencies, xy, data = read_emdata()
    wires = read_wires()
    ifreq = [int(np.argmin(abs(all_frequencies - f))) for f in frequencies]

    # Stations to use: number along the line, from y = -2000 m, every 100 m
    number = np.round((xy[:, 1] + 2000)/100).astype(int)
    use = number % every == 0
    too_close = np.array([wire_offset(xy, w) < min_offset for w in wires])

    observed, std, receivers = [], [], {}
    for comp, (d, e) in data.items():
        electric = comp[0] == 'E'

        # Select and mask
        d, e = d[:, use][:, :, ifreq].copy(), e[:, use][:, :, ifreq]
        d[too_close[:, use]] = np.nan + 1j*np.nan
        d[~(abs(d) >= min_snr*e)] = np.nan + 1j*np.nan
        observed.append(d)

        # Errors
        floor = floor_e if electric else floor_b
        std.append(np.sqrt(e**2 + (floor*np.nan_to_num(abs(d)))**2))

        # Receivers
        Rx = emg3d.RxElectricPoint if electric else emg3d.RxMagneticPoint
        for i in np.flatnonzero(use):
            receivers[f"{comp}-{i+1:04d}"] = Rx(
                (*xy[i], -REC_DEPTH, *COMPONENTS[comp][2:]))

    survey = emg3d.Survey(
        sources={
            f"Tx{i+1}": emg3d.TxElectricDipole((*w, -SRC_DEPTH, -SRC_DEPTH))
            for i, w in enumerate(wires)},
        receivers=receivers,
        frequencies={f"f{all_frequencies[i]:g}": all_frequencies[i]
                     for i in ifreq},
        data=np.concatenate(observed, axis=1),
    )
    survey.standard_deviation = np.concatenate(std, axis=1)
    return survey


def receiver_components(survey):
    """Return the component ('Ex', ...) of each receiver of the survey."""
    return np.array([name.split('-')[0] for name in survey.receivers])


###############################################################################
# 3. Meshes, models, and emg3d simulation
# ---------------------------------------

def model_grid(width=200.0):
    """Return the mesh of the inversion.

    Regular cells in the survey area (4.8 km x 4.8 km), and two wider cells on
    each side. The cells get thicker with depth, from 25 m to 500 m, down to
    2.25 km. One layer of cells is enough for the air, as emg3d extends the
    outermost cells of the model as far as needed.

    Parameters
    ----------
    width : float
        Horizontal cell width in the survey area (m).

    """
    h = np.r_[800, 400, np.full(int(4800/width), width), 400, 800]
    hz = np.r_[25, 25, 50, 50, 50, 50, 75, 75, 100, 100, 100, 150, 150, 200,
               300, 500][::-1]  # From bottom to top
    return emg3d.TensorMesh(
        [h, h, np.r_[hz, 100.0]], origin=(-3600, -3600, -hz.sum()))


def computational_grid(frequency, width=None, dz=None):
    """Return the mesh on which emg3d computes the fields for a frequency.

    The cells are regular in the survey area, and get wider outside. The buffer
    zone around it is such that the fields are small at the boundary; it
    depends therefore on the frequency. The surface is flat and on a node.

    The fields do not only travel through the subsurface, but also through the
    air and along the surface, where they decay much slower. The width of the
    buffer on the sides is therefore not computed with the resistivity of the
    subsurface, but with a higher one, for a skin depth of at least 1.6 km.
    With 100 Ohm.m, the error at offsets above 1 km would be 3 % at 64 Hz, 13 %
    at 256 Hz, and 33 % at 1024 Hz, however fine the cells are.

    Parameters
    ----------
    frequency : float
        Frequency (Hz).
    width, dz : float, optional
        Horizontal and vertical cell width in the survey area (m). By default
        100 m and 25 m below 200 Hz, and 50 m and 12.5 m above.

    """
    if width is None:
        width = 100.0 if frequency < 200 else 50.0
    if dz is None:
        dz = 25.0 if frequency < 200 else 12.5
    sides = max(1000.0, 10.0*frequency)

    return emg3d.construct_mesh(
        frequency=frequency,
        # Source, four sides, bottom, top (air)
        properties=[100, sides, sides, sides, sides, 100, 1e4],
        mapping='Resistivity',
        center=(0, 0, 0),
        domain=([-2100, 2100], [-2100, 2100], [-1000, 50]),
        min_width_limits=([width]*2, [width]*2, [dz]*2),
        stretching=([1.0, 1.4], [1.0, 1.4], [1.05, 1.4]),
        center_on_edge=True,
        max_buffer=20000,
        lambda_from_center=True,
    )


def distinct_meshes(survey):
    """Return the distinct computational meshes and their frequencies.

    Returns
    -------
    meshes : list
        List of tuples (mesh, [frequencies]).

    """
    meshes = []
    for frequency in survey.frequencies.values():
        new = computational_grid(frequency)
        for mesh, frequencies in meshes:
            if mesh.shape_cells == new.shape_cells and all(
                    np.allclose(a, b) for a, b in zip(mesh.h, new.h)):
                frequencies.append(frequency)
                break
        else:
            meshes.append((new, [frequency]))
    return meshes


def start_model(grid, res=100.0):
    """Return the resistivities of a homogeneous subsurface below air."""
    z = np.broadcast_to(grid.cell_centers_z, grid.shape_cells)
    return np.where(z > 0, RES_AIR, float(res))


def create_simulation(survey, grid, res, mapping='LnResistivity', workers=6,
                      tol=1e-5):
    """Create the emg3d simulation.

    The model is defined on the inversion mesh. emg3d interpolates it to the
    computational mesh of each frequency, and the gradient back.

    Parameters
    ----------
    survey : emg3d.Survey
        The survey.
    grid : emg3d.TensorMesh
        Mesh of the model.
    res : ndarray
        Resistivities, in the shape of the mesh.
    mapping : {'LnResistivity', 'Resistivity'}
        Which parameter emg3d uses for the model and for the derivatives.
        'LnResistivity' if emg3d has to take the logarithm, 'Resistivity' if
        the inversion framework does it.
    workers : int
        Number of parallel solves; each needs about 1 GB.
    tol : float
        Tolerance of the solver for the fields.

    """
    grids = {k: computational_grid(f) for k, f in survey.frequencies.items()}
    values = np.log(res) if mapping == 'LnResistivity' else res.copy()
    return emg3d.Simulation(
        survey=survey,
        model=emg3d.Model(grid, values, mapping=mapping),
        max_workers=workers,
        gridding='dict',
        gridding_opts={source: grids for source in survey.sources},
        solver_opts={'tol': tol},
        tqdm_opts=False,
    )


###############################################################################
# 4. Forward operator
# -------------------

class Forward:
    """What an inversion needs from emg3d, with real-valued vectors.

    An inversion framework needs the predicted data of a model, and the
    Jacobian :math:`J`, the derivative of the data with respect to the model.
    The full Jacobian of a 3D problem is expensive, but the inversion only
    needs its products with vectors, :math:`Jv` and :math:`J^Tw`. emg3d
    provides them as ``jvec`` and ``jtvec``; each costs about as much as
    computing the data.

    This class translates between the vectors of the framework and emg3d:

    - **Model**: a vector with the free parameters, the cells below the
      surface. The matrix ``P`` maps them to all cells, its transpose maps
      ``jtvec`` back. The air is fixed.
    - **Data**: a real vector with first the real and then the imaginary parts
      of all data that are not NaN.

    The parameter is ln(resistivity) or resistivity, as defined by the mapping
    of the simulation (see :func:`create_simulation`).

    The fields of the last model are kept, so calling it again with the same
    model costs nothing. The products are with the Jacobian of this model; use
    ``update`` to change it.

    Parameters
    ----------
    simulation : emg3d.Simulation
        The simulation; it is modified.
    res : ndarray
        Resistivities of the starting model; defines also the air.

    Attributes
    ----------
    active : ndarray of bool
        Cells below the surface, as a vector.
    calls : dict
        How many times the forward, jvec, and jtvec have been computed.

    """

    # Tolerances of the solver for the products. The adjoint fields need a
    # tighter one for the same accuracy: compared to 1e-5, the error of jvec
    # with 1e-2 is 1-3 %, the one of jtvec with 1e-4 about 1 % (but up to 17 %
    # with 1e-3). The first jtvec of a new model is the gradient, which defines
    # the direction of the step; we compute it more accurately.
    TOL_JVEC, TOL_JTVEC, TOL_GRADIENT = 1e-2, 1e-4, 1e-5

    def __init__(self, simulation, res):
        """Define the active cells and the finite data."""
        self.simulation = simulation
        self.shape = res.shape
        self.active = res.ravel('F') < RES_AIR/10
        self.P = csr_array(
            eye_array(res.size, format='csc')[:, self.active])
        # Parameter of the fixed cells; zero for the active ones
        self.fixed = np.where(self.active, 0, self._from_res(res.ravel('F')))
        self.finite = np.isfinite(simulation.data.observed.data)
        self.current = None
        self.calls = {'forward': 0, 'jvec': 0, 'jtvec': 0}

    # Sizes

    @property
    def n_params(self):
        """Number of free parameters."""
        return self.P.shape[1]

    @property
    def n_data(self):
        """Number of data (real and imaginary parts)."""
        return 2*int(self.finite.sum())

    # Conversions

    def _from_res(self, res):
        """Resistivity to the parameter of the simulation."""
        return self.simulation.model.map.forward(1/res)

    def to_real(self, data):
        """Complex data of emg3d to the real data vector."""
        return np.r_[data[self.finite].real, data[self.finite].imag]

    def to_complex(self, vector):
        """Real data vector to the complex data of emg3d; NaN if not used."""
        data = np.full(self.finite.shape, np.nan + 1j*np.nan)
        real, imag = np.split(np.ravel(vector), 2)
        data[self.finite] = real + 1j*imag
        return data

    def to_vector(self, res):
        """Resistivities of all cells to the vector of free parameters."""
        return self._from_res(res.ravel('F')[self.active])

    def _to_cells(self, model):
        """Vector of free parameters to the parameters of all cells."""
        values = self.fixed + self.P @ np.ravel(model)
        return values.reshape(self.shape, order='F')

    def resistivity(self, model):
        """Vector of free parameters to the resistivities of all cells."""
        return 1/self.simulation.model.map.backward(self._to_cells(model))

    # Computations

    def update(self, model):
        """Compute the fields, if the model changed."""
        model = np.array(model, dtype=float)
        if self.current is None or not np.array_equal(model, self.current):
            self.simulation.clean('computed')
            self.simulation.model.property_x = self._to_cells(model)
            _ = self.simulation.misfit  # Computes fields and data weights
            self.current = model
            self.calls['forward'] += 1
            self.new_model = True

    def __call__(self, model):
        """Return the predicted data."""
        self.update(model)
        return self.to_real(self.simulation.data.synthetic.data)

    def jvec(self, vector):
        """Return the Jacobian times a vector (of the size of the model)."""
        self.calls['jvec'] += 1
        self.simulation.tol_gradient = self.TOL_JVEC
        cells = (self.P @ np.ravel(vector)).reshape(self.shape, order='F')
        return self.to_real(self.simulation.jvec(cells))

    def jtvec(self, vector):
        """Return the transposed Jacobian times a vector (size of the data)."""
        self.calls['jtvec'] += 1
        self.simulation.tol_gradient = (
            self.TOL_GRADIENT if self.new_model else self.TOL_JTVEC)
        self.new_model = False
        cells = self.simulation.jtvec(self.to_complex(vector))
        return self.P.T @ cells.ravel('F')


###############################################################################
# 5. Helpers for the inversion
# ----------------------------

def hessian_diagonal(forward, model, std, probes=12, seed=1):
    r"""Estimate the diagonal of :math:`J^TW^TWJ`, with :math:`W=1/std`.

    This is the squared sensitivity of the data to each cell. To compute it
    exactly would need one ``jtvec`` for each of the many thousand data.
    Instead, we use random vectors :math:`r` of :math:`\pm1`: in the mean over
    many of them, the cross terms in :math:`(J^TWr)^2` cancel, and the diagonal
    remains. A few vectors are enough for a weighting (the error with 12 is
    roughly 40 % for each cell, whereas the values vary by orders of
    magnitude).

    Parameters
    ----------
    forward : Forward
        The forward operator.
    model : ndarray
        Model at which the Jacobian is evaluated.
    std : ndarray
        Standard deviation of the data.
    probes : int
        Number of random vectors; each costs one ``jtvec``.
    seed : int
        Seed for the random vectors.

    """
    rng = np.random.default_rng(seed)
    forward.update(model)
    return np.mean([
        forward.jtvec(rng.choice([-1.0, 1.0], forward.n_data)/std)**2
        for _ in range(probes)], axis=0)


def sensitivity_weights(diagonal, volumes, minimum=0.02):
    """Return weights between ``minimum`` and 1 for the regularization.

    The data are much more sensitive to shallow cells than to deep ones. With
    the same regularization everywhere, the inversion would put all structure
    close to the surface. We therefore regularize each cell with the square
    root of its sensitivity (per volume), so insensitive cells are regularized
    less.

    Parameters
    ----------
    diagonal : ndarray
        From :func:`hessian_diagonal`.
    volumes : ndarray
        Volumes of the active cells.
    minimum : float
        Smallest weight.

    """
    sensitivity = np.sqrt(diagonal)/volumes
    # The 99th percentile, as the maximum is an outlier next to a source
    weights = np.sqrt(sensitivity/np.percentile(sensitivity, 99))
    return np.clip(weights, minimum, 1)


def rms_table(forward, predicted, observed, std):
    """Return {component: RMS for each frequency} of the weighted residual.

    The RMS is 1 if the data are fitted within their errors. ``predicted``,
    ``observed``, and ``std`` are real data vectors.
    """
    residual = forward.to_complex((predicted - observed)/std)
    comp = receiver_components(forward.simulation.survey)
    return {c: np.sqrt(np.nanmean(abs(residual[:, comp == c])**2,
                                  axis=(0, 1))/2)
            for c in COMPONENTS}


def print_rms(table, frequencies):
    """Print the table of :func:`rms_table`."""
    print("RMS  " + "".join(f"{f:>6g} Hz" for f in frequencies))
    for comp, values in table.items():
        print(f"  {comp} " + "".join(f"{v:9.2f}" for v in values))


class Progress:
    """Print and save every iteration of an inversion.

    Call it with each new model. It prints one line, and writes everything
    that is needed to continue from there to ``results/<name>.npz``, so nothing
    is lost if the inversion is stopped.

    Parameters
    ----------
    name : str
        Name of the result file.
    forward : Forward
        The forward operator.
    observed, std : ndarray
        Data and their standard deviation (real vectors).
    settings : dict
        Settings of the inversion; stored in the file.
    guard : MemoryGuard, optional
        To print the peak memory.

    Attributes
    ----------
    rms : list
        RMS of each iteration, the first is the starting model.

    """

    def __init__(self, name, forward, observed, std, settings, guard=None):
        """Start the clock."""
        self.path = RESULTS/f"{name}.npz"
        self.forward = forward
        self.observed, self.std = observed, std
        self.settings, self.guard = settings, guard
        self.models, self.rms = [], []
        self.start = time.time()

    def __call__(self, model, predicted=None):
        """Add an iteration; computes the predicted data if not provided."""
        fwd = self.forward
        predicted = fwd(model) if predicted is None else np.array(predicted)
        res = fwd.resistivity(model)
        active = res.ravel('F')[fwd.active]
        self.models.append(active)
        self.rms.append(np.sqrt(np.mean(
            ((predicted - self.observed)/self.std)**2)))

        calls = ", ".join(f"{n} {k}" for k, n in fwd.calls.items())
        memory = f"; peak {self.guard.peak:.1f} GB" if self.guard else ""
        print(f"Iteration {len(self.rms)-1}: RMS {self.rms[-1]:.2f}; "
              f"{active.min():.0f}-{active.max():.0f} Ωm; "
              f"{(time.time()-self.start)/60:.0f} min ({calls}){memory}",
              flush=True)

        RESULTS.mkdir(exist_ok=True)
        np.savez_compressed(
            self.path, models=np.array(self.models), rms=self.rms, res=res,
            predicted=predicted, observed=self.observed, std=self.std,
            finite=fwd.finite, settings=json.dumps(self.settings))


def load_result(name):
    """Load ``results/<name>.npz``; returns the mesh, resistivities, settings.
    """
    with np.load(RESULTS/f"{name}.npz") as f:
        config = json.loads(str(f['settings']))
        return model_grid(config['width']), f['res'], config


###############################################################################
# 6. Checks
# ---------
#
# Not needed for the inversion, but to trust it. Run them after changes of the
# meshes, the signs, or the tolerances.

def check_jacobian(forward, model, std, seed=1):
    """Print the dot-product test of the Jacobian, and compare it to the data.

    1. ``jvec`` and ``jtvec`` must be the transpose of each other,
       :math:`w^T(Jv) = v^T(J^Tw)`, for any :math:`v` and :math:`w`.
    2. ``jvec`` must be the derivative of the data; we compare it with the
       finite difference of the data of two slightly different models.

    Costs three computations of the data, one ``jvec``, and one ``jtvec``.
    """
    rng = np.random.default_rng(seed)
    v = rng.normal(size=forward.n_params)
    w = rng.normal(size=forward.n_data)/std
    # A relative change of 1 % in the resistivities
    h = 0.01
    if forward.simulation.model.map.name == 'Resistivity':
        v *= model

    forward.update(model)
    forward.new_model = False  # Tolerance as in the iterations
    print(f"w'(Jv)            = {w @ forward.jvec(v):.3f}")
    print(f"v'(J'w)           = {v @ forward.jtvec(w):.3f}")
    difference = (forward(model + h*v) - forward(model - h*v))/(2*h)
    print(f"Finite difference = {w @ difference:.3f}")


def check_halfspace(frequency, res=100.0, workers=4):
    """Compare emg3d with the semi-analytical empymod, and with the data.

    For a half-space, and for each component, it prints

    - the sign of emg3d relative to empymod. It is -1 for Bz and +1 for the
      others, as we use empymod with positive depths: a dip of 90 degrees then
      points downwards;
    - the median difference to empymod in %, for receivers closer and farther
      than 1 km from the wire. It should be below 2 %; if it is larger far from
      the wire, the mesh is probably too narrow (:func:`computational_grid`);
    - the difference relative to the standard deviation of the data (90th
      percentile). It should be clearly below 1;
    - the correlation with the data. It should be clearly positive; a negative
      one means that a sign is wrong.

    Parameters
    ----------
    frequency : float
        Frequency (Hz).
    res : float
        Resistivity of the half-space.
    workers : int
        Number of parallel solves.

    """
    import empymod

    survey = create_survey([frequency])
    grid = model_grid()
    simulation = create_simulation(
        survey, grid, start_model(grid, res), workers=workers)
    simulation.compute()
    predicted = simulation.data.synthetic.data[:, :, 0]
    observed = survey.data.observed.data[:, :, 0]
    std = survey.standard_deviation.data[:, :, 0]
    comp = receiver_components(survey)
    rec = np.array([r.coordinates for r in survey.receivers.values()])
    far = np.array([wire_offset(rec[:, :2], w) > 1000 for w in read_wires()])

    print(f"{frequency:g} Hz, half-space of {res:g} Ωm")
    for c in COMPONENTS:
        i = comp == c
        reference = np.array([
            empymod.bipole(
                src=[*wire, SRC_DEPTH, SRC_DEPTH],
                rec=[rec[i, 0], rec[i, 1], REC_DEPTH, *COMPONENTS[c][2:]],
                depth=0, res=[1e12, res], freqtime=frequency, srcpts=31,
                strength=1, mrec=c[0] == 'B', epermH=[0, 0], verb=0)
            for wire in read_wires()]).reshape(4, -1)
        ok = np.isfinite(observed[:, i])
        p, o, s, r = (a[ok] for a in (
            predicted[:, i], observed[:, i], std[:, i], reference))
        sign = np.sign(np.vdot(r, p).real)
        error = abs(p - sign*r)
        percent = 100*error/np.maximum(abs(r), 1e-30)
        f = far[:, i][ok]
        corr = (np.vdot(p/s, o/s).real
                / np.linalg.norm(p/s)/np.linalg.norm(o/s))
        print(f"  {c}: sign {sign:+.0f}; difference to empymod: "
              f"{np.median(percent[~f]):.1f} % (< 1 km), "
              f"{np.median(percent[f]):.1f} % (> 1 km), "
              f"{np.percentile(error/s, 90):.2f} std; "
              f"correlation with the data {corr:+.2f}")


def _cell_index(nodes, values):
    """Index of the cell that contains the value; the closest if outside."""
    return np.clip(np.searchsorted(nodes, values) - 1, 0, nodes.size - 2)


def topography_effect(grid, res, frequency, workers=4, dz=12.5):
    """Print how much the topography would change the data of a model.

    The data are computed twice on the same mesh: with a flat surface, and with
    the model draped on the topography. For the latter, each column of the mesh
    gets its elevation, rounded to the vertical cell width; the sources and
    receivers follow this surface.

    Parameters
    ----------
    grid, res : emg3d.TensorMesh, ndarray
        Inversion mesh and resistivities, e.g., from :func:`load_result`.
    frequency : float
        Frequency (Hz).
    workers : int
        Number of parallel solves.
    dz : float
        Vertical cell width (m).

    """
    survey = create_survey([frequency])
    mesh = computational_grid(frequency, dz=dz)
    elevation = read_topography()
    xx, yy = np.meshgrid(mesh.cell_centers_x, mesh.cell_centers_y,
                         indexing='ij')
    line = np.linspace(-2000, 2000, 41)
    mean = elevation(*np.meshgrid(line, line)).mean()
    topography = dz*np.round((elevation(xx, yy) - mean)/dz)

    def compute(surface):
        """Data for the surface elevation of each column of the mesh."""

        # The resistivity of the inversion mesh at the same depth
        z = mesh.cell_centers_z - surface[:, :, None]
        res_mesh = np.where(z > 0, RES_AIR, res[
            _cell_index(grid.nodes_x, xx)[:, :, None],
            _cell_index(grid.nodes_y, yy)[:, :, None],
            _cell_index(grid.nodes_z, np.minimum(z, -1))])

        def height(x, y):
            """Lowest surface of the columns that touch a point."""
            return np.min([
                surface[_cell_index(mesh.nodes_x, x + dx),
                        _cell_index(mesh.nodes_y, y + dy)]
                for dx in (-1, 1) for dy in (-1, 1)], axis=0)

        sources = {}
        for name, (x0, x1, y0, y1) in zip(survey.sources, read_wires()):
            x, y = np.linspace(x0, x1, 31), np.linspace(y0, y1, 31)
            sources[name] = emg3d.TxElectricWire(
                np.c_[x, y, height(x, y) - SRC_DEPTH])
        receivers = {}
        for name, rec in survey.receivers.items():
            x, y, _, azimuth, dip = rec.coordinates
            receivers[name] = type(rec)(
                (x, y, float(height(x, y)) - REC_DEPTH, azimuth, dip))

        simulation = emg3d.Simulation(
            survey=emg3d.Survey(sources, receivers, survey.frequencies),
            model=emg3d.Model(mesh, res_mesh, mapping='Resistivity'),
            gridding='same', max_workers=workers, solver_opts={'tol': 1e-5},
            tqdm_opts=False)
        simulation.compute()
        return simulation.data.synthetic.data[:, :, 0]

    flat, draped = compute(0*topography), compute(topography)
    observed = survey.data.observed.data[:, :, 0]
    std = survey.standard_deviation.data[:, :, 0]
    comp = receiver_components(survey)

    print(f"{frequency:g} Hz; surface from {topography.min():.0f} to "
          f"{topography.max():.0f} m")
    for c in COMPONENTS:
        i = comp == c
        change = np.nanmedian((abs(draped - flat)/abs(observed))[:, i])
        rms = [np.sqrt(np.nanmean(abs((d - observed)/std)[:, i]**2)/2)
               for d in (flat, draped)]
        print(f"  {c}: median change {100*change:.1f} %; RMS flat "
              f"{rms[0]:.2f}, with topography {rms[1]:.2f}")


def add_blocks(grid, res):
    """Return a synthetic model: a conductive and a resistive block.

    The blocks have 10 and 1000 Ohm.m, are 800 m x 1200 m wide, and reach from
    150 m to 500 m depth.
    """
    x, y, z = np.meshgrid(grid.cell_centers_x, grid.cell_centers_y,
                          grid.cell_centers_z, indexing='ij')
    depth = (z < -150) & (z > -500) & (abs(y) < 600)
    res = res.copy()
    res[depth & (x > -1200) & (x < -400)] = 10
    res[depth & (x > 400) & (x < 1200)] = 1000
    return res


def synthetic_data(forward, res, std, seed=7):
    """Return noisy data of a known model, to test the inversion.

    Use them instead of the observed data, e.g.::

        res_true = iemg3d.add_blocks(grid, res_start)
        d_obs = iemg3d.synthetic_data(forward, res_true, d_std)

    The survey, the data selection, and the (absolute) errors are the ones of
    the real data. Errors relative to the synthetic data would vanish where a
    component is zero by symmetry, and ruin the inversion.
    """
    noise = np.random.default_rng(seed).normal(size=forward.n_data)
    return forward(forward.to_vector(res)) + std*noise


###############################################################################
# 7. Figures
# ----------

def plot_survey(survey, source='Tx1', frequency=16):
    """Map of the observed amplitudes of one source and frequency."""
    isrc = list(survey.sources).index(source)
    ifreq = list(survey.frequencies).index(f"f{frequency:g}")
    data = survey.data.observed.data
    comp = receiver_components(survey)
    x, y, _ = (c/1e3 for c in survey.receiver_coordinates())

    fig, axs = plt.subplots(1, 5, figsize=(16, 3.4), sharey=True,
                            constrained_layout=True)
    for ax, c in zip(axs, COMPONENTS):
        i = comp == c
        im = ax.scatter(x[i], y[i], c=np.log10(abs(data[isrc, i, ifreq])),
                        s=14, marker='s')
        for w in np.array(read_wires())/1e3:
            ax.plot(w[:2], w[2:], 'k-', lw=0.8)
        kept = 100*np.isfinite(data[isrc, i, ifreq]).mean()
        ax.set_title(f"{c}, {source}, {frequency:g} Hz: {kept:.0f} % kept")
        ax.set_xlabel('x (km)')
        ax.set_aspect('equal')
        unit = '|E| (V/m)' if c[0] == 'E' else '|H| (A/m)'
        fig.colorbar(im, ax=ax, shrink=0.7, label=f"log10 {unit}")
    axs[0].set_ylabel('y (km)')
    return fig


def plot_model(grid, res, res_true=None, vmin=5, vmax=1000):
    """Depth slices and sections of a model.

    Parameters
    ----------
    grid, res : emg3d.TensorMesh, ndarray
        Mesh and resistivities.
    res_true : ndarray, optional
        True model of a synthetic test, for an additional row of depth slices.
    vmin, vmax : float
        Range of the colours.

    """
    rows = {'Inversion': res}
    if res_true is not None:
        rows['True'] = res_true
    popts = {'norm': LogNorm(vmin, vmax), 'cmap': 'Spectral_r'}
    x, y, z = grid.nodes_x/1e3, grid.nodes_y/1e3, grid.nodes_z/1e3
    lim = (-2.4, 2.4)

    n = len(rows)
    fig, axs = plt.subplots(n + 1, 6, figsize=(17, 3*n + 3.2), squeeze=False,
                            constrained_layout=True)

    # Depth slices, with the sources
    for (name, values), row in zip(rows.items(), axs):
        for ax, depth in zip(row, [40, 125, 250, 400, 600, 850]):
            iz = _cell_index(grid.nodes_z, -depth)
            im = ax.pcolormesh(x, y, values[:, :, iz].T, **popts)
            for w in np.array(read_wires())/1e3:
                ax.plot(w[:2], w[2:], 'k-', lw=0.8)
            ax.set_title(f"{name}, {-grid.nodes_z[iz+1]:.0f}-"
                         f"{-grid.nodes_z[iz]:.0f} m", fontsize=9)
            ax.set(xlim=lim, ylim=lim, aspect='equal')

    # Three sections along x, and three along y
    for k, (ax, pos) in enumerate(zip(axs[-1], [-1000, 0, 1000]*2)):
        if k < 3:
            section = res[:, _cell_index(grid.nodes_y, pos + 1)]
            along, name, across = x, 'x', 'y'
        else:
            section = res[_cell_index(grid.nodes_x, pos + 1)]
            along, name, across = y, 'y', 'x'
        ax.pcolormesh(along, z, section.T, **popts)
        ax.set(xlim=lim, ylim=(-1.5, 0), xlabel=f"{name} (km)",
               title=f"{across} = {pos/1e3:g} km")

    axs[0, 0].set_ylabel('y (km)')
    axs[-1, 0].set_ylabel('z (km)')
    fig.colorbar(im, ax=axs, label='Resistivity (Ωm)', shrink=0.7)
    return fig


def computational_model(forward, source, frequency):
    """Return the mesh and the resistivities which emg3d uses for a solve.

    Parameters
    ----------
    forward : Forward
        The forward operator, with its current model.
    source, frequency : str
        Names of the source and the frequency in the survey, e.g., 'Tx1' and
        'f16'.

    """
    simulation = forward.simulation
    model = simulation.get_model(source, frequency)
    grid = simulation.get_grid(source, frequency)
    return grid, 1/model.map.backward(model.property_x)


def plot_slicer(grid, res, title, x=0, y=0, z=-300, mesh_lines=False,
                extent=2400, max_depth=1500, vmin=5, vmax=1000):
    """Three orthogonal slices through the survey area (3D slicer).

    In a notebook the figure is interactive: scroll over a slice to move
    through the model. This needs a running kernel, so run the cell first; the
    saved notebook shows a picture.

    Parameters
    ----------
    grid, res : emg3d.TensorMesh, ndarray
        Mesh and resistivities. The air is not shown.
    title : str
        Title of the figure.
    x, y, z : float
        Position of the slices (m).
    mesh_lines : bool
        Show the cells of the mesh.
    extent, max_depth : float
        Show abs(x), abs(y) up to extent, down to max_depth (m).
    vmin, vmax : float
        Range of the colours.

    """
    popts = {'norm': LogNorm(vmin, vmax), 'cmap': 'Spectral_r'}
    if mesh_lines:
        popts.update(edgecolors='0.4', linewidths=0.2)
    # The harmonic mean with the air can give cells slightly above RES_AIR/10
    values = np.where(res > 1e5, np.nan, res)

    fig = plt.figure(figsize=(9, 7))
    grid.plot_3d_slicer(
        values.ravel('F'), xslice=x, yslice=y, zslice=z,
        xlim=(-extent, extent), ylim=(-extent, extent),
        zlim=(-max_depth, 100), pcolor_opts=popts, fig=fig)
    fig.suptitle(title)

    # Add the sources to the map
    for w in read_wires():
        fig.axes[0].plot(w[:2], w[2:], 'k-', lw=1.5)

    _show_interactive(fig)
    return fig


def _show_interactive(fig):
    """Show a finished figure as interactive widget, if in a notebook.

    ``%matplotlib widget`` would do this for all figures, but it stores them
    before they are finished, as empty pictures. We therefore keep the default
    backend, and only replace the canvas of this figure.
    """
    try:
        from IPython import get_ipython
        from IPython.display import display
    except ImportError:
        return
    if getattr(get_ipython(), 'kernel', None) is None:  # Not a notebook
        return

    # The import of ipympl changes the backend for all figures; change it back
    backend = matplotlib.get_backend()
    try:
        from ipympl.backend_nbagg import Canvas, FigureManager
    except ImportError:
        return
    finally:
        matplotlib.use(backend)

    number = fig.number
    plt.close(fig)  # Otherwise it would be shown twice
    canvas = Canvas(fig)
    FigureManager(canvas, number)
    canvas.header_visible = False
    canvas.capture_scroll = True  # Scroll in the figure, not in the page

    def redraw(event):
        """Redraw this figure; the slicer redraws the current one instead."""
        canvas.draw_idle()
        if not plt.gcf().axes:  # Empty figure, created by the slicer
            plt.close()

    canvas.mpl_connect('scroll_event', redraw)
    display(canvas)


def plot_data_fit(forward, responses, observed, std, source='Tx2',
                  frequency=16, x=400):
    """Observed and predicted data along a north-south line of stations.

    Parameters
    ----------
    forward : Forward
        The forward operator.
    responses : dict
        {label: (data vector, line style)}.
    observed, std : ndarray
        Data and their standard deviation (real vectors).
    source, frequency, x
        Which source, frequency (Hz), and station line (m) to plot.

    """
    survey = forward.simulation.survey
    isrc = list(survey.sources).index(source)
    ifreq = list(survey.frequencies).index(f"f{frequency:g}")
    comp = receiver_components(survey)
    rx, ry, _ = survey.receiver_coordinates()

    def line(vector, i):
        return forward.to_complex(vector)[isrc, i, ifreq]

    fig, axs = plt.subplots(2, 5, figsize=(16, 5.5), sharex=True,
                            constrained_layout=True)
    for j, c in enumerate(COMPONENTS):
        i = (comp == c) & (abs(rx - x) < 10)
        for ax, part in zip(axs[:, j], ['real', 'imag']):
            ax.errorbar(ry[i]/1e3, getattr(line(observed, i), part),
                        getattr(line(std, i), part), fmt='k.', label='Data')
            for label, (vector, style) in responses.items():
                ax.plot(ry[i]/1e3, getattr(line(vector, i), part), style,
                        label=label)
        axs[0, j].set_title(f"{c}, {source}, {frequency:g} Hz, x = {x:g} m")
        axs[1, j].set_xlabel('y (km)')
    axs[0, 0].set_ylabel('Real part (V/m, A/m)')
    axs[1, 0].set_ylabel('Imaginary part (V/m, A/m)')
    axs[0, 0].legend()
    return fig


def drape(grid, res):
    """Return the cells below the surface as PyVista mesh with topography.

    Each column of the mesh is shifted to the elevation of the surface. The
    resistivities are stored as cell data ``rho``.
    """
    import pyvista as pv

    x, y, z = np.meshgrid(grid.nodes_x, grid.nodes_y, grid.nodes_z[:-1],
                          indexing='ij')
    mesh = pv.StructuredGrid(x, y, z + read_topography()(x, y))
    mesh.cell_data['rho'] = res[:, :, :-1].ravel('F')
    return mesh


def read_model(path):
    """Read the mesh of a ``.vts`` result file, see :func:`export`."""
    import pyvista as pv

    return pv.read(path)


def _body(mesh, threshold, above, extent, max_depth, **kwargs):
    """Surface of the cells above (or below) a resistivity, for plotly."""
    import plotly.graph_objects as go

    # Cut out the survey area
    dims = mesh.dimensions
    x, y, z = (mesh.points[:, i].reshape(dims, order='F') for i in range(3))
    depth = z[0, 0, -1] - z[0, 0]
    limits = []
    for inside in (abs(x[:, 0, 0]) <= extent + 1,
                   abs(y[0, :, 0]) <= extent + 1, depth <= max_depth + 1):
        i = np.flatnonzero(inside)
        limits += [i[0], i[-1]]
    box = mesh.extract_subset(limits)

    # Cut at the threshold, with interpolation between the cell centres
    box.cell_data['log'] = np.log10(box.cell_data['rho'])
    part = box.cell_data_to_point_data().clip_scalar(
        scalars='log', value=float(np.log10(threshold)), invert=not above)
    if part.n_cells == 0:  # Nothing above (or below) the threshold
        return go.Mesh3d(x=[], y=[], z=[], showlegend=True, **kwargs)
    surface = part.extract_surface(algorithm='dataset_surface').triangulate()
    # Same orientation of all triangles, for a smooth shading
    surface = surface.compute_normals(
        cell_normals=False, split_vertices=False, consistent_normals=True,
        auto_orient_normals=True)

    # Whole metres and 32 bit keep the notebook small
    p = np.round(surface.points).astype('float32')
    i, j, k = surface.faces.reshape(-1, 4)[:, 1:].T.astype('int32')
    return go.Mesh3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], i=i, j=j, k=k,
                     hoverinfo='skip', showlegend=True, **kwargs)


def view_3d(models, resistive=400, conductive=35, extent=2400,
            max_depth=1000):
    """Interactive 3D view of one or several models, with buttons to switch.

    It shows the surfaces of the resistive (red) and conductive (blue) bodies,
    the topography, the sources (black), and the receivers (gray).

    Parameters
    ----------
    models : dict
        {label: mesh}, with the meshes from :func:`drape` or from a ``.vts``
        result file. The first one is shown at the beginning.
    resistive, conductive : float
        Thresholds of the two bodies (Ohm.m). Their shape depends on them.
    extent, max_depth : float
        Show abs(x), abs(y) up to extent, down to max_depth (m).

    Returns
    -------
    fig : plotly.graph_objects.Figure
        The figure.

    """
    import plotly.graph_objects as go

    elevation = read_topography()
    fig = go.Figure()

    # Two bodies for each model; only the first model is visible
    for n, mesh in enumerate(models.values()):
        opts = {'extent': extent, 'max_depth': max_depth, 'visible': n == 0}
        fig.add_trace(_body(mesh, resistive, True, color='firebrick',
                            name=f"> {resistive} Ωm", **opts))
        fig.add_trace(_body(mesh, conductive, False, color='steelblue',
                            opacity=0.5, name=f"< {conductive} Ωm", **opts))

    # Topography
    line = np.linspace(-extent, extent, 49)
    fig.add_trace(go.Surface(
        x=line, y=line,
        z=np.round(elevation(*np.meshgrid(line, line))).astype('float32'),
        opacity=0.2, colorscale=[[0, 'tan'], [1, 'tan']], showscale=False,
        hoverinfo='skip', name='Surface', showlegend=True))

    # Sources, as one line with gaps (NaN); slightly above the surface
    wires = []
    for x0, x1, y0, y1 in read_wires():
        x, y = np.linspace(x0, x1, 61), np.linspace(y0, y1, 61)
        wires += [np.c_[x, y, elevation(x, y) + 8], np.full((1, 3), np.nan)]
    x, y, z = np.concatenate(wires).T
    fig.add_trace(go.Scatter3d(
        x=x, y=y, z=z, mode='lines', line={'color': 'black', 'width': 5},
        hoverinfo='skip', name='Transmitters'))

    # Receivers
    x, y = read_emdata()[1].T
    fig.add_trace(go.Scatter3d(
        x=x, y=y, z=elevation(x, y) + 8, mode='markers',
        marker={'color': 'gray', 'size': 1.5}, hoverinfo='skip',
        name='Receivers'))

    # The buttons change the visibility of the bodies
    bodies = list(range(2*len(models)))
    buttons = [{
        'label': label, 'method': 'restyle',
        'args': [{'visible': [b//2 == n for b in bodies]}, bodies],
    } for n, label in enumerate(models)]

    fig.update_layout(
        updatemenus=[{
            'type': 'buttons', 'direction': 'right', 'buttons': buttons,
            'x': 0, 'xanchor': 'left', 'y': 1.0, 'yanchor': 'bottom'}],
        height=650,
        margin={'l': 0, 'r': 0, 't': 50, 'b': 0},
        uirevision='keep',  # Keep the camera when switching
        legend={'itemsizing': 'constant', 'y': 0.95},
        scene={
            'xaxis_title': 'East (m)', 'yaxis_title': 'North (m)',
            'zaxis_title': 'Elevation (m)', 'aspectmode': 'data',
            'camera': {'eye': {'x': -0.9, 'y': -1.9, 'z': 1.0},
                       'center': {'x': 0, 'y': 0, 'z': -0.15}}},
    )
    return fig


def show_3d(fig):
    """Show a figure of :func:`view_3d` in a notebook.

    The output contains the figure in two formats: one for JupyterLab, which
    also works in a notebook that was executed by somebody else ("not
    trusted"), and HTML, for nbviewer and others.
    """
    fig.show(renderer='plotly_mimetype+notebook_connected')


###############################################################################
# 8. Result files
# ---------------

def write_emdata(path, frequencies, predicted):
    """Write predicted data in the format, units, and errors of the data file.

    The file is a copy of the noisy data file, without the frequencies that
    were not computed, and with our values instead of the observed ones.

    Parameters
    ----------
    path : Path
        Zip file to write.
    frequencies : list
        Frequencies of the predicted data (Hz).
    predicted : ndarray
        Data of emg3d for all stations, of shape (source, receiver, frequency).

    """
    source = DATA/'csem'/'csem_noisy_v1.zip'
    lines = next(iter(_read_zip(source, '.emdata').values())).splitlines()
    start = next(k for k, ln in enumerate(lines) if ln.startswith('# Data'))

    # Number of the frequency in the file => index in the predicted data
    all_frequencies, xy, _ = read_emdata()
    ifreq = {int(np.argmin(abs(all_frequencies - f))) + 1: k
             for k, f in enumerate(frequencies)}

    # Type => values (real or imaginary part of a component)
    values = {}
    n = len(xy)
    for k, (types, factor, _, _) in enumerate(COMPONENTS.values()):
        v = predicted[:, k*n:(k+1)*n]/factor
        values[types[0]], values[types[1]] = v.real, v.imag

    rows = []
    for line in lines[start+2:]:
        if line.strip():
            typ, freq, src, rec, _, error = line.split()
            if int(freq) in ifreq:
                v = values[int(typ)][int(src)-1, int(rec)-1, ifreq[int(freq)]]
                rows.append(f"{typ:>5}{freq:>7}{src:>6}{rec:>7} {v:15.8e} "
                            f"{error}")

    head = lines[:start] + [f"# Data:{len(rows):9d}", lines[start+1]]
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr(path.stem.replace('_responses', '') + '.emdata',
                   "\n".join(head + rows) + "\n")


def rms_of_file(path, frequencies, **kwargs):
    """Return the RMS of the predicted data in an ``emdata`` file.

    Parameters
    ----------
    path : Path
        Zip file with the predicted data.
    frequencies : list
        Frequencies to use (Hz).
    **kwargs
        Passed to :func:`create_survey`. With ``floor_e=0, floor_b=0``, the
        errors are the ones of the data file only.

    Returns
    -------
    rms : float
        RMS of all data.
    table : dict
        {component: RMS for each frequency}.

    """
    survey = create_survey(frequencies, **{'every': 1, **kwargs})
    all_frequencies, xy, data = read_emdata(path)
    ifreq = [int(np.argmin(abs(all_frequencies - f))) for f in frequencies]
    predicted = np.concatenate([d[:, :, ifreq] for d, _ in data.values()],
                               axis=1)
    squared = abs((predicted - survey.data.observed.data)
                  / survey.standard_deviation.data)**2/2
    comp = receiver_components(survey)
    return np.sqrt(np.nanmean(squared)), {
        c: np.sqrt(np.nanmean(squared[:, comp == c], axis=(0, 1)))
        for c in COMPONENTS}


def export(name, label, workers=6):
    """Write the files of ``inversion_results/emg3d`` for a result.

    - ``<label>.vts``: the model, draped on the topography (z is elevation);
    - ``<label>.png``: depth slices and sections;
    - ``<label>_responses.zip``: the predicted data of all stations at the
      inverted frequencies, as ``emdata``.

    It prints the RMS of the written data with the errors of the data file
    only, i.e., without the modelling error.

    Parameters
    ----------
    name : str
        Name of the result in ``results``, see :class:`Progress`.
    label : str
        Name of the files.
    workers : int
        Number of parallel solves.

    """
    EXPORT.mkdir(parents=True, exist_ok=True)
    grid, res, config = load_result(name)
    frequencies = config['frequencies']

    drape(grid, res).save(EXPORT/f"{label}.vts")
    fig = plot_model(grid, res)
    fig.savefig(EXPORT/f"{label}.png", dpi=90)
    plt.close(fig)

    survey = create_survey(frequencies, every=1)
    simulation = create_simulation(survey, grid, res, workers=workers)
    simulation.compute()
    path = EXPORT/f"{label}_responses.zip"
    write_emdata(path, frequencies, simulation.data.synthetic.data)

    rms, table = rms_of_file(path, frequencies, floor_e=0, floor_b=0)
    print(f"{label}: RMS {rms:.2f} with the errors of the data file")
    print_rms(table, frequencies)


###############################################################################
# 9. Resources
# ------------

def _exit_with_parent():
    """Initializer of a worker: exit if the main process was killed."""
    parent = os.getppid()

    def watch():
        while os.getppid() == parent:
            time.sleep(2)
        os._exit(1)

    threading.Thread(target=watch, daemon=True).start()


def persistent_pool(workers):
    """Let emg3d use the same worker processes for all computations.

    By default, emg3d starts new processes for each computation. An inversion
    calls it about a hundred times, so we keep the processes alive. To do so,
    we replace an internal function of emg3d (v1.10.0); this could break with
    another version.

    The processes import the file which is run as main program. An example that
    is run as ``python example.py`` would therefore start itself again in each
    worker, which fails; see the README for how to run them.

    Parameters
    ----------
    workers : int
        Number of processes; it has to be the same as in the simulation.

    """
    if workers < 2:
        return
    pool = ProcessPoolExecutor(workers, initializer=_exit_with_parent)
    atexit.register(pool.shutdown, cancel_futures=True)

    def process_map(fn, *iterables, max_workers, **kwargs):
        return list(pool.map(fn, *iterables))

    process_map.count = 0  # Used by emg3d
    _multiprocessing.process_map = process_map


class MemoryGuard(threading.Thread):
    """Watch the memory of this process and its workers.

    A thread that adds up the memory every few seconds. If it exceeds the
    limit, **everything is stopped immediately**, also the kernel of a
    notebook, before the computer starts to swap.

    Parameters
    ----------
    limit : float
        Limit (GB).
    interval : float
        Time between two checks (s).

    Attributes
    ----------
    peak : float
        Highest memory so far (GB).

    """

    def __init__(self, limit=12.0, interval=2.0):
        """Start watching."""
        super().__init__(daemon=True)
        self.limit, self.interval, self.peak = limit, interval, 0.0
        self.start()

    def run(self):
        """Check the memory until the program ends."""
        main = psutil.Process()
        while True:
            workers = main.children(recursive=True)
            total = 0.0
            for process in [main, *workers]:
                try:
                    total += process.memory_info().rss/1e9
                except psutil.Error:  # Ended in the meantime
                    pass
            self.peak = max(self.peak, total)
            if total > self.limit:
                print(f"STOP: {total:.1f} GB > {self.limit} GB", flush=True)
                for process in workers:
                    try:
                        process.kill()
                    except psutil.Error:
                        pass
                os._exit(3)
            time.sleep(self.interval)
