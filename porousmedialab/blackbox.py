import math
import multiprocessing as mp
import warnings

import numpy as np
import scipy.optimize as op
from scipy.spatial.distance import cdist, pdist


def get_default_executor():
    """
    Provide a default executor (a context manager
    returning an object with a map method).

    This is the multiprocessing Pool object for python3.

    Returns
    -------
    Pool : executor-like object
        An object with context manager (__enter__, __exit__) and map method.
    """
    Pool = mp.Pool
    return Pool


def _random_generator(seed):
    # Preserve reproducibility for callers that seed NumPy's global generator.
    if seed is None:
        seed = np.random.randint(2**31)
    return np.random.default_rng(seed)


def _evaluate_batch(f, positions, pool, lower, width):
    coordinates = [list(point) for point in lower + positions * width]
    values = np.asarray(list(pool.map(f, coordinates)), dtype=float)
    if values.shape != (len(positions),) or not np.all(np.isfinite(values)):
        raise ValueError("The objective must return one finite value per evaluation")
    return values


def _scaling_matrix(fit, d, nrand, cloud_size, rng):
    samples = rng.random((nrand, d))
    scores = np.fromiter(map(fit, samples), dtype=float, count=nrand)
    cloud = samples[np.argsort(scores)[:cloud_size]]
    eigenvalues, eigenvectors = np.linalg.eigh(np.cov(cloud, rowvar=False))
    if eigenvalues[-1] <= 0:
        return np.eye(d)
    floor = max(eigenvalues[-1] * 1e-12, np.finfo(float).tiny)
    transform = (eigenvectors / np.sqrt(np.maximum(eigenvalues, floor))).T
    return transform / np.linalg.norm(transform)


def _next_point(fit, selected, radius, rng):
    d = selected.shape[1]
    bounds = [(0.0, 1.0)] * d

    def distance_margin(x):
        return np.linalg.norm(x - selected, axis=1) - radius

    constraints = [{'type': 'ineq', 'fun': distance_margin}] if radius > 0 else ()
    for _ in range(20):
        result = op.minimize(fit, rng.random(d), method='SLSQP',
                             bounds=bounds, constraints=constraints)
        if not np.all(np.isfinite(result.x)):
            continue
        candidate = np.clip(result.x, 0, 1)
        if radius == 0 or np.all(distance_margin(candidate) >= -1e-6):
            return candidate

    warnings.warn("SLSQP yielded no feasible candidate; using a space-filling point",
                  RuntimeWarning, stacklevel=3)
    candidates = rng.random((256, d))
    return candidates[cdist(candidates, selected).min(axis=1).argmax()]


def _validate_box(box):
    bounds = np.asarray(box, dtype=float)
    if bounds.ndim != 2 or bounds.shape[1] != 2 or not bounds.shape[0]:
        raise ValueError("Search box must have shape (d, 2) with at least one parameter")
    if not np.all(np.isfinite(bounds)):
        raise ValueError("Search box requires finite bounds")
    return bounds.T


def _validate_search_params(n, m, batch, rho0, p, nrand, nrand_frac):
    if n < 1 or batch < 1 or m < 0:
        raise ValueError("Search requires positive n and batch, and nonnegative m")
    if nrand < 0 or not 0 <= nrand_frac < math.inf:
        raise ValueError("nrand and nrand_frac must be nonnegative")
    if not all(0 <= value < math.inf for value in (rho0, p)):
        raise ValueError("rho0 and p must be finite and nonnegative")


def _unit_ball_volume(d):
    if d % 2 == 0:
        return np.pi**(d / 2) / math.factorial(d // 2)
    return 2 * (4 * np.pi)**((d - 1) / 2) * math.factorial((d - 1) // 2) / math.factorial(d)


def _fit_surrogate(points, identity, nrand, cloud_size, rng):
    d = identity.shape[0]
    transform = identity
    if d > 1 and cloud_size > d:
        unscaled = rbf(points, identity)
        transform = _scaling_matrix(unscaled, d, nrand, cloud_size, rng)
    return rbf(points, transform)


def search(f, box, n, m, batch, resfile,
           rho0=0.5, p=1.0, nrand=10000, nrand_frac=0.05,
           executor=get_default_executor(), *, seed=None):
    """
    Minimize given expensive black-box function and save results into text file.

    Parameters
    ----------
    f : callable
        The objective function to be minimized.
    box : array-like of shape (d, 2)
        Finite lower and upper bounds for each of the d parameters.
    n : int
        Number of initial function calls.
    m : int
        Number of subsequent function calls.
    batch : int
        Number of function calls evaluated simultaneously (in parallel).
    resfile : str
        Text file to save results.
    rho0 : float, optional
        Initial "balls density".
    p : float, optional
        Rate of "balls density" decay (p=1 - linear, p>1 - faster, 0<p<1 - slower).
    nrand : int, optional
        Number of random samples that is generated for space rescaling.
    nrand_frac : float, optional
        Fraction of nrand that is actually used for space rescaling.
    executor : callable, optional
        Should have a map method and behave as a context manager.
        Allows the user to use various parallelisation tools
        as dask.distributed or pathos.
    seed : int, optional
        Seed for the sample design and subsequent search. The objective's own
        randomness is unaffected.
    """
    lower, upper = _validate_box(box)
    _validate_search_params(n, m, batch, rho0, p, nrand, nrand_frac)
    d = lower.size
    width = upper - lower
    rng = _random_generator(seed)

    # Round up to complete batches.
    n = ((n + batch - 1) // batch) * batch
    m = ((m + batch - 1) // batch) * batch
    points = np.zeros((n + m, d + 1))
    positions, values = points[:, :-1], points[:, -1]
    positions[:n] = latin(n, d, seed=rng)

    volume = _unit_ball_volume(d)
    identity = np.eye(d)
    cloud_size = int(nrand * min(nrand_frac, 1))

    with executor() as pool:
        for start in range(0, n, batch):
            stop = start + batch
            values[start:stop] = _evaluate_batch(f, positions[start:stop], pool, lower, width)
        fmax = float(np.max(np.abs(values[:n]))) or 1.0
        values[:n] /= fmax

        for start in range(n, n + m, batch):
            stop = start + batch
            fit = _fit_surrogate(points[:start], identity, nrand, cloud_size, rng)
            for index in range(start, stop):
                step = index - n
                decay = (m - 1 - step) / (m - 1) if m > 1 else 1.0
                radius = (rho0 * decay**p / (volume * index))**(1.0 / d)
                positions[index] = _next_point(fit, positions[:index], radius, rng)

            batch_values = _evaluate_batch(f, positions[start:stop], pool, lower, width)
            with np.errstate(over='ignore'):
                values[start:stop] = batch_values / fmax
            if not np.all(np.isfinite(values[start:stop])):
                raise ValueError("Objective values exceed the search normalization range")

    positions[:] = lower + positions * width
    values *= fmax
    points = points[values.argsort()]

    labels = [' par_'+str(i+1)+(7-len(str(i+1)))*' '+',' for i in range(d)]+[' f_value    ']
    np.savetxt(resfile, points, delimiter=',', fmt=' %+1.4e', header=''.join(labels), comments='')


def latin(n, d, *, seed=None):
    """Build an n-by-d Latin hypercube in the unit cube with an optional seed."""
    if n < 1 or d < 1:
        raise ValueError("Latin sampling requires positive n and d")
    if n == 1:
        return np.full((1, d), 0.5)

    rng = _random_generator(seed)
    grid = np.arange(n, dtype=float) / (n - 1)
    points = np.repeat(grid[:, None], d, axis=1)
    best_spread = np.sum(1.0 / pdist(points))

    for _ in range(1000):
        first, second = rng.integers(n, size=2)
        if first == second:
            continue
        dim = rng.integers(d)
        points[first, dim], points[second, dim] = points[second, dim], points[first, dim]
        spread = np.sum(1.0 / pdist(points))
        if spread < best_spread:
            best_spread = spread
        else:
            points[first, dim], points[second, dim] = points[second, dim], points[first, dim]

    return points


def rbf(points, T):
    """
    Build RBF-fit for given points (see Holmstrom, 2008 for details) using scaling matrix.

    Parameters
    ----------
    points : ndarray
        Array of multi-d points with corresponding values [[x1, x2, .., xd, val], ...].
    T : ndarray
        Scaling matrix.

    Returns
    -------
    fit : callable
        Function that returns the value of the RBF-fit at a given point.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or not points.shape[0] or points.shape[1] < 2:
        raise ValueError("RBF requires sample coordinates and one value per point")
    positions = points[:, :-1]
    n, d = positions.shape
    transform = np.atleast_2d(T)
    scaled = positions @ transform.T

    affine = np.column_stack((positions, np.ones(n)))
    system = np.zeros((n + d + 1, n + d + 1))
    system[:n, :n] = cdist(scaled, scaled)**3
    system[:n, n:] = affine
    system[n:, :n] = affine.T
    rhs = np.zeros(n + d + 1)
    rhs[:n] = points[:, -1]

    try:
        solution = np.linalg.solve(system, rhs)
    except np.linalg.LinAlgError:
        solution = np.linalg.lstsq(system, rhs, rcond=None)[0]
    weights, slope, intercept = solution[:n], solution[n:-1], solution[-1]

    def fit(x):
        x = np.asarray(x)
        radii = cdist(np.atleast_2d(x @ transform.T), scaled)[0]
        return (radii**3) @ weights + x @ slope + intercept

    return fit
