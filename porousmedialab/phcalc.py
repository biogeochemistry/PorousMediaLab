from numbers import Real
import warnings

import numpy as np
import scipy.optimize as spo


_LN10 = np.log(10.0)
_REL_TOL = 4.0 * np.finfo(float).eps
# Stop on a Newton step only where the charge balance is close to linear.
# Coarser tolerances stop on the bracket width instead.
_NEWTON_STOP = 1e-3


class _ChargeBoundsError(ValueError):
    """The total solute charge bounds are not finite."""


class Neutral(object):
    """A nonreactive ion class.

    This object defines things like K+ and Cl-, which contribute to the
    overall charge balance, but do not have any inherent reactivity with
    water.

    Parameters
    ----------
    charge : int
        The formal charge of the ion.

    conc : float
        The concentration of this species in solution.

    Attributes
    ----------
    charge : int
        The formal charge of the ion.

    conc : float
        The concentration of this species in solution.

    """

    def __init__(self, charge=None, conc=None):
        if charge is None:
            raise ValueError(
                "The charge for this ion must be defined.")

        self.charge = charge
        self.conc = conc

    def alpha(self, pH):
        '''Return the fraction of each species at a given pH.

        Parameters
        ----------
        pH : int, float, or Numpy Array
            These are the pH value(s) over which the fraction should be
            returned.

        Returns
        -------
        Numpy NDArray
            Because this is a non-reactive ion class, this function will
            always return a Numpy array containing just 1.0's for all pH
            values.

        '''
        length = 1 if np.ndim(pH) == 0 else len(pH)
        return np.ones((length, 1))

    def _charge_moments(self, pH):
        return float(self.charge), 0.0


class Acid(object):
    '''An acidic species class.

    This object is used to calculate a number of parameters related to a weak
    acid in an aqueous solution.

    Parameters
    ----------
    Ka : None (default), float, list, Numpy Array
        This defines the Ka values for all acidic protons in this species. It
        can be a single Ka value (float), a list of floats, or a Numpy array
        of floats. Either this value or pKa needs to be defined. The other
        will then be calculated from the given values.

    pKa : None (default), float, list, Numpy Array
        The pKa value(s) for all the acidic protons in this species.  This
        follows the same rules as Ka (See Ka description for more details),
        and either this value or Ka must be defined.

    charge : None (default), int
        This is the charge of the fully protonated form of this acid. This
        must be a finite scalar. The charge property is a read-only float
        array with the charge of each species, from most to least protonated.

    conc : None (default), float
        The formal concentration of this acid in solution. This value must be
        defined.

    Note
    ----
    There is no corresponding Base object. To define a base, you must use a
    combination of an Acid and Neutral object. See the documentation for
    examples.

    '''

    def __init__(self, Ka=None, pKa=None, charge=None, conc=None):
        if Ka is None and pKa is None:
            raise ValueError("You must define either Ka or pKa values.")
        if charge is None:
            raise ValueError("The maximum charge for this acid must be defined.")
        if np.ndim(charge) != 0 or not np.isfinite(charge):
            raise ValueError("The maximum charge for this acid must be a finite scalar.")

        self._max_charge = charge
        if Ka is None:
            self.pKa = pKa
        else:
            self.Ka = Ka
        self.conc = conc

    @property
    def Ka(self):
        """Dissociation constants in descending order as a read-only array."""
        return self._Ka

    @Ka.setter
    def Ka(self, value):
        Ka = np.array(value, dtype=float, ndmin=1)
        _validate_acid_shape(Ka, "Ka")
        if not np.all(np.isfinite(Ka) & (Ka > 0)):
            raise ValueError("Ka values must be finite and positive.")
        Ka.sort()
        Ka = Ka[..., ::-1].copy()
        self._set_constants(-np.log10(Ka), Ka)

    @property
    def charge(self):
        """Species charges from most to least protonated as a read-only array."""
        return self._charges

    @property
    def pKa(self):
        """Dissociation exponents in ascending order as a read-only array."""
        return self._pKa

    @pKa.setter
    def pKa(self, value):
        pKa = np.array(value, dtype=float, ndmin=1)
        _validate_acid_shape(pKa, "pKa")
        if not np.all(np.isfinite(pKa)):
            raise ValueError("pKa values must be finite.")
        pKa.sort()
        with np.errstate(over='ignore', under='ignore'):
            Ka = 10.0**(-pKa)
        if not np.all(np.isfinite(Ka) & (Ka > 0)):
            raise ValueError("pKa must convert to finite, positive Ka values.")
        self._set_constants(pKa, Ka)

    def _set_constants(self, pKa, Ka):
        pKa.flags.writeable = False
        Ka.flags.writeable = False
        self._pKa, self._Ka = pKa, Ka
        zeros = np.zeros(pKa.shape[:-1] + (1,))
        self._log_beta = np.concatenate((zeros, -_LN10 * np.cumsum(pKa, axis=-1)), axis=-1)
        self._k = np.arange(pKa.shape[-1] + 1, dtype=float)
        charges = np.asarray(self._max_charge - self._k, dtype=float)
        charges.flags.writeable = False
        self._charges = charges

    def _alpha_2d(self, pH):
        if self.pKa.ndim == 2 and np.size(pH) not in (1, self.pKa.shape[0]):
            raise ValueError("pH must be scalar or have one value per pKa row.")
        log_terms = self._log_beta + _LN10 * np.multiply.outer(np.ravel(pH), self._k)
        # Shift the largest log weight to zero before exponentiating.
        log_terms -= log_terms.max(axis=1, keepdims=True)
        weights = np.exp(log_terms)
        return weights / weights.sum(axis=1, keepdims=True)

    def alpha(self, pH):
        """Return the fractions in order from most to least protonated.

        With uniform constants, scalar and one-element inputs return a
        one-dimensional array. With per-node constants, each row corresponds
        to one node and a scalar pH applies at all nodes. The supported range
        is |pH| < 300 / max(1, n), where n is the number of dissociable protons.
        """
        pH = np.asarray(pH, dtype=float)
        fractions = self._alpha_2d(pH)
        return fractions[0] if self.pKa.ndim == 1 and pH.size == 1 else fractions

    def _charge_moments(self, pH):
        # Weight the charges directly. Subtracting the mean proton count from
        # the maximum charge cancels when a neutral species dominates.
        fractions = self._alpha_2d(pH)
        mean = fractions @ self._charges
        variance = (fractions * (self._charges - mean[:, None])**2).sum(axis=1)
        if self.pKa.ndim == 2:
            return mean, variance
        shape = np.shape(pH)
        return mean.reshape(shape), variance.reshape(shape)


def _validate_acid_shape(value, name):
    if value.ndim not in (1, 2) or (value.ndim == 2 and value.shape[0] == 0):
        raise ValueError(f"{name} must be a scalar, a sequence, or a nonempty per-node array.")


def _validate_pkw(value, nodes=None):
    if np.iscomplexobj(value):
        raise ValueError("pKw must be real.")
    pKw = np.array(value, dtype=float)
    if pKw.ndim == 1 and pKw.size and (nodes is None or pKw.size == nodes):
        if np.all(np.isfinite(pKw)):
            pKw.flags.writeable = False
            return pKw
    if pKw.ndim == 0 and np.isfinite(pKw):
        return float(pKw)
    raise ValueError("pKw must be finite and scalar or have one value per node.")


def _validate_conc_to_molar(value):
    if isinstance(value, Real) and not isinstance(value, (bool, np.timedelta64)):
        try:
            scale = float(value)
        except OverflowError:
            scale = np.inf
        if 0 < scale < np.inf:
            return scale
    raise ValueError("conc_to_molar must be a positive finite real scalar.")


def _water_ph(charge, pKw=14.0):
    """Solve the water charge balance with a constant added charge."""
    # Use half the quadratic denominator to avoid summing two large terms.
    water = 2.0 * 10.0**(-0.5 * np.asarray(pKw))
    half_denominator = 0.5 * np.abs(charge) + 0.5 * np.hypot(charge, water)
    log_term = np.log10(half_denominator)
    return np.where(charge >= 0, pKw + log_term, -log_term)


class System(object):
    """Solve the aqueous charge balance of Acid and Neutral species.

    Pass all species in the solution to the constructor. pKw can be a scalar
    or a per-node array. conc_to_molar converts concentrations to mol/L.
    pHsolution contains pH roots and absolute molar charge residuals. After
    a single-node solve, pH is also available as a numpy.float64.
    """

    _pKw = 14.0
    _conc_to_molar = 1.0

    def __init__(self, *species, pKw=14.0, conc_to_molar=1.0):
        self.species = species
        self.pKw = pKw
        self.conc_to_molar = conc_to_molar

    @property
    def pKw(self):
        return self._pKw

    @pKw.setter
    def pKw(self, value):
        self._pKw = _validate_pkw(value)

    @property
    def conc_to_molar(self):
        return self._conc_to_molar

    @conc_to_molar.setter
    def conc_to_molar(self, value):
        self._conc_to_molar = _validate_conc_to_molar(value)

    def _has_node_constants(self):
        return np.ndim(self.pKw) == 1 or any(
            isinstance(species, Acid) and species.pKa.ndim == 2 for species in self.species)

    def _concentrations(self, concs=None):
        if concs is None:
            concs = [species.conc for species in self.species]
        concentrations = []
        for species, concentration in zip(self.species, concs):
            concentration = np.asarray(concentration, dtype=float)
            if not np.all(np.isfinite(concentration)):
                raise ValueError("Species concentrations must be finite to solve the pH.")
            if isinstance(species, Acid) and np.any(concentration < 0):
                raise ValueError("Acid concentrations must be non-negative to ensure a unique pH.")
            concentrations.append(concentration)
        return concentrations

    def _charge_balance(self, pH, concs):
        """Return the signed charge balance and its derivative with respect to pH."""
        charge, variance = 0.0, 0.0
        for species, concentration in zip(self.species, concs):
            mean_charge, proton_variance = species._charge_moments(pH)
            charge = charge + concentration * mean_charge
            variance = variance + concentration * proton_variance

        # Add water last so balanced strong-ion charges cancel exactly.
        # With nonnegative acid totals, water keeps the derivative strictly
        # negative. Large charges can still overflow it in floating point.
        with np.errstate(over='ignore'):
            h = 10.0**(-pH)
            oh = 10.0**(pH - self.pKw)
            derivative = -_LN10 * (h + oh + self.conc_to_molar * variance)
        return self.conc_to_molar * charge + (h - oh), derivative

    def _bracket(self, concs):
        """Bound the root using the minimum and maximum solute charges."""
        charge_min, charge_max = 0.0, 0.0
        # Overflowing products or sums give non-finite endpoints, rejected by the caller.
        with np.errstate(over='ignore', invalid='ignore'):
            for species, concentration in zip(self.species, concs):
                if isinstance(species, Acid):
                    # _concentrations validated Acid totals as nonnegative and
                    # charges descend, so the endpoints bound each product.
                    charges = species.charge
                    if species.pKa.ndim == 2:
                        concentration = np.broadcast_to(concentration, species.pKa.shape[:1])
                    charge_min = charge_min + concentration * charges[-1]
                    charge_max = charge_max + concentration * charges[0]
                else:
                    neutral = concentration * float(species.charge)
                    charge_min = charge_min + neutral
                    charge_max = charge_max + neutral

        # The constant-charge balances bound the true balance at every pH.
        # Padding their roots gives strict opposite signs without expansion.
        m, pKw = self.conc_to_molar, self.pKw
        if np.ndim(pKw) and np.shape(charge_min) not in ((), (1,), pKw.shape):
            raise ValueError("pKw must have one value per node.")
        return _water_ph(m * charge_min, pKw) - 0.1, _water_ph(m * charge_max, pKw) + 0.1

    def _solve_ph(self, guess=None, concs=None, xtol=1e-12, maxiter=100):
        """Solve the charge balance at every node with safeguarded Newton steps."""
        if not (np.isfinite(xtol) and xtol > 0):
            raise ValueError("tol must be positive and finite.")
        concs = self._concentrations(concs)
        lo, hi = self._bracket(concs)
        if not (np.isfinite(lo) & np.isfinite(hi)).all():
            raise _ChargeBoundsError("The total solute charge bounds must be finite "
                                     "to bracket the pH.")
        lo, hi = np.atleast_1d(lo), np.atleast_1d(hi)
        midpoint = 0.5 * (lo + hi)
        if guess is None:
            x = midpoint
        else:
            guess = np.asarray(guess, dtype=float)
            x = np.clip(np.where(np.isfinite(guess), guess, midpoint), lo, hi)

        done = np.zeros(x.shape, dtype=bool)
        previous = hi - lo
        for nit in range(1, maxiter + 1):
            f, df = self._charge_balance(x, concs)
            lo = np.where(f > 0, x, lo)
            hi = np.where(f < 0, x, hi)
            # An unrepresentable derivative must trigger bisection, not a
            # zero Newton step that would look like convergence.
            step = np.divide(f, df, out=np.full_like(x, np.inf),
                             where=np.isfinite(f) & np.isfinite(df))
            newton = x - step
            step_size = np.abs(step)
            width = hi - lo
            tol = xtol + _REL_TOL * np.abs(x)
            small = np.isfinite(step_size) & (step_size <= np.minimum(tol, _NEWTON_STOP))
            narrow = width <= tol
            # Finish a narrow bracket at its midpoint so the width bounds the
            # error. Clipping keeps a small Newton step inside the bracket.
            bisect = ~small & (narrow | (newton <= lo) | (newton >= hi)
                               | (step_size > 0.5 * previous))
            candidate = np.where(bisect, 0.5 * (lo + hi), np.minimum(np.maximum(newton, lo), hi))
            x = np.where(done | (f == 0), x, candidate)
            done = done | small | (f == 0) | narrow
            if done.all():
                return x, nit, True
            previous = np.where(bisect, width, step_size)

        warnings.warn("pH root finding did not converge.", RuntimeWarning, stacklevel=3)
        return x, maxiter, False

    def _set_solution(self, x, nit, converged, fun=None):
        """Set pHsolution from the roots and their diagnostics."""
        if fun is None:
            fun = self._diff_pos_neg(x.item() if x.size == 1 else x)
        self.pHsolution = spo.OptimizeResult(
            x=x, fun=fun, success=converged, status=int(not converged),
            message='Root finding converged.' if converged else 'Root finding did not converge.',
            nit=nit, nfev=nit + 1)

    def _diff_pos_neg(self, pH):
        """Return the absolute charge imbalance with the same shape as pH."""
        concs = [np.asarray(species.conc, dtype=float) for species in self.species]
        balance, _ = self._charge_balance(np.asarray(pH, dtype=float), concs)
        return np.abs(balance)

    def pHsolve(self, guess=7.0, guess_est=False, est_num=1500, method=None, tol=None):
        """Solve for pH and set pHsolution to the solver result.

        The default solver uses bracketed Newton-bisection. It clips the
        starting guess to the bracket and uses the midpoint for a non-finite
        guess. The absolute pH tolerance (tol) defaults to 1e-12.

        Passing a SciPy minimization method is deprecated. That path keeps
        its default tolerance of 1e-5 and still uses est_num points to
        estimate the starting pH when guess_est is true. On the default path,
        guess_est=True is deprecated and has no effect.
        """
        if method is not None:
            warnings.warn("pHsolve(method=...) is deprecated. Omit it to use the bracketed "
                          "root finder.", DeprecationWarning, stacklevel=2)
            self.pHsolution = self._minimize_ph(guess, guess_est, est_num, method, tol)
        else:
            if guess_est:
                warnings.warn("pHsolve(guess_est=True) is deprecated and has no effect on the "
                              "bracketed root finder.", DeprecationWarning, stacklevel=2)
            # pHsolve accepts a single guess. Lab supplies profiles via _solve_ph.
            if guess is not None:
                guess = np.asarray(guess, dtype=float).item()
            x, nit, converged = self._solve_ph(guess, xtol=1e-12 if tol is None else tol)
            self._set_solution(x, nit, converged)
        if len(self.pHsolution.x) == 1:
            self.pH = np.float64(self.pHsolution.x[0])

    def _minimize_ph(self, guess, guess_est, est_num, method, tol):
        if guess_est:
            phs = np.linspace(0, np.asarray(self.pKw).item(), est_num)
            guess = phs[self._diff_pos_neg(phs).argmin()]
        result = spo.minimize(
            self._diff_pos_neg, float(np.asarray(guess, dtype=float).item()),
            method=method, tol=1e-5 if tol is None else tol)
        if not result.success:
            warnings.warn("Unsuccessful pH optimization: %s" % result.message,
                          RuntimeWarning, stacklevel=3)
        return result
