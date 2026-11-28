"""Shared model code for the figures.

Binary fission with Gaussian inheritance and selection on the division rate,
in the units and notation of the main text:

* time is measured in mean division times without selection;
* the phenotype x is standardized, so the stationary distribution is N(0, 1);
* a daughter of a parent with phenotype x has phenotype rho*x + sqrt(1-rho^2)*Z;
* selection changes the division rate to 1 + eps*s(x); here s(x) = sigma*x with
  sigma = +1 or -1 (a profile proportional to H_1, so only mode 1 is selected).

Two descriptions of the same model are provided:

* theory: the weak-selection limit, and the steady state beyond weak selection
  from the equations for the mean and variance with the third cumulant neglected
  (Supplemental Material, Sec. III),
* the exact expected-density equation, solved on a phenotype grid (finite eps).
"""

from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATA_DIR = REPO / "data"  # one <part>.npz per panel group
FIG_DIR = REPO / "figures"

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq


# --------------------------------------------------------------------------
# Weak-selection theory
# --------------------------------------------------------------------------

def tau_of_rho(rho, i=1):
    """Relaxation time of mode i under fission, tau_i = 1/[2(1 - rho^i)]."""
    return 1.0 / (2.0 * (1.0 - rho ** i))


def rho_of_tau(tau):
    """Parent-offspring correlation that gives mode 1 the relaxation time tau."""
    return 1.0 - 1.0 / (2.0 * tau)


def finite_epoch_factor(tau, T):
    """F(tau) = 1 - (2 tau / T) tanh(T / 2 tau)."""
    u = T / (2.0 * tau)
    return 1.0 - np.tanh(u) / u


def periodic_gain(tau, T):
    """(Lambda_bar - 1)/(eps^2 s_1^2) for opposite profiles in equal epochs."""
    return (tau - 1.0) * finite_epoch_factor(tau, T)


def tau_opt_weak(T):
    """Exact weak-selection optimum: the tau that maximizes periodic_gain(tau, T)."""
    from scipy.optimize import minimize_scalar
    res = minimize_scalar(lambda tau: -periodic_gain(tau, T), bounds=(1.0, 2.0 * T),
                          method="bounded", options={"xatol": 1e-8})
    return res.x


T_STAR = brentq(lambda t: t - np.tanh(2 * t / (2 - t * t)), 0.5, 0.99)


def tau_opt(T):
    """Optimal relaxation time tau* of the main text (long epochs), to O(1)."""
    t = T_STAR
    return (2 - t * t) / (4 * t) * T + (2 - t * t) / (2 * (3 * t * t - 2))


# --------------------------------------------------------------------------
# Beyond weak selection, s(x) = x (SM, Sec. III B; third cumulant neglected)
# --------------------------------------------------------------------------

def alpha_coef(rho):
    """alpha = tau_1 - 2 tau_2 + 2 = 2 - 1/(2(1 + rho)), Eq. (alpha) of the SM."""
    return 2.0 - 1.0 / (2.0 * (1.0 + rho))


def steady_closed(eps, rho):
    """Steady state under s(x) = x, Eqs. (closed) and (var).

    Returns (chi1, mean, var): the steady response chi_1 = (Lambda - 1)/eps^2,
    the mean phenotype eps*chi_1, and the variance Lambda/[1 + alpha (Lambda - 1)].
    """
    t1, alpha = tau_of_rho(rho), alpha_coef(rho)
    chi1 = 2.0 * (t1 - 1.0) / (1.0 + np.sqrt(1.0 + 4.0 * alpha * eps**2 * (t1 - 1.0)))
    g = eps**2 * chi1  # Lambda - 1
    return chi1, eps * chi1, (1.0 + g) / (1.0 + alpha * g)


# --------------------------------------------------------------------------
# Exact expected-density equation on a phenotype grid
# --------------------------------------------------------------------------

class Grid:
    """Discretized offspring distribution and generators for the expected density.

    Densities are stored as masses per grid cell; divide by dx for a density.
    """

    def __init__(self, rho, L=8.0, M=401):
        self.rho = rho
        self.x = np.linspace(-L, L, M)
        self.dx = self.x[1] - self.x[0]
        var = 1.0 - rho ** 2
        K = np.exp(-(self.x[:, None] - rho * self.x[None, :]) ** 2 / (2 * var))
        self.P = K / K.sum(axis=0, keepdims=True)  # P[x', x], column-stochastic
        self.I = np.eye(M)

    def generator(self, eps, sign):
        """A with dn/dt = A n: A = (2P - I) diag(1 + eps*sign*x)."""
        rate = np.clip(1.0 + eps * sign * self.x, 0.0, None)
        return (2.0 * self.P - self.I) * rate[None, :]

    def evolve(self, p, A, t):
        """Normalized distribution after time t under the generator A."""
        n = expm(A * t) @ p
        return n / n.sum()

    def steady_state(self, eps, sign=1.0):
        """Normalized steady state under constant selection (Perron vector)."""
        w, v = np.linalg.eig(self.generator(eps, sign))
        p = np.abs(np.real(v[:, np.argmax(np.real(w))]))
        return p / p.sum()

    def mean(self, p):
        return float(self.x @ p)

    def periodic_gain(self, eps, T):
        """Exact (Lambda_bar - 1) for s = x in epoch A and s = -x in epoch B.

        Floquet growth rate: log of the dominant eigenvalue of the one-cycle
        propagator, divided by the cycle length 2T.  The neutral rate one is
        subtracted inside the exponentials to avoid overflow.
        """
        UA = expm((self.generator(eps, +1.0) - self.I) * T)
        UB = expm((self.generator(eps, -1.0) - self.I) * T)
        mu = np.max(np.real(np.linalg.eigvals(UB @ UA)))
        return np.log(mu) / (2.0 * T)

    def periodic_growth(self, eps, T, n_steps=200):
        """Exact growth rate Lambda(t) over one cycle [0, 2T] in the periodic state,
        for s = x in epoch A (0 < t < T) and s = -x in epoch B.

        The periodic state at the start of epoch A is the dominant eigenvector of
        the one-cycle propagator; Lambda(t) is the mean division rate. Returns the
        times and Lambda(t) at n_steps + 1 points per epoch (both epoch ends)."""
        AA, AB = self.generator(eps, +1.0), self.generator(eps, -1.0)
        UA = expm((AA - self.I) * T)
        UB = expm((AB - self.I) * T)
        w, v = np.linalg.eig(UB @ UA)
        p = np.abs(np.real(v[:, np.argmax(np.real(w))]))
        p /= p.sum()
        dt = T / n_steps
        times, rates = [], []
        for k, (A, sign) in enumerate([(AA, +1.0), (AB, -1.0)]):
            rate = np.clip(1.0 + eps * sign * self.x, 0.0, None)
            step = expm((A - self.I) * dt)
            for j in range(n_steps + 1):
                times.append(k * T + j * dt)
                rates.append(float(rate @ p))
                if j < n_steps:
                    p = step @ p
                    p /= p.sum()
        return np.array(times), np.array(rates)
