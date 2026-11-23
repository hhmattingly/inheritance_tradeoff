"""Generate the data for Figs. 1-3 of the main text.

All data come from the exact expected-density equation solved on a phenotype
grid (model.Grid); the theory is evaluated in make_figures.py.

Usage (from the repository root):
    python code/run_simulations.py [--force] [fig1] [fig2resp] [fig3a] [fig2c]
With no part names all parts are considered.  Each part is saved as
data/<part>.npz in the repository (model.DATA_DIR) and is only
computed if that file does not exist yet; --force recomputes it.  Rerun with
--force after changing parameters in this file.
"""

import sys

sys.dont_write_bytecode = True  # no __pycache__ in the repository

import time

import numpy as np

import model as m

EPS = 0.1  # selection strength used throughout, except the eps scan of Fig. 1(b)


def fig1():
    """Fig. 1(b) relaxation without selection and Fig. 2(a) steady distributions."""
    # (a) Relaxation of an initial distribution to the stationary one, no selection.
    rho_a = 0.8
    mu0, sd0 = 2.5, 0.7  # less peaked start (author, 2026-11-19; was 0.5)
    times = np.array([0.0, 1.0, 2.0, 4.0, 8.0])
    g = m.Grid(rho_a)
    p_init = np.exp(-(g.x - mu0) ** 2 / (2 * sd0 ** 2))
    p_init /= p_init.sum()
    A0 = g.generator(0.0, 1.0)
    dens_a = np.array([g.evolve(p_init, A0, t) / g.dx for t in times])

    # (b) Steady states under constant linear selection s(x) = x, weak to strong.
    rho_b = 0.9
    eps_b = np.array([0.1, 0.2, 0.5])  # 0.05 -> 0.1 (author, 2026-11-19)
    gb = m.Grid(rho_b)
    gauss = np.exp(-gb.x ** 2 / 2) / np.sqrt(2 * np.pi)
    dens_b_exact = np.array([gb.steady_state(e) / gb.dx for e in eps_b])

    np.savez(m.DATA_DIR / "fig1.npz", rho_a=rho_a, mu0=mu0, sd0=sd0,
             times=times, x_a=g.x, dens_a=dens_a, rho_b=rho_b,
             tau_b=m.tau_of_rho(rho_b), eps_b=eps_b, x_b=gb.x, gauss=gauss,
             dens_b_exact=dens_b_exact)


def fig2c():
    """Fig. 3(b): cycle-averaged growth rate when selection reverses every T, against tau_1."""
    Ts = np.array([5.0, 10.0, 20.0])
    taus_dense = np.geomspace(0.55, 40.0, 50)
    exact = np.array([[m.Grid(m.rho_of_tau(tau)).periodic_gain(EPS, T) / EPS ** 2
                       for tau in taus_dense] for T in Ts])
    np.savez(m.DATA_DIR / "fig2c.npz", eps=EPS, Ts=Ts, taus_dense=taus_dense,
             exact=exact)


def fig2resp():
    """Fig. 2(b): steady response chi_1 = (mean phenotype)/eps against tau_1 for the
    selection strengths of Fig. 2(a), from the exact density equation."""
    eps_list = np.array([0.1, 0.2, 0.5])  # same strengths as fig1 eps_b
    # relaxation rates 2(1 - rho) from 0.02 (tau_1 = 50) to 3, dense where the curves
    # are steep (author, 2026-11-19: extend to smaller rates)
    rates = np.concatenate([np.geomspace(0.02, 0.3, 28), np.linspace(0.33, 3.0, 40)])
    rhos_dense = 1.0 - rates / 2.0
    exact = np.zeros((len(eps_list), len(rhos_dense)))
    for j, r in enumerate(rhos_dense):
        # narrow offspring distributions for slow modes need a finer grid (801 points agree with 1601
        # to 1e-4 at tau_1 = 50)
        g = m.Grid(r, M=801 if rates[j] < 0.2 else 401)
        for i, e in enumerate(eps_list):
            exact[i, j] = g.mean(g.steady_state(e)) / e
    np.savez(m.DATA_DIR / "fig2resp.npz", eps=eps_list, rhos_dense=rhos_dense,
             taus_dense=m.tau_of_rho(rhos_dense), exact=exact)


def fig3a():
    """Fig. 3(a): growth rate over one cycle in the periodic state, s = +x and -x
    alternating every T = 20, for relaxation times below, at, and above the optimum."""
    T = 20.0
    taus = m.tau_opt_weak(T) * np.array([1 / 3, 1.0, 3.0])  # tau_1/tau_1^* = 1/3, 1, 3
    times, gains = [], []
    for tau in taus:
        g = m.Grid(m.rho_of_tau(tau), M=801 if tau >= 20 else 401)
        t, lam = g.periodic_growth(EPS, T)
        times.append(t)
        gains.append((lam - 1.0) / EPS ** 2)
    np.savez(m.DATA_DIR / "fig3a.npz", eps=EPS, T=T, taus=taus, t=np.array(times),
             gain=np.array(gains))


PARTS = ["fig1", "fig2resp", "fig3a", "fig2c"]  # one data file per panel group


def ensure(part, force=False):
    """Return the data file for a part, computing it only if needed."""
    path = m.DATA_DIR / f"{part}.npz"
    if force or not path.exists():
        m.DATA_DIR.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        print(f"{part}: computing ...", flush=True)
        globals()[part]()
        print(f"{part}: done in {time.time() - t0:.0f} s", flush=True)
    return path


if __name__ == "__main__":
    force = "--force" in sys.argv[1:]
    parts = [a for a in sys.argv[1:] if a != "--force"] or PARTS
    for part in parts:
        path = ensure(part, force)
        if not force:
            print(f"{part}: using {path}", flush=True)
