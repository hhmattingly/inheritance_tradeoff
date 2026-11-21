"""Make Figs. 1-3 of main text v3 from the data written by run_simulations.py.

Usage (from this folder, with the project venv):
    python make_figures.py [fig1] [fig2] [fig3]
Writes figures/fig1_v3.pdf, fig2_v3.pdf and fig3_v3.pdf in the Overleaf project.  Saved
data are reused; only missing data are computed (see run_simulations.py).  The v2 figures
(figures/fig1.pdf, fig2.pdf, weak-selection theory) are kept as they are.

Figures (reorganized 2026-11-19 at the author's request):
  Fig. 1  (a) schematic of inheritance at a division; (b) relaxation without selection.
  Fig. 2  (a) steady distributions under s(x) = x for three selection strengths;
          (b) steady response against relaxation rate for the same strengths.
  Fig. 3  (a) growth rate over one cycle when selection reverses every T;
          (b) cycle-averaged growth rate against relaxation time.

Line styles are the same in every panel: a thick, translucent band is the
exact expected-density equation; a thin line in a darker shade of the same
color, drawn on top, is the theory; a dashed black line is the stationary
distribution without selection.  Theory (v3): steady states beyond weak
selection, Eq. (closed); the periodic growth rate in the weak-selection limit.
"""

import sys

sys.dont_write_bytecode = True  # keep __pycache__ out of the synced folder

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, FancyArrowPatch

import model as m
from run_simulations import ensure

# Colors: categorical slots 1-3 and the blue ramp of the reference palette.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SERIES = [BLUE, ORANGE, AQUA]
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]  # light -> dark
INK, INK2, MUTED, HAIR = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"

WIDTH = 246 / 72.27  # PRL reprint \columnwidth (246 pt), so figure text prints at its set size
FONT = 10  # axis labels, tick labels; panel letters are FONT + 1
SMALL = 9  # legend entries and inset text (author's choice, 2026-11-19)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "font.size": FONT,
    "axes.labelsize": FONT,
    "xtick.labelsize": FONT,
    "ytick.labelsize": FONT,
    "legend.fontsize": SMALL,
    "legend.handletextpad": 0.5,
    "legend.labelspacing": 0.3,
    "axes.linewidth": 0.6,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "savefig.dpi": 600,
})

# One style per description of the model, the same in every panel.
EXACT = dict(ls="-", lw=2.8, alpha=0.6, solid_capstyle="round", zorder=2)
THEORY = dict(ls="-", lw=1.0, solid_capstyle="round", zorder=3)


def dark(color, f=0.4):
    """A darker shade of a color, for theory lines drawn on top of its band."""
    rgb = np.array(matplotlib.colors.to_rgb(color))
    return tuple((1 - f) * rgb)


def light(color, f=0.45):
    """A lighter shade of a color (mixed with white)."""
    rgb = np.array(matplotlib.colors.to_rgb(color))
    return tuple(rgb + f * (1 - rgb))


# Fig. 3(a): three relaxation times at T = 20, in shades of the T = 20 color of Fig. 3(b).
GREENS = [light(AQUA, 0.35), AQUA, dark(AQUA, 0.35)]
REFERENCE = dict(color=INK, ls=(0, (3, 2)), lw=0.9, zorder=1)  # behind the curves
OPTIMUM = dict(marker="v", ms=8, ls="none", mec="white", mew=0.7, zorder=5)  # author, 2026-11-19
DOT = dict(marker="o", ms=4.5, ls="none", mec="white", mew=0.5, zorder=6)


def style_key(fig, extra=(), theory=True, top=1.0):
    """Figure-wide legend for line styles, the same across figures."""
    handles = [Line2D([], [], color=INK2, label="Exact", **EXACT)]
    if theory:
        handles.append(Line2D([], [], color=dark(INK2), label="Theory", **THEORY))
    handles += list(extra)
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
               bbox_to_anchor=(0.5, top), handlelength=1.4, columnspacing=0.8,
               borderaxespad=0.1)


def layout_with_panel_labels(fig, labelled_axes, gap=0.08, top=0.95):
    """Tight layout with a small outer pad, then panel letters level with the top
    of each axes and left-aligned with the leftmost y-axis label, so that they sit
    above the y-label column instead of reserving a blank strip on the left. The
    axes are then narrowed from the left, if needed, so that their tick labels
    stay at least `gap` inches clear of the letters. Axes without a y-axis label
    (the schematic) follow the same horizontal shift."""
    fig.tight_layout(pad=0.3, h_pad=0.8, rect=(0, 0, 1, top))
    fig.canvas.draw()
    to_fig = fig.transFigure.inverted()
    with_label = [ax for ax, _ in labelled_axes if ax.get_ylabel()]
    x0 = min(to_fig.transform(ax.yaxis.label.get_window_extent())[0][0]
             for ax in with_label)
    letters = [fig.text(x0, ax.get_position().y1, s, fontsize=FONT + 1, va="top",
                        ha="left", color=INK) for ax, s in labelled_axes]
    fig.canvas.draw()
    letters_right = max(to_fig.transform(t.get_window_extent())[1][0] for t in letters)
    ticks_left = min(to_fig.transform(lbl.get_window_extent())[0][0]
                     for ax in with_label for lbl in ax.get_yticklabels()
                     if lbl.get_text())
    shift = letters_right + gap / fig.get_figwidth() - ticks_left
    if shift > 0:
        for ax, _ in labelled_axes:
            pos = ax.get_position()
            ax.set_position([pos.x0 + shift, pos.y0, pos.width - shift, pos.height])


OUT = {"fig1": "fig1_v3.pdf", "fig2": "fig2_v3.pdf", "fig3": "fig3_v3.pdf"}


def normal(x, mean, var):
    return np.exp(-(x - mean) ** 2 / (2 * var)) / np.sqrt(2 * np.pi * var)


def cell(ax, x, y, w=0.5, h=0.15, **kw):
    """A rod-shaped cell centered at (x, y), in data coordinates."""
    ax.add_patch(Ellipse((x, y), w, h, facecolor=kw.get("fc", "white"),
                         edgecolor=kw.get("ec", INK2), lw=0.8, zorder=kw.get("zorder", 6)))


def fig1(out=None, height=2.85):
    """(a) schematic: a parent of phenotype x divides into two daughters whose
    phenotypes are drawn from P(x'|x) = N(rho x, 1 - rho^2); (b) relaxation of a
    normal distribution to p0 without selection (exact density equation)."""
    d = np.load(ensure("fig1"))
    rho = 0.6  # schematic only, so that x and rho x are well apart
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(WIDTH, height),
                                   gridspec_kw=dict(height_ratios=[0.6, 1.0]))
    xlim = (-3.5, 4.5)  # no style key (author, 2026-11-19): the caption gives the line styles

    # (a) schematic of one division, on the phenotype axis of panel (b)
    xs = np.linspace(*xlim, 400)
    xp = 2.0  # parent phenotype; the schematic sits over the empty space above p0 (author)
    ax0.plot(xs, 0.62 * np.exp(-xs ** 2 / 2), **REFERENCE)
    kernel = 0.62 / np.sqrt(1 - rho ** 2) * np.exp(-(xs - rho * xp) ** 2 / (2 * (1 - rho ** 2)))
    ax0.fill_between(xs, 0, kernel, color=RAMP[0], alpha=0.45, lw=0, zorder=2)
    ax0.plot(xs, kernel, color=BLUE, lw=1.0, zorder=3)
    y_parent, y_daughter = 1.05, 0.11  # lowered (author, 2026-11-19)
    cell(ax0, xp, y_parent)
    daughters = [0.55, 1.75]
    for xd in daughters:
        cell(ax0, xd, y_daughter, fc=RAMP[0], ec=BLUE)
        ax0.add_patch(FancyArrowPatch((xp, y_parent - 0.1), (xd, y_daughter + 0.12),
                                      arrowstyle="-|>", mutation_scale=7, lw=0.7,
                                      color=INK2, shrinkA=2, shrinkB=2, zorder=5,
                                      connectionstyle="arc3,rad=0.0"))
    ax0.text(xp - 0.4, y_parent, r"Division rate $1+\epsilon\,s(x)$",
             ha="right", va="center", fontsize=SMALL, color=INK)
    ax0.text(rho * xp + 1.05, 0.6, r"$\mathcal{P}(x'|x)$",
             ha="left", va="center", fontsize=SMALL, color=BLUE)
    ax0.set_xlim(*xlim)
    ax0.set_ylim(0, 1.2)
    ax0.set_yticks([])
    ax0.spines["left"].set_visible(False)
    ax0.set_xticks([rho * xp, xp])
    ax0.set_xticklabels([r"$\rho x$", r"$x$"])
    ax0.tick_params(axis="x", length=2.5, pad=1.5)

    # (b) relaxation to the stationary distribution, no selection
    ax1.plot(d["x_b"], d["gauss"], **REFERENCE)
    for k, t in enumerate(d["times"]):
        ax1.plot(d["x_a"], d["dens_a"][k], color=RAMP[k], label=fr"$t={t:g}$",
                 **EXACT)
    ax1.set_xlim(*xlim)
    ax1.set_ylim(0, 0.66)
    ax1.set_yticks([0, 0.2, 0.4, 0.6])
    ax1.set_xlabel(r"Phenotype $x$")
    ax1.set_ylabel(r"$p(x,t)$")
    ax1.legend(loc="upper left", ncol=2, handlelength=1.3, columnspacing=0.8,
               borderaxespad=0.2)

    layout_with_panel_labels(fig, [(ax0, "(a)"), (ax1, "(b)")], top=1.0)
    fig.savefig(out or m.FIG_DIR / OUT["fig1"])
    plt.close(fig)


def fig2(out=None, height=3.05):
    """(a) steady distributions under s(x) = x at tau_1 = 5, theory drawn as normal
    densities with the closed-form mean and variance; (b) steady response against
    the relaxation rate for the same selection strengths, with dots at tau_1 = 5."""
    d = np.load(ensure("fig1"))
    r = np.load(ensure("fig2resp"))
    # panel (a) shorter than (b) (author, 2026-11-19)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(WIDTH, height),
                                   gridspec_kw=dict(height_ratios=[0.75, 1.0]))
    rho_b = float(d["rho_b"])
    assert np.allclose(d["eps_b"], r["eps"])

    # (a) steady states under linear selection s(x) = x, weak to strong
    ax1.plot(d["x_b"], d["gauss"], **REFERENCE)
    for k, e in enumerate(d["eps_b"]):
        c = SERIES[k]
        ax1.plot(d["x_b"], d["dens_b_exact"][k], color=c, label=fr"$\epsilon={e:g}$",
                 **EXACT)
        _, mean, var = m.steady_closed(e, rho_b)
        ax1.plot(d["x_b"], normal(d["x_b"], mean, var), color=dark(c), **THEORY)
    ax1.set_xlim(-3.5, 4.5)  # profiles centered (author, 2026-11-19)
    ax1.set_ylim(0, 0.5)  # just above the tallest profile (author, 2026-11-19)
    ax1.set_yticks([0, 0.2, 0.4])
    ax1.set_xlabel(r"Phenotype $x$")
    ax1.set_ylabel(r"$p^\infty(x)$")
    # only the line styles are labelled here; the epsilon colors are labelled in (b)
    # (author, 2026-11-19). Line styles as a legend on the right of panel (a), not a
    # key above the figure.
    styles = [Line2D([], [], color=INK2, label="Exact", **EXACT),
              Line2D([], [], color=dark(INK2), label="Theory", **THEORY),
              Line2D([], [], label=r"$p^{(0)}$", **REFERENCE)]
    ax1.legend(handles=styles, loc="upper left", handlelength=1.3, borderaxespad=0.2)

    # (b) speed-response trade-off and its saturation: steady response against
    # the relaxation rate (author's choice); dots mark tau_1 = 5, the distributions of (a)
    ax2.axhline(0, color=HAIR, lw=0.6, zorder=0)
    rate_th = np.geomspace(0.02, 2.0, 400)
    for k, e in enumerate(r["eps"]):
        c = SERIES[k]
        ax2.plot(1.0 / r["taus_dense"], r["exact"][k], color=c, label=fr"$\epsilon={e:g}$",
                 **EXACT)
        ax2.plot(rate_th, m.steady_closed(e, m.rho_of_tau(1.0 / rate_th))[0],
                 color=dark(c), **THEORY)
        mean_b = np.sum(d["x_b"] * d["dens_b_exact"][k]) / np.sum(d["dens_b_exact"][k])
        ax2.plot(1.0 / m.tau_of_rho(rho_b), mean_b / e, color=c, **DOT)
    # log axis from 0.02 to 2 (author, 2026-11-19): the steep part fills the panel;
    # upper limit 2, i.e. rho >= 0
    ax2.set_xscale("log")
    ax2.set_xlim(0.02, 2)
    ax2.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5, 1, 2])
    ax2.set_xticklabels(["0.02", "0.05", "0.1", "0.2", "0.5", "1", "2"])
    ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_ylim(-1.5, 10)
    ax2.set_yticks([0, 4, 8])
    ax2.set_xlabel(r"Relaxation rate $\tau_1^{-1}$ (per division time)")
    # word restored (author, 2026-11-20); centered a little low so that it clears the
    # panel letter above it
    ax2.set_ylabel(r"Response $\chi_1^\infty$", y=0.42)
    ax2.legend(loc="upper right", handlelength=1.3, borderaxespad=0.2)  # the epsilon legend

    layout_with_panel_labels(fig, [(ax1, "(a)"), (ax2, "(b)")], top=1.0)
    fig.savefig(out or m.FIG_DIR / OUT["fig2"])
    plt.close(fig)


def fig3(out=None, height=3.3):
    """(a) growth rate over one cycle in the periodic state, s = +x and -x
    alternating every T = 20, for tau_1 below, at, and above the optimum; markers on
    the right edge give the cycle averages; (b) cycle-averaged growth rate against
    tau_1, with dots at the relaxation times of (a)."""
    da = np.load(ensure("fig3a"))
    dc = np.load(ensure("fig2c"))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(WIDTH, height))
    optimum = Line2D([], [], color=INK2, label="Optimum", **OPTIMUM)
    style_key(fig, [optimum])
    T = float(da["T"])

    # (a) Lambda(t) - 1 over one cycle (epoch A, then epoch B)
    ax1.axhline(0, color=HAIR, lw=0.6, zorder=0)
    ax1.axvline(1, color=HAIR, lw=0.6, zorder=0)
    for k, tau in enumerate(da["taus"]):
        c = GREENS[k]
        # legend relative to the optimum (author, 2026-11-19): tau_1/tau_1^* = 1/3, 1, 3
        frac = ["1/3", "1", "3"][k]
        assert abs(tau / da["taus"][1] - [1 / 3, 1, 3][k]) < 1e-9
        label = fr"$\tau_1/\tau_1^*={frac}$" if k == 0 else fr"${frac}$"
        ax1.plot(da["t"][k] / T, da["gain"][k], color=c, label=label, **EXACT)
        # within an epoch, Lambda - 1 relaxes from its value just after the switch;
        # both epochs give the same curve, joined by the jump at t = T
        u = np.linspace(0, T, 401)
        th = np.tanh(T / (2 * tau))
        g = (tau - 1) * (1 - (1 + th) * np.exp(-u / tau))
        ax1.plot(np.concatenate([u, u + T]) / T, np.concatenate([g, g]),
                 color=dark(c), **THEORY)
    ax1.set_xlim(0, 2)
    ax1.set_xticks([0, 0.5, 1, 1.5, 2])
    ax1.set_xticklabels(["0", "", "1", "", "2"])
    ax1.set_ylim(-10, 14)
    ax1.set_yticks([-8, 0, 8])
    ax1.set_xlabel(r"Time $t\,/\,T$")
    ax1.set_ylabel(r"$(\Lambda-1)\,/\,\epsilon^2$")
    ax1.legend(loc="upper left", ncol=3, handlelength=1.0, columnspacing=0.8, borderaxespad=0.1)

    # (b) cycle-averaged growth rate against the relaxation time
    ax2.axhline(0, color=HAIR, lw=0.6, zorder=0)
    tau_th = np.geomspace(0.5, 40, 400)
    for k, Tk in enumerate(dc["Ts"]):
        c = SERIES[k]
        ax2.plot(dc["taus_dense"], dc["exact"][k], color=c, label=fr"$T={Tk:g}$",
                 **EXACT)
        ax2.plot(tau_th, m.periodic_gain(tau_th, Tk), color=dark(c), **THEORY)
        ts = m.tau_opt(Tk)
        ax2.plot(ts, m.periodic_gain(ts, Tk), color=c, **OPTIMUM)
    for k, tau in enumerate(da["taus"]):
        if k != 1:  # the optimum is already marked by its triangle
            ax2.plot(tau, m.periodic_gain(tau, T), color=GREENS[k], **dict(DOT, ms=5.5, mew=0.6))
    ax2.set_xscale("log")
    ax2.set_xlim(0.5, 40)
    ax2.set_xticks([0.5, 1, 2, 5, 10, 20, 40])
    ax2.set_xticklabels(["0.5", "1", "2", "5", "10", "20", "40"])
    ax2.set_ylim(-0.6, 2.7)  # lower top (author, 2026-11-19)
    ax2.set_yticks([0, 1, 2])
    ax2.set_xlabel(r"Relaxation time $\tau_1$ (division times)")
    ax2.set_ylabel(r"$(\overline{\Lambda}-1)\,/\,\epsilon^2$")
    ax2.legend(loc="upper left", handlelength=1.3, borderaxespad=0.2)

    layout_with_panel_labels(fig, [(ax1, "(a)"), (ax2, "(b)")])
    fig.savefig(out or m.FIG_DIR / OUT["fig3"])
    plt.close(fig)


if __name__ == "__main__":
    m.FIG_DIR.mkdir(exist_ok=True)
    parts = sys.argv[1:] or ["fig1", "fig2", "fig3"]
    for part in parts:
        globals()[part]()
        if part in OUT:
            print(f"wrote {m.FIG_DIR / OUT[part]}")
