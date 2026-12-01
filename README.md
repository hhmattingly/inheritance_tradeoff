# inheritance_tradeoff
Code to run simulations and generate figures for the manuscript "Speed–response trade-off in non-genetic adaptation of a continuous phenotype" ([arXiv:2611.38862](https://arxiv.org/abs/2611.38862)).

## Requirements

Python 3 with numpy, scipy, and matplotlib (tested with Python 3.14, numpy 2.5, scipy 1.18, matplotlib 3.11). Install them with

```
pip install -r requirements.txt
```

## Usage

From the repository root:

```
python code/make_figures.py               # Figs. 1-3 of the main text
python code/make_figures.py fig2          # one figure
python code/run_simulations.py --force    # recompute all data (a few minutes)
```

The data are saved in `data/<part>.npz` and reused: `make_figures.py` computes only the parts whose data file is missing. After changing parameters in `run_simulations.py`, recompute with `--force`, optionally naming parts (e.g. `--force fig2resp`). The figures are written to `figures/`.

## Files

- `code/model.py`: the theory (weak-selection limit, optimal relaxation time, and the closed-form steady state `steady_closed` for directional selection, s(x) = x) and the exact expected-density equation on a phenotype grid (`Grid`).
- `code/run_simulations.py`: computes the density-equation data, one part per panel group: `fig1` (Fig. 1(b), relaxation without selection, and Fig. 2(a), steady distributions), `fig2resp` (Fig. 2(b), steady response), `fig3a` (Fig. 3(a), growth rate over one cycle), and `fig2c` (Fig. 3(b), cycle-averaged growth rate).
- `code/make_figures.py`: draws Figs. 1-3 from the saved data. Thick translucent bands are the exact density equation, thin darker lines the theory, and dashed black lines the stationary distribution p^(0).
- `data/`: the saved data.
- `figures/`: Figs. 1-3 of the main text.

The methods are described in the Supplemental Material, section "Numerical methods".

## Citation

```bibtex
@misc{Mattingly2026,
  author        = {Mattingly, Henry},
  title         = {Speed--response trade-off in non-genetic adaptation of a continuous phenotype},
  year          = {2026},
  eprint        = {2611.38862},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2611.38862}
}
```
