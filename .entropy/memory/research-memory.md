# Tuva research memory: GMR-inference

No conversations here have been summarised yet, so this is a summary of what the project's files show. It is replaced by what you decide and try as you work.

## About this project
GMR-inference is a Bayesian inference project for ice-sheet basal conditions, built around Gaussian mixture regression (GMR) and Gaussian process (GP) priors. The core model in `src/` combines a GMM prior, a low-rank GP prior and geophysical evidence to estimate basal temperature and geothermal heat flux (GHF). Inputs are kept in `data/` and results in `figs/` and `notebooks/`, with hyperparameter sweep tables in `notebooks/matern_sigma_sweep/`.

## Working on now
- Regression of GHF from the basal temperature posterior, with the `RegressPosterior` class and prediction plotting (`src/RegressPosterior.py`, `notebooks/inferGHF.ipynb`).
- Simulation handling and GMR support in the `Simulation` class (`src/Simulation.py`), with the low-rank GP prior updated in `src/lowRankGPPrior.py`.
- Validation of the inference and the GMM prior (`src/validation.py`, `src/GMMPrior.py`).

## Key files
- `src/RegressPosterior.py`: regression of the posterior, including posterior sampling and prediction.
- `src/Simulation.py`: container for simulation data, now with GMR enabled.
- `src/lowRankGPPrior.py`: low-rank Gaussian process prior.
- `src/GMMPrior.py`: Gaussian mixture model prior.
- `notebooks/main.ipynb`: main inference script for basal temperature from attenuation rate and thermal evidence.

## Since the last update (2026-12-13 21:42 UTC)
Not yet summarised into the memory above; recall_tuva_history has the detail.

- 2026-12-13 22:24 UTC · Tuva chat · 1 turn
  "Summarize where this project stands and what changed most recently."
  files: tuva-artifacts/unfiled/first-idea-for-this-project-a35cf4ae/it-can-t-be-tested-at-the-borehole-wais-divide-f-49fc4946/README.md, tuva-artifacts/academic-open-source-package-cleanup-and-docs-c815c8ae/build-sphinx-documentation-site-for-the-inferenc-29028075/REPORT.md, tuva-artifacts/academic-open-source-package-cleanup-and-docs-c815c8ae/build-sphinx-documentation-site-for-the-inferenc-29028075/README.md
- 2026-12-13 21:57 UTC · Tuva chat · 2 turns
  "my main goal for this month is really to tidy up the /src so that this package turns into academic standard open source package that commun…"
  files: pyproject.toml

---
For the full history behind this, call recall_tuva_history; for one file's trail, get_tuva_file_history.
