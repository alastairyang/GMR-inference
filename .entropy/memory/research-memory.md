# Tuva research memory: GMR-inference

Updated 2026-12-14 08:01 UTC.

## About this project
GMR-inference is a Bayesian inference project for ice-sheet basal conditions, built around Gaussian mixture regression (GMR) and Gaussian process (GP) priors. The core model in `src/` combines a GMM prior, a low-rank GP prior and geophysical evidence to estimate basal temperature and geothermal heat flux (GHF). Inputs are kept in `data/` and results in `figs/` and `notebooks/`, with hyperparameter sweep tables in `notebooks/matern_sigma_sweep/`.

## Working on now
- Turning `src/` into an academic open-source package with a documentation website, released alongside the Petermann preprint.
- The first task is defining the input contract: the format and fields users must supply for their own data.
- `pyproject.toml` needs fixing: replace the placeholder description and move notebook tools out of the main dependencies.

## Decisions and conventions
- Package scope is ice-sheet basal thermal inference on user-supplied data, so it should not hard-code Petermann inputs.
- The release has three parts: the reusable package, the Petermann application, and the documentation.

## Key files
- `pyproject.toml`: package metadata and dependencies, still being cleaned up for release.
- `src/RegressPosterior.py`: regression of GHF from the basal temperature posterior, including posterior sampling and prediction.
- `src/Simulation.py`: container for simulation data, with GMR enabled.
- `src/lowRankGPPrior.py` and `src/GMMPrior.py`: low-rank GP prior and Gaussian mixture model prior.
- `notebooks/main.ipynb`: main inference script for basal temperature from attenuation rate and thermal evidence.

## Since the last update (2026-12-14 08:01 UTC)
Not yet summarised into the memory above; recall_tuva_history has the detail.

- 2026-12-13 22:24 UTC · Tuva chat · 1 turn
  "Summarize where this project stands and what changed most recently."
  files: tuva-artifacts/unfiled/first-idea-for-this-project-a35cf4ae/it-can-t-be-tested-at-the-borehole-wais-divide-f-49fc4946/README.md, tuva-artifacts/academic-open-source-package-cleanup-and-docs-c815c8ae/build-sphinx-documentation-site-for-the-inferenc-29028075/REPORT.md, tuva-artifacts/academic-open-source-package-cleanup-and-docs-c815c8ae/build-sphinx-documentation-site-for-the-inferenc-29028075/README.md

---
For the full history behind this, call recall_tuva_history; for one file's trail, get_tuva_file_history.
