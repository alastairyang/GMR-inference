# GMR-inference documentation: report

Sphinx 7.4.7, theme `alabaster` (the only theme installed; `furo`, `sphinx_rtd_theme`, `myst_parser`, `nbsphinx` are not, so pages are reStructuredText). Python 3.9 environment, no network.

## Result

* `docs/` builds to `docs/_build/html` with **0 warnings** (`python -m sphinx -b html docs docs/_build/html -W`), provided the docstring fixes in `docstring_fixes.diff` are applied. Against the unmodified `src/` the same build **succeeds with 43 warnings**, all from malformed docstrings (see below). Because `src/` could not be edited, the clean build in `_build/html` was produced from a scratch copy of `src/` with the patched files.
* API pages are populated for 21 modules (`api/generated/*.html`, with source links through `viewcode`).
* The quickstart (`docs/examples/quickstart_synthetic.py`) runs in about 3 s on synthetic data, with no data files and no absolute paths: MAP converges, the negative log posterior falls from 225.9 to 19.9, and the MAP basal temperature is at melting on the thawed side (0 K below) and 3.0 K below on the frozen side.
* To build in place, run from the repo root with `docs/` copied there; `conf.py` puts the repo root and `src/` on `sys.path` (override with `GMR_REPO`).

## Module structure found (`src/`, flat, no `__init__.py`)

| Group | Modules | Status |
|---|---|---|
| Core inference path (reusable) | `latentEnthalpyModel` (`latentEnthalpyModel`, `BasalEvidence`, `PosteriorConfig`), `GMMPrior`, `lowRankGPPrior`, `enthalpyPosterior`, `posteriorObjective` | used by quickstart and by `notebooks/main.ipynb` |
| Physics / operators (reusable) | `ice` (enthalpy, temperature, water fraction, melting point, conductivity), `observationOperator`, `randomField` | reusable; constants hard-coded |
| Older functional API | `probability`, `validation`, `amortization` | array-based log posterior, gradient, Hessian, CRPS, pushforward; overlaps the class API |
| Sampling | `hamiltonianMonteCarlo` (`HMCenergy`, `RegularPotential`), plus `model.py` Pyro calls | |
| Thermal solver | `iceThermalNumericalSolve` | 1-D thermal model; not tied to the inference |
| Legacy workflow | `model` (2057-line class), `Simulation`, `RegressPosterior`, `OperatorRegression`, `enthalpyPosteriorGMMOnly`, `enthalpyPosteriorGPOnly` | superseded; some notebooks still use them |
| Study specific | `utilities.load_ase_datasets`, `utilities.read_exp`, `plotting.Plotting`, `utilities.build_masks_from_points` / `cluster_points` | ASE (Amundsen Sea) paths and plotting |
| Archived (not documented) | `OLDhamiltonianMC`, `OLDimportanceSampling`, `OLDpriorCorrection`, `OLDrunValidation` | two do not import, one runs code at import |
| Scripts at repo root (not documented) | `runDataSetup.py`, `runImportanceSampling.py`, `createVolcanoDataframe.py`, `*.sbatch`, `startup*.sh` | |

## Build warnings

None remain after the docstring fixes. In the unmodified `src/`, the 43 warnings come from four classes of docstring problem (31 distinct messages after de-duplication, the rest are repeats):

1. `Parameters:` / `Returns:` followed by a dash underline shorter than the title (`probability.py`, `utilities.py`, `amortization.py`): "Title underline too short".
2. Free text with indented blocks or LaTeX such as `\int` and `\Sum` in non-raw strings (`amortization.pushforward`, `propagate_uncertainty`, `probability.log_posterior`, `model.derive_prior`, `plotting.Plotting.plot`, `validation.bayesian_information_criterion`, `OperatorRegression`, `iceThermalNumericalSolve.solve_advection`).
3. Numpy-style parameters written `name: type` (no space before the colon), which napoleon does not parse (`shape_check`, many in `model.py`).
4. `hamiltonianMonteCarlo.HMCenergy.forward/backward` inherit torch docstrings with unresolved `:ref:` labels.

Fixing group 1 surfaced the group 2 and 3 errors, which were previously swallowed. Nitpicky mode (`-n`) gives hundreds of "reference target not found" messages because parameter types are free text; it is not enabled.

## Docstring fixes made (docstrings only)

`docstring_fixes.diff` (unified diff against `src/`) and the full patched files in `src_patched/`: `amortization.py`, `probability.py`, `utilities.py`, `hamiltonianMonteCarlo.py`, `model.py`, `plotting.py`, `validation.py`, `iceThermalNumericalSolve.py`, `OperatorRegression.py`. Changes: heading underlines, ` : ` in parameter lines, literal blocks, raw docstrings (`r"""`) where LaTeX appears, and two new one-line docstrings for `HMCenergy.forward/backward`. An AST comparison (docstrings removed) shows the code of `amortization`, `probability`, `utilities` and `model` is identical to the original; the only non-docstring-text difference elsewhere is the two added docstrings. `plotting`, `validation`, `iceThermalNumericalSolve` and `OperatorRegression` have small manual docstring edits only (check the diff).

## Undocumented or poorly documented public items

79 of the public functions, methods and classes outside the `OLD*` files have no docstring (from `docstring_audit.py`). The ones that matter for the core path:

* `latentEnthalpyModel` (class, 121 lines), `BasalEvidence`, `BasalEvidence.from_arrays`, `PosteriorConfig` (the public entry point: no field is explained).
* `enthalpyPosterior`: `thawed_log_likelihood`, `frozen_log_likelihood`, `water_fraction_log_likelihood`, `log_likelihood`, `log_prob`, `gradient`, `packed_gradient`; the class docstring has no parameter list.
* `posteriorObjective.value/gradient/finite_difference_gradient` and the two `...Only` objectives.
* `lowRankGPPrior.grid_laplacian`, `plot_discrepancy_modes`; `randomField.grid_laplacian`, `eigen_laplacian`.
* `plotting.Plotting` (580-line class, no class docstring), `ice.driving_stress`, `ice.delta_driving_stress`, `probability.loglikelihoods_sum`, `amortization.compute_conditional_expected_val`.
* Docstrings that exist but disagree with the code: `GMMPrior.log_prior_gmm_gradient` documents a `gmm` parameter it does not take; `lowRankGPPrior.sample_graph_matern` documents `sigma`, `nu`, `rho` parameters that are attributes; `gp_latent_enthalpy_operator` and `latent_input_check` do not state shapes.

## Hard-coded paths and study-specific code that block outside use

* `utilities.load_ase_datasets`: absolute paths under `/home/donglaiyang/Documents/Georgia-Tech/Research/...` (bedmap3, velocity, SMB, thermal training grids), Thwaites-PIG specific.
* `runEnsembleValidation.sbatch`: cluster paths (`/storage/project/r-wchu38-0/dyang379/ASE-inference/...`); `startup*.sh` are machine specific.
* Notebooks (`main.ipynb`, `inferGHF.ipynb`) read `RAW_DATA_PATH`, `PARAM_PATH`, `INFERENCE_READY_DATA_PATH`, `POSTERIOR_PATH` and `trainingAll_*.mat` files; `inferGHF.ipynb` also adds `.../thermal-model/functions` to `sys.path`.
* `model.py` writes figures and samples to relative `../figs/...` and `../data/posterior-hmc-models/...`; `createVolcanoDataframe.py` writes to `data/other-inputs/`.
* The repo's data and naming are for the **Amundsen Sea Embayment**, not Petermann. The Petermann study could not be inspected (the `petermann-inference` project is not readable from this run), so the docs say so explicitly in `petermann.rst`.
* Physical constants (`Cp`, `T0`, `L`, pressure coefficient, density) are literals in `ice.py` and `latentEnthalpyModel.py` (`ref_enthalpy`); grid size 256 is literal in `runImportanceSampling.py`.

## Other problems found while reading (not changed)

* `observationOperator.pca_latent_temperature_operator` calls `pca_latent_enthalpy_operator` with 6 arguments; the function takes 2, so it raises `TypeError`.
* `utilities.py` defines `shape_check` twice; the second definition `(X, mean, std)` replaces the first `(*arrays)`. `probability.loglikelihood_thawed` and `loglikelihood_frozen` call `shape_check(delta_T, dw)` with two arguments, so they raise `TypeError` (not run, read from the code); the class-based `enthalpyPosterior` does its own shape checks and is unaffected.
* Import style is mixed: most modules use `from utilities import ...` (needs `src/` on the path), `model.py` uses `from src.utilities import ...` (needs the repo root). Both are required today. `probability.py` has a stray `from tabnanny import verbose`.
* `notebooks/main.ipynb` constructs `latentEnthalpyModel(..., Eb_mean=, Eb_std=, method=)`, which does not match the current signature `(pca, gp, scaler, Tpmp)`. `runImportanceSampling.py` imports `src.importanceSampling` (only `OLDimportanceSampling.py` exists) and uses undefined variables, so it is a notebook fragment, not a script.
* `BasalEvidence.thawed_mask` and `frozen_mask` are stored but unused by `enthalpyPosterior`.
* `enthalpyPosteriorGPOnly` and `enthalpyPosteriorGMMOnly` exist twice (inside `enthalpyPosterior.py` and as separate modules).
* `lowRankGPPrior` swaps `nx` and `ny` (`nx = domain_mask.shape[0]`); harmless for square grids, wrong in `plot_discrepancy_modes` otherwise. It prints progress unconditionally, uses a fixed seed (42) for the mode variances and the global NumPy RNG in `laplace_approx`.
* `OLDimportanceSampling` and `OLDpriorCorrection` fail to import; `OLDrunValidation` executes code on import.
* `pyproject.toml`: placeholder description, no `[build-system]`, no package list, no readme, license or authors; `ipykernel`, `ipympl`, `ipywidgets` and `sphinx` are in the main dependencies; `src/gmr_inference.egg-info` is stale.

## Proposed next steps

1. Decide the package name and layout (`src/gmr_inference/` with `__init__.py`, relative imports); move `OLD*`, scripts and notebooks out of the package; add `[build-system]`, metadata, license, optional extras (`docs`, `notebooks`, `plot`).
2. Fix the two code bugs above and add a regression test from `quickstart_synthetic.py` (fixed seed, assert the MAP objective value and the thawed/frozen ordering); add a gradient test using `finite_difference_gradient`.
3. Write numpy-style docstrings for the core path (list above), then raise coverage; add `interrogate` or a `docs` CI check with `-W`.
4. Split study-specific code (`load_ase_datasets`, `Plotting`, `build_masks_from_points`, sbatch files) into an `examples/` or application repository; remove hard-coded paths in favour of arguments.
5. Confirm or correct the GUESS rows in `docs/input_contract.rst` (units of the GP amplitude, meaning of `dw`/`df`, grid orientation, treatment of cells outside the domain).
6. Add the Petermann reproduction guide once the data release and the configuration of each figure are fixed; add importance sampling and HMC to the core API (currently only in `OLD*` and `model.py`).
7. Pick a theme (`furo` or `pydata-sphinx-theme`) and add `myst-parser` and `nbsphinx` as docs extras, and publish with GitHub Pages or Read the Docs.
