Petermann Glacier drainage basin demo
=====================================

The Petermann Glacier drainage basin in northern Greenland is the primary
real-world demonstration of Pi-BASS. The analysis asks where the bed reaches
the pressure melting point and what the resulting thermal state implies for
geothermal heat flux (GHF).

.. figure:: _static/greenland_domain_locator.png
   :alt: Location of the Petermann study domain in Greenland
   :width: 420px

   Petermann study area in Greenland.

Follow the notebook
-------------------

Open ``petermann-inference/notebooks/Inference.ipynb`` in the separate
Petermann project. Use its ``notebooks/`` directory as the working directory
so that ``../data/`` and ``../figs/`` resolve correctly. The notebook needs
the project's prepared data and importable source modules. The settings
below describe this basin and can change for other applications.

Parts 1–3 · Learn the simulation prior
--------------------------------------

Load the four archives listed in :doc:`input_contract`. Each simulation
pairs basal enthalpy (``Eb``) with GHF. :mod:`Simulation` standardizes the
fields separately and retains 150 PCA scores for each field. The notebook
then splits the simulations into training, validation and test sets
(80%, 10% and 10%).

The validation experiment compares negative log likelihoods for mixtures
with 1 through 15 components. The notebook fits two components per field.
Only the enthalpy mixture supplies the simulation prior for thermal inference.

Part 4 · Incorporate basal evidence
------------------------------------

Remove cells flagged in ``conflict_mask`` from both observation masks.
Give each remaining observation unit weight in its class and zero in the
other. Unobserved cells have zero weight in both classes.

The forward model reconstructs enthalpy from the simulation scores and adds
a spatial discrepancy. The GP modes are projected away from the enthalpy
PCA basis. This lets the model represent spatial patterns missing from the
retained simulation modes. The likelihood uses the temperature deficit
and water fraction with ``beta = 0.5`` K and ``beta_w = 0.005``.

Part 5 · Compare models and quantify uncertainty
-------------------------------------------------

The notebook fits three models to the same evidence.

* **5A · GMM only** restricts the reconstruction to the simulation modes.
* **5B · GP only** provides a spatial baseline without the mixture prior.
* **5C · GMM + GP** estimates both contributions together. This cell
  rebuilds the GP with 150 modes and ``sigma_amp = 100``, replacing the
  initial amplitude of 50 in Part 4.

For the combined model, L-BFGS-B finds a maximum a posteriori (MAP)
estimate. A Laplace approximation uses local curvature around that estimate
to generate draws. The notebook also starts Hamiltonian Monte Carlo at the
MAP using Pyro's No-U-Turn Sampler (NUTS), with 500 warmup steps and 3,000
retained draws. It checks effective sample sizes for both sets of coordinates.

Each draw gives a temperature deficit at every cell. Compare the MAP with
the width of the posterior interval to see where the estimated thermal
state remains uncertain.

Part 6 · Predict geothermal heat flux
-------------------------------------

:mod:`RegressPosterior` fits a **four-component joint mixture** to paired
enthalpy and GHF scores. This step learns how the two fields vary together.
For each enthalpy prediction from the combined model's **Laplace draws**,
the notebook requests 200 conditional heat flux samples. The resulting
mean and interval maps include uncertainty in the thermal state and the
spread of possible heat fluxes for a given state.
