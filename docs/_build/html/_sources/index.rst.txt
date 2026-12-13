Pi-BASS
=======

**Pi-BASS** estimates where the bed of an ice sheet is frozen or thawed.
It combines an ensemble of simulated basal enthalpy fields with sparse
observations of basal conditions. The result is a distribution over thermal
states, including locations where no observations are available.

**Start with the** :doc:`petermann`. This is the primary demonstration of
Pi-BASS on a real glacier drainage basin in northern Greenland.

How inference works
-------------------

1. **Learn from simulations.** Principal component analysis (PCA) represents
   each simulated field with a short vector of scores. A Gaussian mixture
   model (GMM) describes how the enthalpy scores vary across simulations.
2. **Update the thermal state.** A spatial Gaussian process (GP) lets the bed
   depart from the patterns in the ensemble. Pi-BASS converts enthalpy into
   temperature and liquid water fraction, then uses thawed and frozen
   evidence to constrain the two sets of latent coordinates.
3. **Map uncertainty.** Transform posterior draws into maps of the temperature
   deficit below the local pressure melting point. A zero deficit means the
   bed is at the melting point.
4. **Predict geothermal heat flux.** When simulations pair enthalpy with heat
   flux, a separate regression can propagate thermal uncertainty into heat
   flux predictions.

To try the thermal model without basin data, follow :doc:`installation` and
run the :doc:`quickstart`. For a new basin, check the :doc:`input_contract`.

.. toctree::
   :maxdepth: 2
   :caption: Contents

   petermann
   installation
   quickstart
   input_contract
   api/index
