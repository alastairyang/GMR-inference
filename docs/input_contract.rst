Input data and grid conventions
===============================

The :doc:`petermann` reads four archives from ``petermann-inference/data/``.
For another basin, supply equivalent arrays on a common grid. The
:doc:`quickstart` constructs its arrays in memory.

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Archive
     - Contents
   * - ``grid.npz``
     - Coordinates ``x``, ``y`` in metres and a two-dimensional boolean
       ``mask`` defining the model domain.
   * - ``simulations.npz``
     - Basal enthalpy ``Eb`` (J/kg) and geothermal heat flux ``GHF``.
       Keep the same simulation order across fields for regression.
       Thermal inference alone requires only the enthalpy ensemble.
   * - ``pmp.npz``
     - Local pressure melting temperature ``pmp`` (K). For a new grid,
       :func:`ice.compute_pmp` accepts ice thickness in metres.
   * - ``evidence_masks.npz``
     - Boolean ``thawed_mask``, ``frozen_mask`` and ``conflict_mask``
       on the model grid.

Grid alignment
--------------

Keep the same cell order across fields, pressure melting temperature and
evidence. Matching array sizes alone cannot detect a flipped axis. With
``p = domain_mask.size``, the matrix for PCA has one row per simulation
and ``p`` columns in row-major order. Use finite values throughout the
forward calculation, including cells outside the domain. The domain mask
controls spatial connectivity in the GP.

Evidence weights
----------------

The likelihood reads ``dw`` and ``df`` for thawed and frozen evidence.
In the Petermann notebook these arrays are binary. A zero in both arrays
leaves a cell without a thawed or frozen observation.

.. code-block:: python

   valid = ~evidence_mask["conflict_mask"]
   thawed = evidence_mask["thawed_mask"] & valid
   frozen = evidence_mask["frozen_mask"] & valid
   evidence = BasalEvidence.from_arrays(
       Tpmp=pmp, thawed_mask=thawed, frozen_mask=frozen,
       dw=thawed.astype(float), df=frozen.astype(float),
   )

Model dimensions
----------------

For ``k`` enthalpy components, pass the fitted scaler and PCA model to the
forward model. The GMM must describe ``k`` scores. Supply
``pca.components_.T`` with shape ``(p, k)`` to :mod:`lowRankGPPrior` along
with the grid spacings ``hx`` and ``hy``. For ``m`` GP modes, the combined
:mod:`posteriorObjective` expects a vector of length ``m + k`` with
``z_gp`` first and ``z_gmm`` second.
