Synthetic quickstart
====================

This example demonstrates the MAP step on **synthetic data** (no
files, no local paths, about 3 s on a laptop). It builds a random ensemble of basal
enthalpy fields on a :math:`16\times16` grid, fits the PCA + GMM + GP priors, supplies
made-up thawed evidence on the left of the domain and frozen evidence on the right,
and finds the maximum a posteriori (MAP) latent state with L-BFGS.

Run it from the repository root::

   python docs/examples/quickstart_synthetic.py

(Set ``GMR_REPO=/path/to/checkout`` if the file lives elsewhere.)

The pipeline
------------

.. code-block:: text

   ensemble Eb_sim (n_sim, n_cell)
      -> StandardScaler -> PCA(k)  -> GMM on scores   (GMMPrior,  "z_gmm", k dims)
      -> graph-Matern GP, orthogonal to PCA basis      (lowRankGPPrior, "z_gp", n_mode dims)
   Eb = gp_basis @ (S @ z_gp)  +  scaler^-1( pca_basis @ z_gmm )     (latentEnthalpyModel)
   Delta T = Tpmp - T(Eb),  water fraction w(Eb)
   log p(z | evidence) = thawed + frozen + water-fraction likelihoods
                         + log N(z_gp; 0, I) + log GMM(z_gmm)        (enthalpyPosterior)
   MAP: scipy L-BFGS-B on  -log p, gradients by torch autograd        (posteriorObjective)

Full script
-----------

.. literalinclude:: examples/quickstart_synthetic.py
   :language: python
   :linenos:

Expected output
---------------

.. literalinclude:: examples/quickstart_synthetic.out
   :language: text

The script also prints three progress lines from ``lowRankGPPrior`` (``Step 1: ...``).
The negative log posterior falls from about 226 to 20, and the MAP basal temperature
is at the melting point on the thawed side (distance below melting 0 K) and about
3 K below it on the frozen side. The final ``assert`` in the script checks this ordering.

What to change for your own data
--------------------------------

* Replace the synthetic ``Eb_sim`` with your ensemble (rows are simulations, columns
  are flattened grid cells; see :doc:`input_contract`).
* Compute ``Tpmp`` from ice thickness with :func:`ice.compute_pmp`.
* Provide ``dw`` and ``df`` (per-cell weights of thawed and frozen evidence) and the
  likelihood scales ``beta`` (kelvin) and ``beta_w`` (water fraction) in
  :class:`latentEnthalpyModel.PosteriorConfig`.
* The Laplace approximation and further sampling are available through
  :meth:`enthalpyPosterior.enthalpyPosterior.laplace_approx`. See
  :doc:`petermann` for the NUTS sampler and the heat flux regression step.
