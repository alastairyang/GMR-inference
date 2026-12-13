"""Synthetic end-to-end example: MAP estimate of basal enthalpy.

Runs on a small random "simulation ensemble" and made-up thawed/frozen
evidence.  No data files are read.  Run from the repository root::

    python docs/examples/quickstart_synthetic.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import scipy.optimize
import torch
from gmr import GMM
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# The modules in src/ are flat (``from utilities import ...``), so src/ itself
# must be on the path.  Set GMR_REPO if this file is not in <repo>/docs/examples.
REPO = Path(os.environ.get("GMR_REPO", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(REPO / "src"))

from GMMPrior import GMMPrior
from latentEnthalpyModel import (BasalEvidence, PosteriorConfig,
                                 latentEnthalpyModel)
from lowRankGPPrior import lowRankGPPrior
from enthalpyPosterior import enthalpyPosterior
from posteriorObjective import posteriorObjective
from ice import enthalpy_to_temperature

rng = np.random.default_rng(0)

# --- 1. grid, domain, pressure melting point ---------------------------------
ny = nx = 16
n_cell = ny * nx
hx = hy = 1000.0                       # grid spacing [m]
domain_mask = np.ones((ny, nx), dtype=bool)
Tpmp = np.full(n_cell, 272.0)          # [K]; normally compute_pmp(ice thickness)
Cp, T0 = 2093.0, 223.15
E_pmp = Cp * (Tpmp - T0)               # enthalpy at the melting point [J/kg]

# --- 2. synthetic simulation ensemble: (n_sim, n_cell) enthalpy [J/kg] ------
n_sim = 300
fields = np.stack([gaussian_filter(rng.standard_normal((ny, nx)), 3).ravel()
                   for _ in range(n_sim)])
fields /= fields.std()
Eb_sim = E_pmp[None, :] + 6000.0 * fields - 1000.0   # about 3 K below melting, +-3 K

# --- 3. standardize, PCA, GMM prior on PCA scores ----------------------------
scaler = StandardScaler().fit(Eb_sim)
pca = PCA(n_components=6).fit(scaler.transform(Eb_sim))
scores = pca.transform(scaler.transform(Eb_sim))
gmm = GMM(n_components=3, random_state=0)
gmm.from_samples(scores)
sim_prior = GMMPrior(gmm=gmm)

# --- 4. low-rank GP prior for the discrepancy, orthogonal to the PCA basis ---
gp_prior = lowRankGPPrior(domain_mask=domain_mask, hx=hx, hy=hy, n_mode=20,
                          pca_basis=pca.components_.T,
                          sigma_amp=0.1, nu=1.0, rho=4.0)

# --- 5. synthetic evidence: thawed in the left third, frozen in the right ----
cols = np.tile(np.arange(nx), ny)
thawed = cols < nx // 3
frozen = cols >= 2 * nx // 3
evidence = BasalEvidence.from_arrays(
    Tpmp=Tpmp, thawed_mask=thawed, frozen_mask=frozen,
    dw=thawed.astype(float), df=frozen.astype(float))   # per-cell weights

# --- 6. forward model, posterior, MAP by L-BFGS ------------------------------
forward = latentEnthalpyModel(pca=pca, gp=gp_prior, scaler=scaler, Tpmp=Tpmp)
posterior = enthalpyPosterior(forward_model=forward, evidence=evidence,
                              gmm=sim_prior, gp=gp_prior,
                              config=PosteriorConfig(beta=0.5, beta_w=0.005))
objective = posteriorObjective(posterior)

theta0 = np.zeros(posterior.total_dim)
result = scipy.optimize.minimize(objective.value, theta0, jac=objective.gradient,
                                 method="L-BFGS-B", options={"maxiter": 200})
z_gp, z_gmm = objective.unpack(result.x)
print(f"converged={result.success}  -log posterior: "
      f"{objective.value(theta0):.2f} -> {result.fun:.2f}")

# --- 7. read out basal temperature at the MAP --------------------------------
state = forward.physical_state(forward.to_tensor(z_gp).reshape(-1, 1),
                               forward.to_tensor(z_gmm).reshape(-1, 1))
Tb = enthalpy_to_temperature(state["enthalpy"].detach().numpy().ravel(), Tpmp,
                             istorch=False).reshape(ny, nx)
dT = (Tpmp.reshape(ny, nx) - Tb)
print("distance below melting (K), mean by column third "
      f"[thawed | middle | frozen]: "
      f"{dT[:, :nx//3].mean():.2f} | {dT[:, nx//3:2*nx//3].mean():.2f} | "
      f"{dT[:, 2*nx//3:].mean():.2f}")
assert dT[:, :nx // 3].mean() < dT[:, 2 * nx // 3:].mean()
