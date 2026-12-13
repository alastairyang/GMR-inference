from tabnanny import verbose
import numpy as np
from gmr import MVN
from ice import enthalpy_to_temperature, enthalpy_to_water_fraction
from utilities import reverse_standardize, shape_check
from observationOperator import latent_waterfraction_operator_enthalpy
from observationOperator import enthalpy_to_delta_temperature_operator
from observationOperator import gp_latent_enthalpy_operator, pca_latent_enthalpy_operator
# from src.observationOperator import latent_operator_enthalpy 
# import pytorch for AD
import torch
import scipy as sp


def to_log_probability_density(gmm, X):
    """
    Compute the log probability density for each sample in X.
    
    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
        Data.
    
    Returns
    -------
    log_prob : array, shape (n_samples,)
        Log probability density for each sample.
    """
    X = np.atleast_2d(X)
    n_samples, n_features = X.shape
    
    # Store log probabilities for each component and sample
    log_prob_components = np.zeros((n_samples, gmm.n_components))
    
    for k in range(gmm.n_components):
        mean = gmm.means[k]
        covariance = gmm.covariances[k]
        
        # Cholesky decomposition
        try:
            L = sp.linalg.cholesky(covariance, lower=True)
        except np.linalg.LinAlgError:
            L = sp.linalg.cholesky(
                covariance + 1e-3 * np.eye(n_features), lower=True)
        
        # Log normalization constant: log(1/sqrt((2π)^d * |Σ|))
        log_det_L = np.sum(np.log(np.diag(L)))  # log|L| = sum(log(L_ii))
        log_norm = -0.5 * n_features * np.log(2.0 * np.pi) - log_det_L
        
        # Mahalanobis distance
        X_minus_mean = X - mean
        X_normalized = sp.linalg.solve_triangular(
            L, X_minus_mean.T, lower=True).T
        log_exponent = -0.5 * np.sum(X_normalized ** 2, axis=1)
        
        # Log probability for component k: log(π_k) + log(N(x|μ_k, Σ_k))
        log_prob_components[:, k] = np.log(gmm.priors[k]) + log_norm + log_exponent
    
    # Log-sum-exp trick: log(Σ exp(x_i)) = c + log(Σ exp(x_i - c))
    c = np.max(log_prob_components, axis=1, keepdims=True)
    log_prob = c.squeeze() + np.log(np.sum(np.exp(log_prob_components - c), axis=1))
    
    return log_prob


# # functions related to finding Maximum A Posteriori (MAP) in the latent space of a trained GMR model
# def loglikelihood_thawed(beta, Tb, Tpmp, dw):
#     """
#     Compute the log likelihood 1 (the thawed base evidence) given the basal temperature and pressure melting point.

#     L1 = (1/beta) * \Sum_i^N (Tb - Tpmp) * dw

#     Parameters:
#     -------
#     beta: scalar
#         temperature scale (K) for the exponential parameterization
#     Tb: array
#         basal temperature
#     Tpmp: array
#         pressure melting point 
#     dw: array
#         area of thawed base at each pixel

#     Returns:
#     -------
#     L1: scalar
#         log likelihood 1 value
#     """
#     # shape check first
#     shape_check(Tb, Tpmp, dw)
#     return -(1.0/beta) * torch.sum((Tpmp-Tb) * dw)

# def loglikelihood_frozen(beta, Tb, Tpmp, df, eps = 0.01):
#     """
#     Compute the log likelihood 2 (the frozen base evidence) given the basal temperature and pressure melting point.

#     L2 = (1/beta) * \Sum_i^N (Tpmp - Tb) * df

#     Parameters:
#     -------
#     beta: scalar
#         temperature scale (K) for the exponential parameterization
#     Tb: array
#         basal temperature
#     Tpmp: array
#         pressure melting point 
#     df: array
#         area of frozen base at each pixel

#     Returns:
#     -------
#     L2: scalar
#         log likelihood 2 value
#     """
#     shape_check(Tb, Tpmp, df)
#     return torch.sum(torch.log(1 + (eps-1)*torch.exp(-(1/beta)*(Tpmp-Tb))) * df) 

# functions related to finding Maximum A Posteriori (MAP) in the latent space of a trained GMR model
def loglikelihood_thawed(beta, delta_T, dw):
    """
    Compute the log likelihood 1 (the thawed base evidence) given the degree to pressure melting point.

    L1 = (1/beta) * \Sum_i^N delta_T * dw

    Parameters
    ----------
    beta : scalar
        temperature scale (K) for the exponential parameterization
    delta_T : array
        degree to pressure melting point
    dw : array
        area of thawed base at each pixel

    Returns
    -------
    L1 : scalar
        log likelihood 1 value
    """
    # shape check first
    shape_check(delta_T, dw)
    return -(1.0/beta) * torch.sum(delta_T * dw)

def loglikelihood_frozen(beta, delta_T, df, eps = 0.01):
    """
    Compute the log likelihood 2 (the frozen base evidence) given the degree to pressure melting point.

    L2 = (1/beta) * \Sum_i^N delta_T * df

    Parameters
    ----------
    beta : scalar
        temperature scale (K) for the exponential parameterization
    delta_T : array
        degree to pressure melting point
    df : array
        area of frozen base at each pixel

    Returns
    -------
    L2 : scalar
        log likelihood 2 value
    """
    shape_check(delta_T, df)
    return torch.sum(torch.log(1 + (eps-1)*torch.exp(-(1/beta)*delta_T)) * df) 

def loglikelihood_wf(beta_w, Eb, Tpmp, eps = 0.01, wf_threshold=0.02):
    """ 
    Compute the log likelihood of water fraction. This is a hard constraint, where 
    if a water fraction exceeds a threshold we assign low likelihood. 

    L3 = \Sum_i^N log(1/ (1 + exp(1/beta * (wf - wf_threshold))) + eps)  

    Parameters
    ----------
    beta_w : scalar
        fraction scale for the water fraction likelihood term
    eps : scalar
        small value to avoid numerical issues in the likelihood computation
    wf_threshold : scalar
        water fraction threshold above which we assign low likelihood (e.g., 0.02 for 2% water fraction)
    """
    wf = enthalpy_to_water_fraction(Eb, Tpmp)
    return torch.sum(torch.log(1 / (1 + torch.exp((1/beta_w) * (wf - wf_threshold))) + eps))

def log_prior_gp(xi):
    """
    Compute the log prior probability of the basal enthalpy field under the GP model.
    The prior is a multivariate standard normal distribution, \mathcal{N} \sim \mathcal{N}(0, I)

    Parameters
    ----------
    xi : array
        latent variable vector (n_features,)

    Returns
    -------
    L_gp : scalar
        log prior probability under the GP model
    """
    return -0.5 * torch.sum(xi**2)

def log_prior_gmm(Eb, gmm):
    """   
    Compute the log prior probability of the basal enthalpy field under the GMM model.

    Parameters
    ----------
    Eb : array
        basal enthalpy field (n_features,)
    gmm : GaussianMixture
        trained GMM model representing the prior distribution over basal enthalpy fields
    """

    return to_log_probability_density(gmm, Eb)

def log_prior_gp_gradient(xi):
    """
    Compute the gradient of the log prior probability with respect to xi under the GP model.

    Parameters
    ----------
    xi : array, shape (n_features,)
        latent variable vector

    Returns
    -------
    grad : array, shape (n_features,)
        Gradient of log p(xi) with respect to xi
    """
    return -xi

def log_prior_gmm_gradient(Eb, gmm):
    """   
    Compute the gradient of the log prior probability with respect to Eb.
    
    For GMM: p(x) = sum_k pi_k * N(x | mu_k, Sigma_k)
    Gradient: nabla log p(x) = [sum_k r_k * nabla log N_k(x)] 
    where r_k is the responsibility (posterior weight) of component k
    
    Parameters
    ----------
    Eb : array, shape (n_features,)
        Input vector (e.g., basal enthalpy field)
    gmm : GMM object
        Trained GMM model
    
    Returns
    -------
    grad : array, shape (n_features,)
        Gradient of log p(Eb) with respect to Eb
    """

    n_features = Eb.shape[0]
    n_components = gmm.n_components
    
    # Step 1: Compute probability of Eb under each component
    component_log_probs = np.zeros(n_components)
    component_grads = np.zeros((n_components, n_features))
    
    for k in range(n_components):
        mvn = MVN(mean=gmm.means[k], 
                  covariance=gmm.covariances[k],
                  random_state=gmm.random_state)
        
        # Get normalization factor and exponent
        norm_factor, exponent = mvn.to_norm_factor_and_exponents(Eb)
        
        # Log probability of component k (including prior weight)
        component_log_probs[k] = np.log(gmm.priors[k]) + np.log(norm_factor) + exponent[0]
        
        # Gradient of log N(x | mu_k, Sigma_k) = -Sigma_k^{-1} (x - mu_k)
        cov_inv = np.linalg.inv(gmm.covariances[k])
        # print('shape of cov_inv:', cov_inv.shape)
        # print('shape of Eb.T.reshape(-1,1):', Eb.T.reshape(-1,1).shape)
        # print('shape of gmm.means[k].reshape(-1,1):', gmm.means[k].reshape(-1,1).shape)
        component_grads[k,:] = (-cov_inv @ (Eb.T.reshape(-1,1) - gmm.means[k].reshape(-1,1))).flatten()
    
    # Compute responsibilities (posterior weights) using log-sum-exp trick
    max_log_prob = np.max(component_log_probs)
    log_probs_stable = component_log_probs - max_log_prob
    
    # Responsibilities: r_k = p(k|x) = pi_k * N(x|mu_k,Sigma_k) / p(x)
    responsibilities = np.exp(log_probs_stable)
    responsibilities /= np.sum(responsibilities)
    
    # Weighted sum of gradients
    grad = np.sum(responsibilities[:, np.newaxis] * component_grads, axis=0)
    
    return grad

def loglikelihoods_sum(beta, beta_w, delta_T, Eb, Tpmp, dw, df, eps=0.01):
    L1 = loglikelihood_thawed(beta, delta_T, dw)
    L2 = loglikelihood_frozen(beta, delta_T, df, eps)
    L3 = loglikelihood_wf(beta_w, Eb, Tpmp, eps)
    return L1 + L2 + L3

def log_posterior(
        Eb_star_gp, 
        Eb_star_gmm, 
        V, 
        gmm, 
        beta, 
        beta_w, 
        Tpmp, 
        Eb_mean, 
        Eb_std, 
        dw, 
        df, 
        Eb_epsilon, 
        verbose = False
    ):
    r"""
    Compute the log posterior probability.

    ``log p(Eb | evidence)`` is proportional to
    ``likelihood(thawed_evidence | Eb) + likelihood(frozen_evidence | Eb) + log_prior(Eb)``,
    which leads to the negative log posterior for minimization::

        - log p(Eb | evidence) =  (1/beta) * delta_T * dw
                                  -\Sum_i^N log(1+(eps-1)*exp(-1/beta*delta_T)) * df
                                  - log P(Eb)

    Parameters
    ----------
    Eb_star_gp : array
        latent enthalpy at base in the reduced space for the GP prior (n_feature_latent,)
    Eb_star_gmm : array
        latent enthalpy at base in the reduced space for the GMM prior (n_feature_discrepancy,)
    V : array
        right singular vectors from PCA (n_features, n_feature_latent)
    gmm : GaussianMixture
        trained GMM model representing the prior distribution over basal enthalpy fields
    beta : scalar
        temperature scale (K) for the exponential parameterization
    beta_w : scalar
        fraction scale for the water fraction likelihood term
    Tpmp : array
        pressure melting point at each pixel (n_features,)
    Eb_mean : array
        mean of Eb in the training data for reverse standardization (n_features,)
    Eb_std : array
        std of Eb in the training data for reverse standardization (n_features,)
    dw : array
        fractional area of thawed base at each pixel (n_features,)
    df : array
        fractional area of frozen base at each pixel (n_features,)
    Eb_epsilon : scalar
        small value added to std for relaxation method in reverse standardization
          to avoid numerical issues (only to be consistent with pre-processing)

    """
    if isinstance(Eb_star_gp, np.ndarray):
        Eb_star_gp = torch.from_numpy(Eb_star_gp)
    if isinstance(Eb_star_gmm, np.ndarray):
        Eb_star_gmm = torch.from_numpy(Eb_star_gmm)
    if isinstance(V, np.ndarray):
        V = torch.from_numpy(V)
    if isinstance(Tpmp, np.ndarray):
        Tpmp = torch.from_numpy(Tpmp)
    if isinstance(Eb_mean, np.ndarray):
        Eb_mean = torch.from_numpy(Eb_mean)
    if isinstance(Eb_std, np.ndarray):
        Eb_std = torch.from_numpy(Eb_std)
    if isinstance(dw, np.ndarray):
        dw = torch.from_numpy(dw)
    if isinstance(df, np.ndarray):
        df = torch.from_numpy(df)

    # Eb = V.T @ Eb_star_gmm # map from latent space to original space
    # Eb_ori = reverse_standardize(Eb, Eb_mean, Eb_std, method='relaxation', epsilon=Eb_epsilon) # reverse standardization
    # Tb = enthalpy_to_temperature(Eb_ori, Tpmp)

    Eb_gp_physical = gp_latent_enthalpy_operator(
        V.T, 
        Eb_star_gp, 
        Eb_mean,
        Eb_std,
        method="relaxation",
        epsilon=Eb_epsilon
    )

    Eb_gmm_physical = pca_latent_enthalpy_operator(
        V.T,
        Eb_star_gmm,
        Eb_mean,
        Eb_std,
        method="relaxation",
        epsilon=Eb_epsilon
    )

    Eb_sum = Eb_gp_physical + Eb_gmm_physical
    delta_T = enthalpy_to_delta_temperature_operator(
        Eb_sum,
        Tpmp
    )

    L1 = loglikelihood_thawed(beta, delta_T, Tpmp, dw)
    L2 = loglikelihood_frozen(beta, delta_T, Tpmp, df)
    L3 = loglikelihood_wf(beta_w, Eb_sum, Tpmp)

    # Eb_star back to numpy for log_prior computation
    Eb_star_gp_np  = Eb_star_gp.detach().numpy()
    Eb_star_gmm_np = Eb_star_gmm.detach().numpy()
    log_prior_gmm_val = log_prior_gmm(Eb_star_gmm_np, gmm)
    log_prior_gp_val  = log_prior_gp(Eb_star_gp_np)
    
    if verbose:
        print(f"Log Likelihood Thawed: {L1.item():.3f}")
        print(f"Log Likelihood Frozen: {L2.item():.3f}")
        print(f"Log Likelihood Water Fraction: {L3.item():.3f}")
        print(f"Log Prior (GMM): {log_prior_gmm_val.item():.3f}")
        print(f"Log Prior (GP): {log_prior_gp_val.item():.3f}")

    return L1 + L2 + L3 + log_prior_gmm_val + log_prior_gp_val

def log_posterior_gradient(
        Eb_star_gp, 
        Eb_star_gmm, 
        V, 
        gmm, 
        beta, 
        beta_w, 
        Tpmp, 
        Eb_mean, 
        Eb_std, 
        dw, 
        df, 
        Eb_epsilon
    ):
    """   
    Compute the gradient of the log posterior prob wrt Eb.
    
    Here we use Torch AD for the two likelihood terms and use the analytical gradient for the log prior term

    Parameters
    ----------
    Eb_star : array
        basal enthalpy field in the latent space (n_latent_features,)
    V : array
        right singular vectors from PCA (n_features, n_latent_feature)
    gmm : GaussianMixture
        trained GMM model
    Tpmp : array
        pressure melting point at each pixel (n_features,)
    Eb_mean : array
        mean of Eb in the training data for reverse standardization (n_features,)
    Eb_std : array
        std of Eb in the training data for reverse standardization (n_features,)
    dw : array
        fractional area of thawed base at each pixel (n_features,)
    df : array
        fractional area of frozen base at each pixel (n_features,)
    beta : scalar
        temperature scale (K) for the exponential parameterization
    beta_w : scalar
        fraction scale for the water fraction likelihood term
    """
    if isinstance(V, np.ndarray):
        V = torch.from_numpy(V)
    if isinstance(Eb_star_gp, np.ndarray):
        Eb_star_gp = torch.from_numpy(Eb_star_gp)
    if isinstance(Eb_star_gmm, np.ndarray):
        Eb_star_gmm = torch.from_numpy(Eb_star_gmm)
    if isinstance(Tpmp, np.ndarray):
        Tpmp = torch.from_numpy(Tpmp)
    if isinstance(Eb_mean, np.ndarray):
        Eb_mean = torch.from_numpy(Eb_mean)
    if isinstance(Eb_std, np.ndarray):
        Eb_std = torch.from_numpy(Eb_std)
    if isinstance(dw, np.ndarray):
        dw = torch.from_numpy(dw)
    if isinstance(df, np.ndarray):
        df = torch.from_numpy(df)

    Eb_star_gp_tensor  = torch.tensor(Eb_star_gp, requires_grad=True)
    Eb_star_gmm_tensor = torch.tensor(Eb_star_gmm, requires_grad=True)
    # Eb_tensor = V.T @ Eb_star_gp_tensor
    # Eb_ori = reverse_standardize(Eb_tensor, Eb_mean, Eb_std, method='relaxation', epsilon=Eb_epsilon)
    # Tb = enthalpy_to_temperature(Eb_ori, Tpmp)
    Eb_gp_physical = gp_latent_enthalpy_operator(
        V.T, 
        Eb_star_gp_tensor, 
        Eb_mean,
        Eb_std,
        method="relaxation",
        epsilon=Eb_epsilon
    )

    Eb_gmm_physical = pca_latent_enthalpy_operator(
        V.T,
        Eb_star_gmm_tensor,
        Eb_mean,
        Eb_std,
        method="relaxation",
        epsilon=Eb_epsilon
    )

    Eb_sum = Eb_gp_physical + Eb_gmm_physical
    delta_T = enthalpy_to_delta_temperature_operator(
        Eb_sum,
        Tpmp
    )


    # forward compute of the likelihood terms
    llsum = loglikelihoods_sum(beta, beta_w, delta_T, Eb_sum, Tpmp, dw, df)

    # Compute gradients using AD
    llsum.backward()
    likelihood_grad_gp  = Eb_star_gp_tensor.grad.detach().numpy()
    likelihood_grad_gmm = Eb_star_gmm_tensor.grad.detach().numpy()

    # Compute gradient of log prior
    gmm_prior_grad = log_prior_gmm_gradient(Eb_star_gmm_tensor.detach().numpy(), gmm)
    gp_prior_grad  = log_prior_gp_gradient(Eb_star_gp_tensor.detach().numpy())

    # Total gradient is the sum of likelihood and prior gradients
    total_grad = likelihood_grad_gp + likelihood_grad_gmm + gmm_prior_grad + gp_prior_grad
    
    return total_grad

def log_prior_gmm_hessian(Eb, gmm):
    """
    Analytical Hessian of log GMM prior.
    
    H[log p(x)] = sum_k r_k(-Sigma_k^{-1} + g_k g_k^T) - (sum_k r_k g_k)(sum_k r_k g_k)^T
    
    Parameters
    ----------
    Eb : np.ndarray, shape (n_features,)
    gmm : trained GMM object
    
    Returns
    -------
    hessian : np.ndarray, shape (n_features, n_features)
    """
    n_features    = Eb.shape[0]
    n_components  = gmm.n_components

    component_log_probs = np.zeros(n_components)
    component_grads     = np.zeros((n_components, n_features))
    cov_invs            = []

    for k in range(n_components):
        mvn = MVN(mean=gmm.means[k],
                  covariance=gmm.covariances[k],
                  random_state=gmm.random_state)

        norm_factor, exponent = mvn.to_norm_factor_and_exponents(Eb)
        component_log_probs[k] = (np.log(gmm.priors[k])
                                  + np.log(norm_factor)
                                  + exponent[0])

        cov_inv = np.linalg.inv(gmm.covariances[k])
        cov_invs.append(cov_inv)
        diff = (Eb - gmm.means[k]).reshape(-1, 1)          
        component_grads[k] = (-cov_inv @ diff).flatten()   

    # Responsibilities via log-sum-exp (same as your gradient function)
    max_log_prob    = np.max(component_log_probs)
    responsibilities = np.exp(component_log_probs - max_log_prob)
    responsibilities /= responsibilities.sum()             

    # Hessian assembly
    weighted_hess = np.zeros((n_features, n_features))
    for k in range(n_components):
        g_k = component_grads[k].reshape(-1, 1)           
        weighted_hess += responsibilities[k] * (
            -cov_invs[k] + g_k @ g_k.T                    
        )

    # Subtract outer product of the total gradient
    mean_grad = (responsibilities[:, np.newaxis] * component_grads).sum(axis=0)
    weighted_hess -= np.outer(mean_grad, mean_grad)         

    return weighted_hess

def log_posterior_hessian(Eb_star, V, gmm, beta, beta_w, Tpmp, Eb_mean, Eb_std, dw, df, Eb_epsilon):
    """
    Hybrid Hessian of log posterior:
      - Likelihood terms: autograd (torch)
      - Prior term:       analytical GMM Hessian
    """

    # return not implemented error
    raise NotImplementedError("Hybrid Hessian of log posterior is not fully implemented yet.")

    # --- numpy → torch conversions (same as your gradient function) ---
    if isinstance(V,        np.ndarray): V        = torch.from_numpy(V)
    if isinstance(Eb_star,  np.ndarray): Eb_star  = torch.from_numpy(Eb_star)
    if isinstance(Tpmp,     np.ndarray): Tpmp     = torch.from_numpy(Tpmp)
    if isinstance(Eb_mean,  np.ndarray): Eb_mean  = torch.from_numpy(Eb_mean)
    if isinstance(Eb_std,   np.ndarray): Eb_std   = torch.from_numpy(Eb_std)
    if isinstance(dw,       np.ndarray): dw       = torch.from_numpy(dw)
    if isinstance(df,       np.ndarray): df       = torch.from_numpy(df)

    Eb_star_tensor = Eb_star.clone().detach().requires_grad_(True)

    # --- Likelihood Hessian via autograd ---
    def likelihood_fn(x):
        Eb     = V.T @ x
        Eb_ori = reverse_standardize(Eb, Eb_mean, Eb_std, method='relaxation', epsilon=Eb_epsilon)
        Tb     = enthalpy_to_temperature(Eb_ori, Tpmp)
        return loglikelihoods_sum(beta, beta_w, Tb, Eb_ori, Tpmp, dw, df)

    likelihood_hessian = torch.autograd.functional.hessian(
        likelihood_fn, Eb_star_tensor
    ).detach().numpy()

    # --- Prior Hessian analytically ---
    Eb_star_np    = Eb_star_tensor.detach().numpy()
    prior_hessian = log_prior_hessian(Eb_star_np, gmm)

    return likelihood_hessian + prior_hessian


def finite_difference_check(
        Eb_star_gp,
        Eb_star_gmm,
        V, 
        gmm, 
        beta, 
        beta_w, 
        Tpmp, 
        Eb_mean, 
        Eb_std, 
        dw, 
        df, 
        Eb_epsilon, 
        epsilon=1e-5
    ):
    """  
    Perform finite difference check for the log posterior gradient.

    Parameters
    ----------
    Eb_star_gp : array
        basal enthalpy field in the latent space for the Gaussian process (n_gp_latent_features,)
    Eb_star_gmm : array
        basal enthalpy field in the latent space for the Gaussian mixture model (n_gmm_latent_features,)
    V : array
        right singular vectors from PCA (n_features, n_latent_feature)
    gmm : GaussianMixture
        trained GMM model
    Tpmp : array
        pressure melting point at each pixel (n_features,)
    Eb_mean : array
        mean of Eb in the training data for reverse standardization (n_features,)
    Eb_std : array
        std of Eb in the training data for reverse standardization (n_features,)
    dw : array
        fractional area of thawed base at each pixel (n_features,)
    df : array
        fractional area of frozen base at each pixel (n_features,)
    beta : scalar
        temperature scale (K) for the exponential parameterization
    beta_w : scalar
        fraction scale for the water fraction likelihood term
    Eb_epsilon : scalar
        small value added to std for relaxation method in reverse standardization
    epsilon : scalar
        small perturbation for finite difference

    Returns
    -------
    finite_diff_grad : array
        Gradient computed using finite difference approximation
    """
    total_latent_dim = len(Eb_star_gp) + len(Eb_star_gmm)
    finite_diff_grad = np.zeros(total_latent_dim)
    
    for i in range(len(Eb_star_gp)):
        Eb_star_gp_plus   = np.copy(Eb_star_gp)
        Eb_star_gp_minus  = np.copy(Eb_star_gp)
        Eb_star_gmm_plus  = np.copy(Eb_star_gmm)
        Eb_star_gmm_minus = np.copy(Eb_star_gmm)
        
        Eb_star_gp_plus[i]   += epsilon
        Eb_star_gp_minus[i]  -= epsilon
        Eb_star_gmm_plus[i]  += epsilon
        Eb_star_gmm_minus[i] -= epsilon
        
        log_post_plus  = log_posterior(
            Eb_star_gp_plus, Eb_star_gmm_plus,
            V, 
            gmm, 
            beta, 
            beta_w, 
            Tpmp, 
            Eb_mean, 
            Eb_std, 
            dw, 
            df, 
            Eb_epsilon
        )
        log_post_minus = log_posterior(
            Eb_star_gp_minus, Eb_star_gmm_minus,
            V, 
            gmm, 
            beta, 
            beta_w, 
            Tpmp, 
            Eb_mean,
            Eb_std, 
            dw, 
            df, 
            Eb_epsilon
        )
        
        finite_diff_grad[i] = (log_post_plus - log_post_minus) / (2 * epsilon)
    
    return finite_diff_grad
    