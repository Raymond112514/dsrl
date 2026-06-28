import numpy as np
from sklearn.decomposition import PCA


def fit_action_basis(data, n_components):
    """Fit PCA on (N, D) denoised actions. Returns V (D, k), per-PC and total explained variance."""
    centered = data - data.mean(axis=0)
    k = min(n_components, centered.shape[0], centered.shape[1])
    pca = PCA(n_components=k)
    pca.fit(centered)
    return pca.components_.T, pca.explained_variance_ratio_
