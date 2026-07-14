import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA


def fit_action_basis(data, n_components):
    """Fit PCA on (N, D) actions. Returns V (D, k), per-PC explained variance."""
    centered = data - data.mean(axis=0)
    k = min(n_components, centered.shape[0], centered.shape[1])
    pca = PCA(n_components=k)
    pca.fit(centered)
    return pca.components_.T, pca.explained_variance_ratio_


def make_random_basis(feature_dim, n_components, seed=None):
    """Random orthonormal basis via QR. Returns V (D, k), uniform explained ratios."""
    k = min(n_components, feature_dim)
    if k <= 0:
        raise ValueError(f"n_components must be > 0, got {n_components}")
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(feature_dim, k)))
    V = Q[:, :k].astype(np.float32)
    explained = np.full(k, 1.0 / k, dtype=np.float32)
    return V, explained


def save_action_basis(path, V, explained_variance_ratio, **metadata):
    """Save basis in the format produced by dimension/fit_demo_eigenspace.py."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    V = np.asarray(V, dtype=np.float32)
    explained_variance_ratio = np.asarray(explained_variance_ratio, dtype=np.float32)
    np.savez_compressed(
        path,
        V=V,
        explained_variance_ratio=explained_variance_ratio,
        n_components=np.array([V.shape[1]], dtype=np.int32),
        feature_dim=np.array([V.shape[0]], dtype=np.int32),
    )
    meta = {
        "n_components": int(V.shape[1]),
        "feature_dim": int(V.shape[0]),
        "total_explained_variance": float(explained_variance_ratio.sum()),
        "explained_variance_ratio": explained_variance_ratio.tolist(),
        **metadata,
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))


def load_action_basis(path, n_basis=None):
    """Load offline basis. Returns V (D, k), explained_variance_ratio (k,)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Offline basis not found: {path}")

    with np.load(path) as data:
        V = np.asarray(data["V"], dtype=np.float32)
        explained = np.asarray(data["explained_variance_ratio"], dtype=np.float32)

    if n_basis is not None:
        k = min(n_basis, V.shape[1])
        V = V[:, :k]
        explained = explained[:k]

    return V, explained


def resolve_offline_basis_path(basis_dir, chunk_size, suite="libero_90"):
    """Resolve pooled basis file saved by fit_demo_eigenspace.py."""
    basis_dir = Path(basis_dir)
    candidates = [
        basis_dir / f"{suite}_k{chunk_size}.npz",
        basis_dir / suite / f"{suite}_k{chunk_size}.npz",
    ]
    for path in candidates:
        if path.is_file():
            return path
    tried = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"No pooled offline basis for suite '{suite}' with chunk_size={chunk_size}. "
        f"Tried: {tried}"
    )
