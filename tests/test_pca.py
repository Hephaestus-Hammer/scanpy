"""PCA: every solver through sc.pp.pca. covariance_eigh agrees with arpack; randomized runs
on dense input and its seed matters; validate_args rejects the solver, input and seed
combinations that would not run as asked."""

from types import SimpleNamespace

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

from pca import run_pca, validate_args


def _adata(seed=0, n=300, g=40):
    X = sp.random(n, g, density=0.3, random_state=seed, format="csr") * 5
    return ad.AnnData(X=X.astype(np.float64))


def _args(solver, seed):
    return SimpleNamespace(solver=solver, n_components=5, random_seed=seed, blas_threads=0)


def test_covariance_eigh_matches_arpack():
    emb_c, *_ = run_pca(_adata(), _args("covariance_eigh", None))
    emb_a, *_ = run_pca(_adata(), _args("arpack", 0))
    np.testing.assert_allclose(np.abs(emb_c), np.abs(emb_a), rtol=1e-6, atol=1e-8)  # signs are arbitrary


def test_randomized_dense_runs_and_its_seed_matters():
    """sklearn's randomized PCA on dense input: approximate, so the seed moves the result."""
    def flat():
        return ad.AnnData(X=sp.random(300, 80, density=0.3, random_state=1).toarray())
    e0, *_ = run_pca(flat(), _args("randomized", 0))
    e1, *_ = run_pca(flat(), _args("randomized", 1))
    e0b, *_ = run_pca(flat(), _args("randomized", 0))
    assert e0.shape == (300, 5)
    assert not np.allclose(np.abs(e0), np.abs(e1), atol=1e-6)
    np.testing.assert_array_equal(e0, e0b)  # same seed, same result


# ---- validate_args: what runs and what is rejected -----------------------------------------

def _cli(solver, seed, dense="false"):
    return SimpleNamespace(solver=solver, random_seed=seed, dense=dense)


@pytest.mark.parametrize("solver, seed, dense", [
    ("arpack", 0, "false"), ("arpack", 0, "true"),
    ("randomized", 0, "true"),
    ("full", None, "true"),
    ("covariance_eigh", None, "false"), ("covariance_eigh", None, "true"),
])
def test_valid_combinations_pass(solver, seed, dense):
    validate_args(_cli(solver, seed, dense))


@pytest.mark.parametrize("solver, seed, dense, message", [
    ("randomized", 0, "false", "needs --dense true"),            # sparse input
    ("full", None, "false", "needs --dense true"),               # sklearn refuses sparse
    ("covariance_eigh", 0, "false", "takes no --random_seed"),   # deterministic
    ("full", 0, "true", "takes no --random_seed"),
    ("arpack", None, "false", "pass --random_seed"),             # seeded
    ("randomized", None, "true", "pass --random_seed"),
])
def test_invalid_combinations_raise(solver, seed, dense, message):
    with pytest.raises(SystemExit, match=message):
        validate_args(_cli(solver, seed, dense))


def test_scale_true_is_the_pca_of_standardised_genes():
    """--scale true: the PCA of (X - mean) / sd, while a sparse X stays sparse for the solver."""
    a = _adata(seed=3)
    X = a.X.toarray()
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    ref = ad.AnnData(X=Z)
    args = _args("covariance_eigh", None)
    emb_ref, *_ = run_pca(ref, args)
    args.scale = "true"
    emb_s, *_ = run_pca(a, args)
    assert sp.issparse(a.X)  # scaled in place, still sparse
    np.testing.assert_allclose(np.abs(emb_s), np.abs(emb_ref), rtol=1e-6, atol=1e-8)
    emb_c, *_ = run_pca(_adata(seed=3), _args("covariance_eigh", None))
    assert not np.allclose(np.abs(emb_c), np.abs(emb_s), atol=1e-3)  # a different PCA from centred only
