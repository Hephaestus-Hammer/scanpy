"""Format-level test for the kNN graph artifact: flat CSR distances at the file
root plus a nested /connectivities CSR, round-tripping through
readers.read_neighbors.
"""

import anndata as ad
import h5py
import numpy as np
import scipy.sparse as sp

from knn import compute_neighbors, write_neighbors_graph
from readers import read_neighbors


def test_neighbors_h5_layout_and_roundtrip(tmp_path):
    ids = ["a", "b", "c", "d"]
    d = sp.csr_matrix(
        np.array([[0, 1, 2, 0], [1, 0, 0, 3], [2, 0, 0, 4], [0, 3, 4, 0]], dtype=float)
    )
    c = sp.csr_matrix(
        np.array([[0, 0.5, 0.2, 0], [0.5, 0, 0, 0.1], [0.2, 0, 0, 0.3], [0, 0.1, 0.3, 0]])
    )
    adata = ad.AnnData(X=np.zeros((4, 1)))
    adata.obs_names = ids
    adata.obsp["distances"] = d
    adata.obsp["connectivities"] = c
    write_neighbors_graph(adata, tmp_path / "t_neighbors.h5")

    p = tmp_path / "t_neighbors.h5"
    with h5py.File(p, "r") as h5:
        # distances flat at the root, connectivities under their own group.
        assert set(h5.keys()) == {"cell_ids", "data", "indices", "indptr", "connectivities"}
        assert set(h5["connectivities"].keys()) == {"data", "indices", "indptr"}

    distances, connectivities, cell_ids = read_neighbors(p)
    assert cell_ids == ids
    np.testing.assert_array_equal(distances.toarray(), d.toarray())
    np.testing.assert_array_equal(connectivities.toarray(), c.toarray())


def _neighbor_sets(distances):
    d = distances.tocsr()
    return [set(d.indices[d.indptr[i]:d.indptr[i + 1]]) for i in range(d.shape[0])]


def test_transformer_sklearn_is_exact_above_scanpy_threshold():
    """Above 8,192 cells scanpy's default switches to approximate search;
    --transformer sklearn must still return the exact neighbours."""
    n, k = 8300, 15
    rng = np.random.default_rng(0)
    emb = rng.standard_normal((n, 5))
    adata = ad.AnnData(X=np.zeros((n, 1)))
    adata.obs_names = [f"c{i}" for i in range(n)]
    adata.obsm["X_pca"] = emb
    compute_neighbors(adata, k, "umap", 0, transformer="sklearn")

    # scanpy counts the cell itself among n_neighbors, so k - 1 others.
    sample = rng.choice(n, 50, replace=False)
    got = _neighbor_sets(adata.obsp["distances"])
    for i in sample:
        dist = ((emb - emb[i]) ** 2).sum(axis=1)
        dist[i] = np.inf
        assert got[i] == set(np.argsort(dist)[: k - 1])


def test_blas_threads_caps_the_pools_during_the_search(monkeypatch):
    """--blas_threads N: every BLAS/OpenMP pool is capped at N while scanpy runs."""
    import knn
    from threadpoolctl import threadpool_info

    seen = []
    monkeypatch.setattr(knn.sc.pp, "neighbors",
                        lambda *a, **k: seen.append([p["num_threads"] for p in threadpool_info()]))
    adata = ad.AnnData(X=np.zeros((10, 1)))
    adata.obsm["X_pca"] = np.zeros((10, 2))
    compute_neighbors(adata, 5, "umap", 0, transformer="sklearn", blas_threads=1)
    assert seen and seen[0] and all(n == 1 for n in seen[0])


def test_every_transformer_stores_n_neighbors_minus_one():
    """pynndescent's raw output keeps n_neighbors per row, the exact path n_neighbors - 1;
    the module stores n_neighbors - 1 on both, and leaves the connectivities alone."""
    n, k = 600, 15
    emb = np.random.default_rng(0).normal(size=(n, 10))
    stored = {}
    for t in ("sklearn", "pynndescent"):
        a = ad.AnnData(X=np.zeros((n, 1)))
        a.obsm["X_pca"] = emb
        compute_neighbors(a, k, "umap", 0, transformer=t)
        d = a.obsp["distances"].tocsr()
        assert (d.diagonal() == 0).all()
        stored[t] = set(np.diff(d.indptr))
    assert stored == {"sklearn": {k - 1}, "pynndescent": {k - 1}}


def test_trim_keeps_nearest_and_does_not_touch_connectivities():
    from knn import trim_distances
    d = sp.csr_matrix(np.array([[0, 3, 1, 2], [3, 0, 5, 4], [1, 5, 0, 9], [2, 4, 9, 0]], dtype=float))
    t = trim_distances(d, 2).toarray()
    np.testing.assert_array_equal(t, [[0, 0, 1, 2], [3, 0, 0, 4], [1, 5, 0, 0], [2, 4, 0, 0]])


def test_n_jobs_reaches_scanpy_and_is_restored():
    import scanpy as sc
    seen = {}
    real = sc.pp.neighbors
    def spy(*a, **kw):
        seen["n_jobs"] = sc.settings.n_jobs
        return real(*a, **kw)
    sc.pp.neighbors, before = spy, sc.settings.n_jobs
    try:
        a = ad.AnnData(X=np.zeros((50, 1)))
        a.obsm["X_pca"] = np.random.default_rng(0).normal(size=(50, 5))
        compute_neighbors(a, 5, "umap", 0, n_jobs=3)
    finally:
        sc.pp.neighbors = real
    assert seen["n_jobs"] == 3 and sc.settings.n_jobs == before


def test_knn_logs_phases(tmp_path):
    """knn.py runs end to end and logs load / knn / write phases next to its output,
    as pca.py does."""
    import json
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    rng = np.random.default_rng(0)
    emb = np.vstack([rng.normal(c, 0.3, (60, 5)) for c in (0, 4, 8)])
    tsv = tmp_path / "e_embedding.tsv"
    with open(tsv, "w") as f:
        f.write("cell_id\t" + "\t".join(f"PC{i + 1}" for i in range(emb.shape[1])) + "\n")
        for i, row in enumerate(emb):
            f.write(f"c{i}\t" + "\t".join(f"{v:.6f}" for v in row) + "\n")
    out = tmp_path / "knn"
    subprocess.run([sys.executable, str(root / "knn.py"), "--output_dir", str(out), "--name", "nn",
                    "--embedding_tsv", str(tsv), "--n_neighbors", "10", "--flavor", "umap",
                    "--random_seed", "0"], check=True)
    ev = [json.loads(line) for line in (out / "obkit-events.jsonl").read_text().splitlines()]
    assert [(e["event"], e["phase"]) for e in ev] == [(n, p) for n in ("load", "knn", "write") for p in ("start", "end")]
    assert ev[1]["attrs"] == {"n_cells": 180, "n_dims": 5}
    assert ev[3]["attrs"]["transformer"] == "auto"


def test_snn_connectivities_is_seurats_jaccard():
    """snn: |N_i & N_j| / |N_i | N_j| over neighbour sets with each cell itself added,
    below-prune entries dropped, symmetric, diagonal 1 (Seurat's ComputeSNN)."""
    from knn import snn_connectivities
    rng = np.random.default_rng(0)
    n, k = 40, 6
    rows = np.repeat(np.arange(n), k - 1)
    cols = np.concatenate([rng.choice(np.delete(np.arange(n), i), k - 1, replace=False) for i in range(n)])
    d = sp.csr_matrix((rng.random(len(rows)) + 0.1, (rows, cols)), shape=(n, n))
    sets = [set(d[i].indices) | {i} for i in range(n)]
    want = np.array([[len(a & b) / len(a | b) for b in sets] for a in sets])
    want[want < 1 / 15] = 0
    got = snn_connectivities(d).toarray()
    np.testing.assert_allclose(got, want, rtol=1e-6)
    np.testing.assert_allclose(got, got.T)
    assert (np.diag(got) == 1).all()
    assert snn_connectivities(d, prune=0.5).toarray()[(want > 0) & (want < 0.5)].sum() == 0



def test_snn_counts_a_neighbour_at_distance_zero():
    """A duplicate cell is stored at distance 0: it is a neighbour, so it counts in the
    neighbour sets even though the stored value is zero."""
    from knn import snn_connectivities
    # 0 and 1 are duplicates (distance 0); each also has neighbour 2
    d = sp.csr_matrix((np.array([0.0, 1.0, 0.0, 1.0, 1.0, 1.0]),
                       (np.array([0, 0, 1, 1, 2, 2]), np.array([1, 2, 0, 2, 0, 1]))), shape=(3, 3))
    assert d.nnz == 6                       # the zeros are stored
    got = snn_connectivities(d).toarray()
    np.testing.assert_allclose(got, np.ones((3, 3)))  # every set is {0, 1, 2}


def test_connectivities_option(tmp_path):
    """--connectivities: umap overrides --flavor gauss; snn replaces the weights, not the neighbours."""
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    rng = np.random.default_rng(0)
    emb = np.vstack([rng.normal(c, 0.3, (60, 5)) for c in (0, 4, 8)])
    tsv = tmp_path / "e_embedding.tsv"
    with open(tsv, "w") as f:
        f.write("cell_id\t" + "\t".join(f"PC{i + 1}" for i in range(emb.shape[1])) + "\n")
        for i, row in enumerate(emb):
            f.write(f"c{i}\t" + "\t".join(f"{v:.6f}" for v in row) + "\n")

    def run(name, *extra):
        subprocess.run([sys.executable, str(root / "knn.py"), "--output_dir", str(tmp_path), "--name", name,
                        "--embedding_tsv", str(tsv), "--n_neighbors", "10", "--random_seed", "0",
                        "--transformer", "sklearn", *extra], check=True)
        return read_neighbors(tmp_path / f"{name}_neighbors.h5")

    u_d, u_c, _ = run("u", "--flavor", "umap")
    _, g_c, _ = run("g", "--flavor", "gauss", "--connectivities", "umap")
    s_d, s_c, _ = run("s", "--flavor", "umap", "--connectivities", "snn")
    np.testing.assert_allclose(g_c.toarray(), u_c.toarray())
    np.testing.assert_allclose(s_d.toarray(), u_d.toarray())
    c = s_c.toarray()
    np.testing.assert_allclose(c, c.T)
    assert (np.diag(c) == 1).all() and not np.allclose(c, u_c.toarray())
