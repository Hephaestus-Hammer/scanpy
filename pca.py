#!/usr/bin/env python3
"""
PCA module (scanpy-backed) for omnibenchmark.

Output
------
File: {output_dir}/{name}_embedding.tsv

Tab-separated, with header row:
  cell_id  PC1  PC2  ...  PC{n_components}

One row per cell; values are float64 PCA scores.

Implementation notes
--------------------
- Genes are mean-centered before PCA via sc.pp.pca(zero_center=True).
- --scale false (default): centred only, no per-gene variance scaling, the
  estimand of every pipeline in the main benchmark.
- --scale true: every gene divided by its standard deviation first, with
  sc.pp.scale(zero_center=False, max_value=None), so a sparse matrix stays
  sparse and every solver runs on the input it runs on unscaled. sc.pp.pca
  then centres, so the PCA is that of (X - mean) / sd: unit variance, as
  Seurat's ScaleData and brisc's pca(scale=True), without clipping (clipping
  needs the centred, dense matrix).

--solver randomized on sparse input was silently ignored (measured 2026-08-15)
-----------------------------------------------------------------------------
Every solver goes through sc.pp.pca. Without --dense true this module feeds it a
SPARSE matrix (CSR),
and sklearn's PCA accepts only {'arpack', 'covariance_eigh'} for sparse input.
scanpy therefore coerces svd_solver='randomized' to 'arpack' and warns:

    UserWarning: Ignoring svd_solver='randomized' and using arpack,
    sklearn.decomposition._pca.PCA (with sparse input) only supports
    dict_keys(['arpack', 'covariance_eigh'])

The warning goes to stderr and is invisible in benchmark results, so the
'randomized' arm has been producing byte-identical output to 'arpack' — a
duplicate job, not a second solver. `choices=["arpack", "randomized"]` in the
parser advertises a solver this module cannot deliver.

WHY sklearn refuses: PCA must mean-centre, and for sparse input the centring
has to stay implicit — arpack does it through a LinearOperator, covariance_eigh
through the Gram matrix. sklearn's randomized path calls randomized_svd on the
centred matrix, which would mean materialising X - mean, i.e. densifying. So
sklearn rejects it rather than silently blowing up memory.

This is an sklearn-PCA limitation, NOT a mathematical one. Implicit centring
composes fine with a randomised range finder — (X - 1 mu^T) O = X O - 1 (mu^T O),
all matvecs — which is how R's irlba does it via center=. Demonstrated by the
benchmark's own sibling modules, all on the same sparse CSR input and without
densifying: rapids-singlecell randomized-halko (seed-sensitive), scrapper
random (seed-sensitive), and sklearn's own TruncatedSVD with
algorithm="randomized" (which is allowed precisely because it does not centre).

Measured on be1 (1715 x 2000), n_comps=10, vs sparse arpack:
    dense full          1.0e-12   (a third exact solver; adds nothing)
    dense randomized    9.9e-4    (genuinely different)
    dense randomized, seed 42 vs 43   1.7e-3   (genuinely seed-sensitive)
Note the seed effect exceeds the approximation bias. Also covariance_eigh
agrees with arpack to 8e-13, so on sparse input the solver axis is degenerate.

FIX OPTIONS, in increasing order of work:
  1. Drop "randomized" from choices — stop advertising it. Honest, one line.
  2. Densify only when solver == randomized, documenting the memory cost
     (27MB for be1, ~2.5GB for pbmc at 157k x 2000). Buys a CPU approximate arm
     with a real seed axis -- but note the benchmark ALREADY has approximate,
     seed-sensitive arms from scrapper random (CPU) and rapids randomized-halko
     (GPU), so this is a second one, not the only one.
  2b. Better if the arm is wanted: implement implicit centring around a
     randomised range finder, as irlba does, and keep the input sparse. More
     work than densifying, but it is the thing sklearn is missing rather than a
     workaround for it.
  3. Expose covariance_eigh instead — but it is numerically the same as arpack
     here, so it adds a job, not information.

--solver covariance_eigh
------------------------
A direct method: eigendecomposition of the gene covariance (Gram) matrix, with
no iterations, tolerance or random start, so it takes no --random_seed. Works on
sparse and dense input. Exposed for deterministic baselines, where it removes
arpack's random start vector as a source of run-to-run variation even though the
two agree closely (see above).

Solver, input and seed are checked before anything runs (validate_args)
----------------------------------------------------------------------
A combination that would not run as asked is an error, not a warning on stderr:

  --solver randomized, sparse input    rejected: pass --dense true (on sparse input
                                       sklearn's PCA would run arpack, see above)
  --solver full, sparse input          sklearn refuses it: pass --dense true
  --solver full / covariance_eigh      deterministic: --random_seed is rejected
  --solver arpack / randomized         seeded: --random_seed is required
"""

import argparse
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import scipy.sparse as sp
import anndata as ad
import scanpy as sc
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).parent / "src"))  # vendored `common` (src/common) + module-local writers
from common import cli  # noqa: E402
from writers import Embedding, Loadings, write_embeddings, write_loadings  # noqa: E402
from phases import init_logger, phase  # noqa: E402  (obkit optional: see src/phases.py)


def parse_args():
    # We own the parser; src/common/cli injects the shared contract (base args + the
    # `PCA` stage I/O from common/schema). This module's method params are
    # hand-rolled below, so the whole CLI stays visible here.
    p = argparse.ArgumentParser(description="PCA module (scanpy-backed)")
    cli.add_base_args(p)             # --output_dir, --name
    cli.add_stage_args(p, "PCA")     # --normalized_selected_h5
    p.add_argument("--solver", type=str, required=True,
                   choices=["arpack", "randomized", "full", "covariance_eigh"],
                   help="PCA solver, through sc.pp.pca (see validate_args for the valid combinations)")
    # Dense vs sparse is its own axis, not a side effect of the solver: the
    # paper contrasts the two, and only the dense path puts real work through
    # BLAS-3. Materialised in the loader so peak RSS reflects the format under
    # test instead of holding a sparse and a dense copy at once.
    p.add_argument("--dense", type=str, default="false", choices=["true", "false"],
                   help="materialise the matrix dense before PCA")
    # Snakemake exports OMP_NUM_THREADS = <rule threads> (default 1), pinning
    # the BLAS to one thread whichever implementation is linked. 0 = inherit.
    # Compute precision. The FEAT matrix arrives float64 (R numeric), so this
    # module computes in float64 today; scanpy's own dtype argument sets the
    # dtype of the *result*, not of the computation, so it cannot isolate this.
    # "input" leaves the matrix as read.
    p.add_argument("--dtype", type=str, default="input",
                   choices=["input", "float32", "float64"],
                   help="cast the matrix before PCA (input = leave as read)")
    p.add_argument("--scale", type=str, default="false", choices=["true", "false"],
                   help="true: scale every gene to unit variance before PCA (no clipping); "
                        "false: centre only")
    p.add_argument("--blas_threads", type=int, default=0,
                   help="BLAS threads (0 = inherit OMP_NUM_THREADS)")
    p.add_argument("--n_components", type=int, required=True,
                   help="Number of principal components to compute")
    p.add_argument("--random_seed", type=int, default=None,
                   help="Seed for the seeded solvers (arpack, randomized): required "
                        "there, rejected for the deterministic ones (full, covariance_eigh)")
    return p.parse_args()


def detect_format(h5_path):
    """'omni', '10x' or 'h5ad', from the file's HDF5 layout (all three arrive at the same path).

    omni: /matrix with genes and barcodes (CSC genes x cells, the omni-scrna layout).
    10x:  /matrix with a features group (Cell Ranger v3 HDF5).
    h5ad: AnnData (X, obs, var at the root); X sparse or dense.
    """
    with h5py.File(h5_path, "r") as h5:
        if "matrix" in h5:
            return "10x" if "features" in h5["matrix"] else "omni"
        if "X" in h5 and "obs" in h5 and "var" in h5:
            return "h5ad"
    raise SystemExit(f"{h5_path}: neither the omni layout, 10x HDF5 nor h5ad")


def load_matrix(h5_path, dense=False):
    """Cells x genes AnnData from any of the input formats, X as stored (CSR or dense);
    dense=True materialises a sparse X dense."""
    fmt = detect_format(h5_path)
    if fmt == "h5ad":
        adata = ad.read_h5ad(h5_path)
        if sp.issparse(adata.X):
            adata.X = sp.csr_matrix(adata.X)
    elif fmt == "10x":
        adata = sc.read_10x_h5(h5_path)
        if "gene_ids" in adata.var:
            adata.var_names = adata.var["gene_ids"].astype(str).to_numpy()
        adata.var = adata.var.iloc[:, :0]
    else:
        with h5py.File(h5_path, "r") as h5:
            g = h5["matrix"]
            data = g["data"][:]
            indices = g["indices"][:]
            indptr = g["indptr"][:]
            shape = tuple(g["shape"][:])
            gene_ids = g["genes"][:].astype(str)
            cell_ids = g["barcodes"][:].astype(str)
        X = sp.csc_matrix((data, indices, indptr), shape=shape).T.tocsr()  # cells x genes
        adata = ad.AnnData(X=X)
        adata.obs_names = cell_ids
        adata.var_names = gene_ids
    print(f"  input: {fmt}, {'sparse' if sp.issparse(adata.X) else 'dense'} as stored")
    if dense and sp.issparse(adata.X):
        # Drop the sparse copy so peak reflects one representation rather than both.
        adata.X = adata.X.toarray()
        print(f"  dense matrix: {adata.X.nbytes / 1e6:.0f} MB")
    adata.uns["input_format"] = fmt
    return adata


def run_pca(adata, args):
    # Chunked mode triggers IncrementalPCA. It is most effective with backed
    # AnnData; for in-memory data it provides no memory benefit and is slower.
    # Sparse inputs get densified per chunk during partial_fit.
    #chunked = args.chunked == "true"
    chunked = False

    limits = args.blas_threads if args.blas_threads > 0 else None
    if limits:
        print(f"  blas threads limited to {limits} "
              f"(OMP_NUM_THREADS was {os.environ.get('OMP_NUM_THREADS', 'unset')})")
    with threadpool_limits(limits=limits):
      if getattr(args, "scale", "false") == "true":
        # unit variance without centring: X stays sparse; sc.pp.pca centres below
        sc.pp.scale(adata, zero_center=False, max_value=None)
        print("  scaled every gene to unit variance (not clipped)")
      sc.pp.pca(
        adata,
        n_comps=args.n_components,
        zero_center=True,
        svd_solver=args.solver if not chunked else None,
        random_state=args.random_seed,
        chunked=chunked,
        chunk_size=args.chunk_size if chunked else None,
      )

    embedding = np.asarray(adata.obsm["X_pca"], dtype=np.float64)
    loadings = np.asarray(adata.varm["PCs"], dtype=np.float64)
    variance = np.asarray(adata.uns["pca"]["variance"], dtype=np.float64)
    variance_ratio = np.asarray(adata.uns["pca"]["variance_ratio"], dtype=np.float64)
    return embedding, loadings, variance, variance_ratio


SEEDED = {"arpack", "randomized"}            # random start vector / test matrix
DETERMINISTIC = {"full", "covariance_eigh"}  # no RNG


def validate_args(args):
    """Reject a solver, input and seed combination that would not run as asked, instead of
    letting sklearn refuse it mid-run or a seed go unused. (The chunked / IncrementalPCA
    checks return with --chunked, which is not exposed.)"""
    if args.solver == "randomized" and args.dense != "true":
        sys.exit("error: --solver randomized needs --dense true: on sparse input sklearn's PCA "
                 "accepts only arpack and covariance_eigh, and scanpy would run arpack instead")
    if args.solver == "full" and args.dense != "true":
        sys.exit("error: --solver full needs --dense true: sklearn refuses sparse input for it, "
                 "and scanpy would substitute another solver")
    if args.solver in DETERMINISTIC and args.random_seed is not None:
        sys.exit(f"error: --solver {args.solver} is deterministic and takes no --random_seed")
    if args.solver in SEEDED and args.random_seed is None:
        sys.exit(f"error: --solver {args.solver} is seeded: pass --random_seed")



def main():
    args = parse_args()
    validate_args(args)
    print(f"Full command: {' '.join(sys.argv)}")
    for k in ("output_dir", "name", "normalized_selected_h5", "solver", "n_components", "random_seed", "scale"):
        print(f"  {k}: {getattr(args, k)}")

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    init_logger(str(args.output_dir))

    with phase("load") as attrs:
        adata = load_matrix(args.normalized_selected_h5, dense=args.dense == "true")
        if args.solver == "full" and sp.issparse(adata.X):
            raise SystemExit("--solver full is dense-only (sklearn refuses sparse "
                             "input); pass --dense true (or a dense h5ad) rather than let "
                             "scanpy silently substitute another solver")
        attrs["format"] = adata.uns["input_format"]
        attrs["layout"] = "sparse" if sp.issparse(adata.X) else "dense"
        if args.dtype != "input":
            adata.X = adata.X.astype(args.dtype)
        print(f"  compute dtype: {adata.X.dtype}")
        attrs["n_cells"] = adata.n_obs
        attrs["n_genes"] = adata.n_vars
    gene_ids = np.array(adata.var_names)
    cell_ids = np.array(adata.obs_names)
    print(f"  matrix (cells x genes): {adata.shape}")

    with phase("pca") as attrs:
        embedding, loadings, variance, variance_ratio = run_pca(adata, args)
        attrs["solver"] = args.solver or "chunked"
        attrs["n_components"] = args.n_components
    print(f"  embedding: {embedding.shape}, loadings: {loadings.shape}")

    with phase("write"):
        col_names = [f"PC{i + 1}" for i in range(embedding.shape[1])]
        embedding_out = cli.output_path(args, "embedding_tsv", "_embedding.tsv")
        write_embeddings(Embedding(embedding, list(cell_ids), col_names), embedding_out)

        loadings_out = cli.output_path(args, "loadings_tsv", "_loadings.tsv")
        write_loadings(Loadings(loadings, list(gene_ids), col_names), loadings_out)
    print(f"  wrote: {embedding_out}")
    print(f"  wrote: {loadings_out}")


if __name__ == "__main__":
    main()
