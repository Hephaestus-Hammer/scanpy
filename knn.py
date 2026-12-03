#!/usr/bin/env python3
"""kNN graph module (scanpy-backed) for omnibenchmark.

One entrypoint for two stages: NNG (--embedding_tsv, any embedding) and NNG_C
(--corrected_tsv, batch-corrected), told apart by the input flag ob passes.
Command line parsed with obkit (`obkit.cli`).

Output HDF5: neighbors_h5 (NNG) or neighbors_corrected_h5 (NNG_C), at the path
ob passes as `--output <id>=PATH` (api 0.8).
  Flat CSR of the kNN distance graph at the file root, matching the R metrics
  reader (graph.R::read_csr_h5), which reads these datasets from the root:
    /cell_ids   string array (n_cells,)
    /data       CSR data
    /indices    CSR column indices (0-based)
    /indptr     CSR row pointers
  The connectivities scanpy builds alongside the distances are stored under a
  nested group so the clustering stage can read them directly instead of
  reconstructing them (both graphs share /cell_ids):
    /connectivities/{data,indices,indptr}  CSR (n_cells, n_cells)
"""

import sys
from pathlib import Path

import anndata as ad
import numpy as np
import scanpy as sc
from obkit import cli

sys.path.insert(0, str(Path(__file__).parent / "src"))  # module-local writers
from writers import NeighborGraph, read_embeddings, write_graph  # noqa: E402

# One entrypoint, two stages. Each stage passes a different input flag and
# expects a different output: stage -> (input id, output id).
STAGES = {
    "NNG": ("embedding_tsv", "neighbors_h5"),
    "NNG_C": ("corrected_tsv", "neighbors_corrected_h5"),
}


def write_neighbors_graph(adata, out):
    write_graph(NeighborGraph(adata.obsp["distances"], adata.obsp["connectivities"],
                              adata.obs_names.to_list()), out)
    print(f"  wrote: {out}")


def main():
    argv = sys.argv[1:]
    stage = "NNG_C" if "--corrected_tsv" in argv else "NNG"
    input_id, output_id = STAGES[stage]
    args = (
        cli.schema(f"src/common/schema/{stage}.json")
        .params(
            n_neighbors=int,
            flavor=cli.param(str, choices=["umap", "gauss"]),
            random_seed=int,
        )
        .outputs(output_id)
        .parse(argv)
    )
    print(f"Full command: {' '.join(sys.argv)}")
    print(f"  stage: {stage}")
    for k, v in vars(args).items():         # input and params, in declaration order
        if k not in ("outputs", "from_files"):
            print(f"  {k}: {v}")
    for oid, path in args.outputs.items():
        print(f"  output {oid}: {path}")

    emb = read_embeddings(getattr(args, input_id))

    adata = ad.AnnData(X=np.zeros((emb.matrix.shape[0], 1)))
    adata.obs_names = emb.row_ids
    adata.obsm["X_pca"] = emb.matrix

    sc.pp.neighbors(adata, n_neighbors=args.n_neighbors, method=args.flavor,
                    use_rep="X_pca", random_state=args.random_seed)

    write_neighbors_graph(adata, args.outputs[output_id])


if __name__ == "__main__":
    main()
