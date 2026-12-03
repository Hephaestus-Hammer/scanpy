#!/usr/bin/env python3
"""Leiden clustering module (scanpy-backed) for omnibenchmark.

Reads the kNN distances + connectivities from the knn entrypoint, runs Leiden
on the connectivities, and writes cell_id<TAB>cluster.

One entrypoint for two stages, told apart by the input flag ob passes:
  CLUST    --neighbors_h5            -> clusters_tsv
  CLUST_C  --neighbors_corrected_h5  -> clusters_corrected_tsv (batch-corrected)
The output goes to the path ob passes as `--output <id>=PATH` (api 0.8).
Command line parsed with obkit (`obkit.cli`).

Flavor / partition type
------------------------
--flavor igraph     sc.tl.leiden(flavor="igraph")         — igraph C-core
--flavor leidenalg  sc.tl.leiden(flavor="leidenalg", ...) — leidenalg backend

When --flavor leidenalg, --partition_type selects the objective:
  RBConfiguration   resolution-aware (Reichardt-Bornholdt)
  CPM               resolution-aware (Constant Potts Model)
  Modularity        no resolution (classic modularity)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import scanpy as sc
from obkit import cli

sys.path.insert(0, str(Path(__file__).parent / "src"))  # module-local writers
from writers import Labels, read_graph, write_labels  # noqa: E402

log = logging.getLogger(__name__)

_PARTITION_CLASSES = {
    "RBConfiguration": "RBConfigurationVertexPartition",
    "CPM": "CPMVertexPartition",
    "Modularity": "ModularityVertexPartition",
}
_RESOLUTION_AWARE = {"RBConfiguration", "CPM"}

# One entrypoint, two stages. Each stage passes a different input flag and
# expects a different output: stage -> (input id, output id).
STAGES = {
    "CLUST": ("neighbors_h5", "clusters_tsv"),
    "CLUST_C": ("neighbors_corrected_h5", "clusters_corrected_tsv"),
}


def build_adata(neighbors_h5):
    """AnnData with the stored distances/connectivities graph wired up for scanpy."""
    g = read_graph(neighbors_h5)
    distances, connectivities, cell_ids = g.distances, g.connectivities, g.row_ids
    adata = ad.AnnData(X=np.zeros((len(cell_ids), 1)))
    adata.obs_names = cell_ids
    adata.obsp["distances"] = distances
    adata.obsp["connectivities"] = connectivities
    adata.uns["neighbors"] = {
        "distances_key": "distances",
        "connectivities_key": "connectivities",
    }
    return adata, cell_ids


def cluster_leiden(adata, flavor, partition_type, resolution, random_seed):
    if flavor == "igraph": # TODO(Noemi): we want it as a constant not hard coded
        sc.tl.leiden(adata, resolution=resolution, random_state=random_seed,
                     flavor="igraph", n_iterations=2, directed=False)
    else:
        import leidenalg #TODO(Noemi): possibly change and put into env 
        pt = getattr(leidenalg, _PARTITION_CLASSES[partition_type])
        kw = dict(flavor="leidenalg", partition_type=pt, #TODO(Noemi): iteration strategy? -1 is to convergence, 2 is faster
                  random_state=random_seed, n_iterations=2, directed=False)
        if partition_type in _RESOLUTION_AWARE:
            kw["resolution"] = resolution
        elif resolution != 1.0:
            log.warning("%s does not support resolution — value %.4f ignored.",
                        partition_type, resolution)
        sc.tl.leiden(adata, **kw)
    return adata.obs["leiden"].to_list()


def main():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    argv = sys.argv[1:]
    stage = "CLUST_C" if "--neighbors_corrected_h5" in argv else "CLUST"
    input_id, output_id = STAGES[stage]
    args = (
        cli.schema(f"src/common/schema/{stage}.json")
        .params(
            resolution=float,
            random_seed=int,
            flavor=cli.param(str, choices=["igraph", "leidenalg"]),
            partition_type=cli.param(str, default="RBConfiguration",
                                     choices=list(_PARTITION_CLASSES)),
        )
        .outputs(output_id)
        .parse(argv)
    )
    print(f"Full command: {' '.join(sys.argv)}")
    print(f"  stage: {stage}")
    for k, v in vars(args).items():
        if k not in ("outputs", "from_files"):
            print(f"  {k}: {v}")
    for oid, path in args.outputs.items():
        print(f"  output {oid}: {path}")

    adata, cell_ids = build_adata(getattr(args, input_id))
    labels = cluster_leiden(
        adata, args.flavor, args.partition_type, args.resolution, args.random_seed
    )

    out = args.outputs[output_id]
    write_labels(Labels(labels, cell_ids), out)
    print(f"  wrote: {out}")


if __name__ == "__main__":
    main()
