"""Run one of this module's scripts under denet if it is installed, plainly otherwise:
the *-prof entrypoints. Writes <output_dir>/denet.jsonl (CPU, memory, threads, GPU)
and the script's output to module.log / module.err, replayed when it ends.

Each job gets fresh, empty compilation caches (numba, CuPy, CUDA PTX), deleted
afterwards, so it pays its compilation cost as a first run would; PROF_CACHE=warm
keeps the shared ones."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(script):
    args = sys.argv[1:]
    cmd = [sys.executable if script.endswith(".py") else "Rscript", str(ROOT / script), *args]
    os.chdir(ROOT)  # scripts read src/ relative to the module, as ob runs them
    cache = None
    if os.environ.get("PROF_CACHE") != "warm":
        cache = tempfile.mkdtemp(prefix="prof-cache.")
        os.environ.update(NUMBA_CACHE_DIR=f"{cache}/numba", CUPY_CACHE_DIR=f"{cache}/cupy",
                          CUDA_CACHE_DISABLE="1")
    try:
        try:
            import denet
        except ImportError:
            print("prof: denet not installed, running unprofiled", file=sys.stderr)
            return subprocess.call(cmd)
        out = Path(args[args.index("--output_dir") + 1])
        out.mkdir(parents=True, exist_ok=True)
        rc, _ = denet.execute_with_monitoring(
            cmd, output_file=str(out / "denet.jsonl"), stdout_file=str(out / "module.log"),
            stderr_file=str(out / "module.err"), quiet=True, enable_gpu=True, store_in_memory=False)
        print((out / "module.log").read_text(), end="")
        print((out / "module.err").read_text(), end="", file=sys.stderr)
        return rc
    finally:
        if cache:
            shutil.rmtree(cache, ignore_errors=True)
