"""Run one of this module's scripts under denet: the `*-prof` entrypoints.

    prof-pca.py --output_dir DIR [pca.py's own arguments]   ==   pca.py ... under denet

The script runs unchanged, as a child process, with every argument passed on. Writes
next to its outputs:

    <output_dir>/denet.jsonl   denet's samples (CPU, memory, threads, GPU) of the script
                               and its children, from its first instruction
    <output_dir>/module.log    the script's stdout and stderr, also passed through live

Both optional at run time:
- denet not installed: the script runs plainly, with a warning; no trace, no module.log.
- obkit (phase records, obkit-events.jsonl) is the script's own business: see phases.py.

Compilation caches start cold: each job gets fresh, empty caches for code compiled at
run time (numba via NUMBA_CACHE_DIR, CuPy kernels via CUPY_CACHE_DIR, the CUDA driver's
PTX cache via CUDA_CACHE_DISABLE), deleted afterwards, so each job pays its compilation
cost as a first-time user would. PROF_CACHE=warm keeps the usual shared caches.

Why not `pca-prof: denet pca.py`: ob reads an entrypoint as a file path, not a command,
and runs that one as `python3 denet pca.py`.
"""

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent.parent
INTERPRETERS = {".py": [sys.executable], ".R": ["Rscript"]}


def _output_dir(argv):
    for i, a in enumerate(argv):
        if a == "--output_dir" and i + 1 < len(argv):
            return Path(argv[i + 1])
        if a.startswith("--output_dir="):
            return Path(a.split("=", 1)[1])
    return Path(".")


def _cold_caches():
    """Fresh compilation caches in a temp dir; returns it (None with PROF_CACHE=warm)."""
    if os.environ.get("PROF_CACHE", "cold") == "warm":
        print("prof: compilation caches warm (shared)", file=sys.stderr)
        return None
    jit = Path(tempfile.mkdtemp(prefix="prof-jit."))
    os.environ.update(NUMBA_CACHE_DIR=str(jit / "numba"), CUPY_CACHE_DIR=str(jit / "cupy"),
                      CUDA_CACHE_DISABLE="1")
    print(f"prof: compilation caches cold ({jit}, removed after the job)", file=sys.stderr)
    return jit


def _exit_code(rc):
    return 128 - rc if rc < 0 else rc  # killed by signal N: 128 + N, as a shell reports it


def run(script, argv=None):
    """Run `script` (relative to the module root) with `argv` (default: this process's
    arguments) under denet if it is installed. Returns the script's exit code."""
    argv = sys.argv[1:] if argv is None else argv
    path = MODULE_DIR / script
    cmd = [*INTERPRETERS.get(path.suffix, [sys.executable]), str(path), *argv]
    jit = _cold_caches()
    try:
        try:
            from denet import ProcessMonitor
        except ImportError:
            print("prof: denet not installed, running unprofiled", file=sys.stderr)
            return _exit_code(subprocess.call(cmd, cwd=MODULE_DIR))
        out = _output_dir(argv)
        out.mkdir(parents=True, exist_ok=True)
        return _monitored(cmd, out, ProcessMonitor)
    finally:
        if jit is not None:
            shutil.rmtree(jit, ignore_errors=True)


def _monitored(cmd, out, ProcessMonitor):
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}  # prints and tracebacks in order in module.log
    proc = subprocess.Popen(cmd, cwd=MODULE_DIR, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, errors="replace")
    # Paused while denet attaches, so the trace starts at the script's first instruction.
    os.kill(proc.pid, signal.SIGSTOP)
    try:
        monitor = ProcessMonitor.from_pid(proc.pid, 100, 1000, output_file=str(out / "denet.jsonl"),
                                          output_format="jsonl", store_in_memory=False, quiet=True,
                                          include_children=True, enable_gpu=True)
    finally:
        os.kill(proc.pid, signal.SIGCONT)
    sampler = threading.Thread(target=monitor.run, daemon=True)  # returns when the script exits
    sampler.start()

    def forward(signum, frame):  # Snakemake stopping the job stops the script too
        proc.send_signal(signum)

    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, forward)

    with open(out / "module.log", "w") as log:
        for line in proc.stdout:
            log.write(line)
            sys.stdout.write(line)
    rc = proc.wait()
    sampler.join(timeout=5)
    sys.stdout.flush()
    return _exit_code(rc)
