"""src/prof.py, the *-prof entrypoints: the script runs with its arguments and exit code;
under denet when it is installed (denet.jsonl, module.log), plainly when it is not;
compilation caches cold unless PROF_CACHE=warm."""

import importlib.util
import json
import os
import sys

from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import prof  # noqa: E402

SCRIPT = """
import os, sys
print("args", sys.argv[1:])
print("numba cache", os.environ.get("NUMBA_CACHE_DIR"))
sys.exit(int(os.environ.get("EXIT", "0")))
"""


@pytest.fixture
def script(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # run() changes directory; this restores it
    for v in ("NUMBA_CACHE_DIR", "CUPY_CACHE_DIR", "CUDA_CACHE_DISABLE", "PROF_CACHE"):
        monkeypatch.delenv(v, raising=False)  # and these are restored too
    s = tmp_path / "s.py"
    s.write_text(SCRIPT)
    return s


def _run(monkeypatch, script, *args):
    monkeypatch.setattr(sys, "argv", ["prof-s.py", *map(str, args)])
    return prof.run(str(script))


@pytest.fixture
def no_denet(monkeypatch):
    monkeypatch.setitem(sys.modules, "denet", None)  # `import denet` raises ImportError


def test_without_denet_runs_plainly(tmp_path, script, no_denet, monkeypatch, capfd):
    monkeypatch.setenv("EXIT", "3")
    assert _run(monkeypatch, script, "--output_dir", tmp_path / "out", "--k", "5") == 3
    o = capfd.readouterr()
    assert "'--k', '5']" in o.out and "denet not installed" in o.err
    assert not (tmp_path / "out" / "denet.jsonl").exists()


def test_caches_cold_by_default_and_removed(tmp_path, script, no_denet, monkeypatch, capfd):
    _run(monkeypatch, script, "--output_dir", tmp_path)
    cache = next(x for x in capfd.readouterr().out.splitlines() if x.startswith("numba cache")).split(" ", 2)[2]
    assert "prof-cache." in cache and not os.path.exists(cache)


def test_caches_warm_on_request(tmp_path, script, no_denet, monkeypatch, capfd):
    monkeypatch.setenv("PROF_CACHE", "warm")
    _run(monkeypatch, script, "--output_dir", tmp_path)
    assert "numba cache None" in capfd.readouterr().out


@pytest.mark.skipif(importlib.util.find_spec("denet") is None, reason="denet not installed")
def test_with_denet_traces_and_logs(tmp_path, script, monkeypatch, capfd):
    monkeypatch.setenv("EXIT", "3")
    out = tmp_path / "out"
    assert _run(monkeypatch, script, "--output_dir", out) == 3
    assert "args" in capfd.readouterr().out          # replayed when the script ends
    assert "args" in (out / "module.log").read_text()
    kinds = {json.loads(line).get("kind") for line in (out / "denet.jsonl").read_text().splitlines()}
    assert "tree" in kinds                            # samples of the script's process tree
