"""src/prof.py, the *-prof entrypoints: the script runs unchanged with its arguments and exit
code; under denet when it is installed (denet.jsonl + module.log), plainly when it is not;
compilation caches cold unless PROF_CACHE=warm."""

import importlib.util
import json
import sys

import pytest

import prof

SCRIPT = """
import os, sys
print("args", sys.argv[1:])
print("numba cache", os.environ.get("NUMBA_CACHE_DIR"))
sys.exit(int(os.environ.get("EXIT", "0")))
"""


@pytest.fixture
def script(tmp_path):
    s = tmp_path / "s.py"
    s.write_text(SCRIPT)
    return s


@pytest.fixture
def no_denet(monkeypatch):
    monkeypatch.setitem(sys.modules, "denet", None)  # `import denet` raises ImportError


def test_without_denet_runs_plainly(tmp_path, script, no_denet, monkeypatch, capfd):
    monkeypatch.setenv("EXIT", "3")
    out = tmp_path / "out"
    assert prof.run(str(script), ["--output_dir", str(out), "--k", "5"]) == 3
    o = capfd.readouterr()
    assert "args ['--output_dir', '" in o.out and "'--k', '5']" in o.out
    assert "denet not installed" in o.err
    assert not (out / "denet.jsonl").exists()


def test_caches_cold_by_default_and_removed(tmp_path, script, no_denet, capfd):
    prof.run(str(script), ["--output_dir", str(tmp_path)])
    line = next(x for x in capfd.readouterr().out.splitlines() if x.startswith("numba cache"))
    cache = line.split(" ", 2)[2]
    assert "prof-jit." in cache
    assert not (tmp_path.parent / cache).exists() and not __import__("os").path.exists(cache)


def test_caches_warm_on_request(tmp_path, script, no_denet, monkeypatch, capfd):
    monkeypatch.setenv("PROF_CACHE", "warm")
    monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
    prof.run(str(script), ["--output_dir", str(tmp_path)])
    assert "numba cache None" in capfd.readouterr().out


@pytest.mark.skipif(importlib.util.find_spec("denet") is None, reason="denet not installed")
def test_with_denet_traces_and_logs(tmp_path, script, monkeypatch, capfd):
    monkeypatch.setenv("EXIT", "3")
    out = tmp_path / "out"
    assert prof.run(str(script), [f"--output_dir={out}"]) == 3
    assert "args" in capfd.readouterr().out          # passed through live
    assert "args" in (out / "module.log").read_text()
    kinds = [json.loads(line)["kind"] for line in (out / "denet.jsonl").read_text().splitlines()]
    assert "exit" in kinds
