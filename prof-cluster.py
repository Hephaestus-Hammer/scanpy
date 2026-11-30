#!/usr/bin/env python3
"""Entrypoint cluster-prof: cluster.py under denet (<output_dir>/denet.jsonl), see src/prof.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from prof import run  # noqa: E402

sys.exit(run("cluster.py"))
