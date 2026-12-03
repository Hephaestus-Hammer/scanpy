"""Phase boundary helper around obkit.logger; obkit is optional.

Copied from the rapids-singlecell module to keep wire format identical.
TODO: promote to obkit so both modules can `from obkit.logger import phase`.

With obkit installed, `init_logger(dir)` opens <dir>/obkit-events.jsonl and each
`phase` writes a start and an end record. Without it, both are no-ops and the
module runs the same, unlogged.

Usage:

    from phases import init_logger, phase

    init_logger(output_dir)
    with phase("load") as attrs:
        adata = load(...)
        attrs["n_cells"] = adata.n_obs
"""

import contextlib
from contextlib import contextmanager

try:
    from obkit.logger import emit, init_logger
except ImportError:  # obkit not installed: phases are not logged
    emit = None

    def init_logger(path):
        pass

__all__ = ["init_logger", "phase"]


def phase(name):
    if emit is None:
        return contextlib.nullcontext({})
    return _phase(name)


@contextmanager
def _phase(name):
    attrs = {}
    emit(name, "start")
    try:
        yield attrs
    finally:
        emit(name, "end", attrs=attrs or None)
