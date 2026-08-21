"""Root conftest: makes the pytest plugin + both compression packages usable
from a plain checkout (no pip install needed).

Running:
    cd compression-tests
    /opt/anaconda3/bin/python -m pytest -m runtime_errors -q
    /opt/anaconda3/bin/python -m pytest -m scheduling -q
    /opt/anaconda3/bin/python -m pytest -q
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
_PKG_ROOTS = (_ROOT.parent / "kvpress-ascend", _ROOT.parent / "SqueezeAttention-ascend")

for _pkg_root in _PKG_ROOTS:
    if str(_pkg_root) not in sys.path:
        sys.path.insert(0, str(_pkg_root))

# Load the plugin (installed entry point would do the same): pytest_plugins
# registers plugin.py's pytest_configure (markers) and its fixtures.
pytest_plugins = ["plugin"]

from plugin import (  # noqa: E402, F401
    build_applied_event,
    event_bus,
    fake_blocks,
    faulty_block_table,
    faulty_kv_cache,
    fake_tables,
    make_group_payload,
    press_factory,
)
