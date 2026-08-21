#!/usr/bin/env python3
"""Self-contained test runner for the compression-ascend workbench suite.

Skill guidance (vllm-ascend-debugging §2.4 / §4.7): tests ship with their OWN
runner — no pytest dependency — fully offline (L0/L1/L2 + fail-soft +
heartbeat). This runner provides a tiny pytest-compatible shim
(``raises`` / ``mark`` / ``fixture`` / ``monkeypatch`` / ``caplog``) so the
same test modules run with zero third-party test framework, while remaining
pytest-compatible when pytest IS installed.

Usage:
    python run_tests.py                 # run the whole suite
    python run_tests.py --suite runtime_errors
    python run_tests.py --suite scheduling
    python run_tests.py --level L0      # only L0-tagged modules
    python run_tests.py --list
"""

from __future__ import annotations

import importlib
import inspect
import logging
import os
import re
import sys
import traceback
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def _pkg_candidate_dirs() -> list[Path]:
    """Where the two adapter packages may live (resolution order):

    1. already importable (pip-installed into site-packages) — preferred;
    2. ``KV_ASCEND_PKG_ROOT`` — one directory containing both
       ``kvpress-ascend/`` and ``SqueezeAttention-ascend/``;
    3. ``KVPRESS_ASCEND_PKG_DIR`` / ``SQZ_ASCEND_PKG_DIR`` individually;
    4. the current working directory (run the runner from the workspace);
    5. the suite's parent (workspace sibling layout, e.g. try_6/).
    """
    candidates: list[Path] = []
    for name in ("KV_ASCEND_PKG_ROOT", "KVPRESS_ASCEND_PKG_DIR", "SQZ_ASCEND_PKG_DIR"):
        raw = os.environ.get(name)
        if raw:
            candidates.append(Path(raw))
    candidates.append(Path.cwd())
    candidates.append(ROOT.parent)
    return candidates


def _ensure_packages_importable() -> None:
    for pkg, pkg_dir in (("kvpress_ascend", "kvpress-ascend"), ("squeezeattention_ascend", "SqueezeAttention-ascend")):
        try:
            __import__(pkg)
        except ImportError:
            for candidate in _pkg_candidate_dirs():
                pkg_root = candidate / pkg_dir
                if (pkg_root / pkg).is_dir() and str(pkg_root) not in sys.path:
                    sys.path.insert(0, str(pkg_root))
                try:
                    __import__(pkg)
                    break
                except ImportError:
                    continue
            else:
                raise ImportError(
                    f"{pkg} is neither installed nor found; set KV_ASCEND_PKG_ROOT "
                    f"to the directory containing kvpress-ascend/ and "
                    f"SqueezeAttention-ascend/ (looked in: {_pkg_candidate_dirs()})"
                )


_ensure_packages_importable()

# ---------------------------------------------------------------------------
# minimal pytest shim (no pytest dependency)
# ---------------------------------------------------------------------------


class _Marker:
    def __init__(self, name: str):
        self.name = name

    def __call__(self, obj):
        marks = getattr(obj, "_shim_marks", None)
        if marks is None:
            marks = obj._shim_marks = []
        marks.append(self.name)
        return obj


class _PytestShim:
    """Tiny stand-in for the pytest surface the suite uses."""

    @staticmethod
    @contextmanager
    def raises(expected):
        try:
            yield
        except expected:
            return
        except Exception as exc:  # noqa: BLE001
            raise AssertionError(
                f"pytest.raises({expected.__name__}): got {type(exc).__name__}: {exc}"
            ) from exc
        raise AssertionError(f"pytest.raises({expected.__name__}): no exception raised")

    mark = _Marker("mark")  # replaced below with real mark objects

    @staticmethod
    def fixture(func=None, **kwargs):
        """Shim for ``@pytest.fixture`` / ``@pytest.fixture(autouse=True)``.

        Autouse fixtures are registered on their module (``_shim_autouse``)
        and run once per module by the runner with the resolved args.
        """
        if func is None:
            return lambda f: _PytestShim.fixture(f, **kwargs)
        if kwargs.get("autouse"):
            module = sys.modules.get(func.__module__)
            if module is not None:
                autouse = getattr(module, "_shim_autouse", None)
                if autouse is None:
                    autouse = module._shim_autouse = []
                autouse.append(func)
        return func

    @staticmethod
    def configure(config):
        return None


def _make_markers():
    class Mark:
        runtime_errors = _Marker("runtime_errors")
        scheduling = _Marker("scheduling")

    _PytestShim.mark = Mark()
    return Mark()


_pytest = _PytestShim()
_make_markers()


def _install_pytest_shim() -> None:
    if "pytest" in sys.modules:
        return  # real pytest present; use it
    sys.modules["pytest"] = _pytest


_install_pytest_shim()


# ---------------------------------------------------------------------------
# fixtures provided by the runner (mirrors plugin.py's fixtures)
# ---------------------------------------------------------------------------

class MonkeyPatch:
    """Minimal monkeypatch: setenv/delenv/setattr with automatic restore."""

    def __init__(self):
        self._saved = []

    def setenv(self, name, value):
        self._saved.append(("env", name, os.environ.get(name)))
        os.environ[name] = str(value)

    def setattr(self, target, name, value):
        self._saved.append(("attr", target, name, getattr(target, name, None)))
        setattr(target, name, value)

    def delenv(self, name, raising=True):
        if name not in os.environ and raising:
            raise KeyError(name)
        self._saved.append(("env", name, os.environ.get(name)))
        os.environ.pop(name, None)

    def undo(self):
        for entry in reversed(self._saved):
            if entry[0] == "env":
                _, name, value = entry
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value
            else:
                _, target, name, value = entry
                if value is None:
                    try:
                        delattr(target, name)
                    except AttributeError:
                        pass
                else:
                    setattr(target, name, value)
        self._saved = []


class Caplog:
    """Minimal caplog: captures records of the two package loggers.

    Mirrors a real logging handler: ``getMessage()`` is called on emit so
    ``record.message`` is populated (as pytest's caplog guarantees).
    """

    def __init__(self):
        self.records = []
        self.handler = logging.Handler()
        self.handler.emit = self._emit

    def _emit(self, record):
        record.message = record.getMessage()  # mirrors Formatter.format()
        self.records.append(record)

    def __enter__(self):
        for name in ("kvpress_ascend", "squeezeattention_ascend"):
            logging.getLogger(name).addHandler(self.handler)
            logging.getLogger(name).setLevel(logging.INFO)
            logging.getLogger(name).propagate = False
        return self

    def __exit__(self, *exc):
        for name in ("kvpress_ascend", "squeezeattention_ascend"):
            logging.getLogger(name).removeHandler(self.handler)
        return False


def _fixture_press_factory():
    def _make(name: str, **env):
        saved = {key: os.environ.get(key) for key in env}
        os.environ.update({key: str(value) for key, value in env.items()})
        try:
            from kvpress_ascend.presses import build_press

            return build_press(name)
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    return _make


def _fixture_fake_tables():
    from kvpress_ascend.simulate.fake_objects import FakeBlockTable

    def _make(num_reqs: int = 2, block_size: int = 16, max_blocks: int = 4096):
        return [FakeBlockTable(block_size, num_reqs, max_blocks)]

    return _make


def _fixture_faulty_block_table():
    from kvpress_ascend.simulate.fake_objects import FakeBlockTable

    class Faulty(FakeBlockTable):
        def __init__(self, mode: str, **kwargs):
            super().__init__(**kwargs)
            self.mode = mode

        def add_row(self, block_ids, row_idx):
            if self.mode == "add_row_raises":
                raise RuntimeError("simulated add_row failure")
            if self.mode == "count_missing":
                super().add_row(block_ids, row_idx)
                del self.num_blocks_per_row
                return
            return super().add_row(block_ids, row_idx)

    def _make(mode: str, block_size: int = 16, num_reqs: int = 2):
        table = Faulty(mode, block_size=block_size, max_num_reqs=num_reqs, max_blocks_per_req=128)
        if mode == "np_missing":
            table.block_table = None
        if mode == "buffer_short":
            table.block_table.np = table.block_table.np[:, :4]
        if mode == "row_prefilled":
            table.add_row(list(range(1, 9)), 0)
        return table

    return _make


def _fixture_faulty_kv_cache():
    import numpy as np
    import torch

    def _make(mode: str):
        if mode == "4d":
            return torch.randn(64, 16, 8, 32)
        if mode == "5d_nz":
            return torch.randn(64, 16, 8, 8, 4)
        if mode == "3d_flat":
            return torch.randn(64, 16, 256)
        if mode == "2d":
            return torch.randn(64, 16)
        if mode == "empty":
            return torch.zeros(0, 16, 8, 32)
        if mode == "non_tensor":
            return np.zeros((64, 16, 8, 32), dtype=np.float32)
        raise ValueError(mode)

    return _make


def _fixture_event_bus():
    from kvpress_ascend.core import events

    return events


FIXTURES = {
    "press_factory": _fixture_press_factory,
    "fake_tables": _fixture_fake_tables,
    "faulty_block_table": _fixture_faulty_block_table,
    "faulty_kv_cache": _fixture_faulty_kv_cache,
    "event_bus": _fixture_event_bus,
}


def _resolve_fixture(name: str, mp: MonkeyPatch, caplog: Caplog):
    if name == "monkeypatch":
        return mp
    if name == "caplog":
        return caplog
    if name == "capture_core_logs":
        return caplog
    if name in FIXTURES:
        return FIXTURES[name]()
    raise KeyError(f"unknown fixture {name!r}")


# ---------------------------------------------------------------------------
# discovery + execution
# ---------------------------------------------------------------------------

def _module_level(module) -> str:
    """Fidelity level declared in the module docstring (L0/L1/L2/L3)."""
    doc = inspect.getdoc(module) or ""
    match = re.search(r"\b(L[0-3])\b", doc)
    return match.group(1) if match else "L0"


def discover_suite(suite_filter: str | None = None, level_filter: str | None = None):
    real_only = os.environ.get("KV_ASCEND_TEST_REAL", "0").strip().lower() in {"1", "true", "yes", "on"}
    modules = []
    for path in sorted((ROOT / "suite").glob("**/test_*.py")):
        rel = path.relative_to(ROOT)
        if "real_machine" in str(rel) and not real_only:
            continue  # real-machine seam probe: gated by KV_ASCEND_TEST_REAL=1
        if suite_filter and suite_filter not in str(rel):
            continue
        name = ".".join(rel.with_suffix("").parts)
        module = importlib.import_module(name)
        modules.append((rel, module))
    if level_filter:
        modules = [(rel, m) for rel, m in modules if _module_level(m) == level_filter]
    return modules


def _collect_tests(module):
    tests = []
    for name, obj in sorted(vars(module).items()):
        if name.startswith("test_") and callable(obj):
            tests.append((name, obj, None))
    for name, obj in sorted(vars(module).items()):
        if inspect.isclass(obj) and name.startswith("Test"):
            for method in sorted(vars(obj)):
                if method.startswith("test_") and callable(getattr(obj, method)):
                    tests.append((f"{name}::{method}", getattr(obj, method), obj))
    return tests


def _run_module_autouse(module, mp: MonkeyPatch, caplog: Caplog) -> None:
    """Run every ``autouse=True`` fixture of the module once (idempotent)."""
    for fixture_fn in getattr(module, "_shim_autouse", []) or []:
        args = [_resolve_fixture(p, mp, caplog) for p in inspect.signature(fixture_fn).parameters]
        fixture_fn(*args)


PACKAGE_ENV_PREFIXES = ("KVPRESS_ASCEND_", "SQZ_ASCEND_")
PACKAGE_ENV_ALIASES = ("kvpress", "squeeze")


def _clear_package_env() -> None:
    """Skill §4.4b hygiene: clear every package env knob before each test so
    no knob from an earlier test can leak into the next one."""
    for key in list(os.environ):
        if key.startswith(PACKAGE_ENV_PREFIXES) or key in PACKAGE_ENV_ALIASES:
            os.environ.pop(key, None)


def run_module(rel, module, quiet=False):
    caplog = Caplog()
    passed, failed = 0, []
    with caplog:
        for test_name, test_fn, cls in _collect_tests(module):
            mp = MonkeyPatch()
            _clear_package_env()
            _run_module_autouse(module, mp, caplog)
            params = list(inspect.signature(test_fn).parameters)
            args = []
            for param in params:
                if param in ("self",):
                    continue
                args.append(_resolve_fixture(param, mp, caplog))
            try:
                if cls is None:
                    test_fn(*args)
                else:
                    test_fn(cls(), *args)
                passed += 1
            except Exception as exc:  # noqa: BLE001
                failed.append((test_name, exc))
                if not quiet:
                    print(f"  FAIL {rel}:{test_name}: {type(exc).__name__}: {exc}")
                    traceback.print_exc(limit=3)
            finally:
                mp.undo()
    return passed, failed


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    suite_filter = None
    level_filter = None
    if "--suite" in argv:
        suite_filter = argv[argv.index("--suite") + 1]
    if "--level" in argv:
        level_filter = argv[argv.index("--level") + 1]
    if "--list" in argv:
        for rel, module in discover_suite(suite_filter, level_filter):
            print(f"{rel}  [{_module_level(module)}]")
        return 0

    modules = discover_suite(suite_filter, level_filter)
    print(f"compression-ascend workbench suite: {len(modules)} modules"
          + (f" (suite={suite_filter})" if suite_filter else "")
          + (f" (level={level_filter})" if level_filter else ""))
    total_passed = total_failed = 0
    failures = []
    for rel, module in modules:
        level = _module_level(module)
        passed, failed = run_module(rel, module, quiet=True)
        total_passed += passed
        total_failed += len(failed)
        failures.extend((rel, name, exc) for name, exc in failed)
        status = "ok" if not failed else "FAIL"
        print(f"[{status}] {rel}  [{level}]  {passed} passed, {len(failed)} failed")
    print(f"\n{total_passed} passed, {total_failed} failed")
    if failures:
        for rel, name, exc in failures[:10]:
            print(f"  {rel}:{name}: {type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
