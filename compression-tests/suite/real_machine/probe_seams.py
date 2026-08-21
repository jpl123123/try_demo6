"""Real-machine seam probe — the workbench hook for the NPU deployment.

Skill §2.4 / §4.8: offline tests validate the patch seams against fakes; on
the real vllm-ascend installation this probe verifies the ACTUAL seam map
(classes, methods, fields the monkeypatches depend on) and reports pass/skip
per seam. Gated by ``KV_ASCEND_TEST_REAL=1`` so the offline suite never
touches it; the runner skips this directory otherwise.

Fidelity: L3 (full-stack seam verification against the installed vllm /
vllm-ascend). Requires the real environment: python with vllm 0.23.0 and
vllm_ascend installed (the NPU machine, or a CUDA-free install with the
packages present).
"""

from __future__ import annotations

import os

import pytest

REAL = os.environ.get("KV_ASCEND_TEST_REAL", "0").strip().lower() in {"1", "true", "yes", "on"}

pytestmark = pytest.mark.skipif(not REAL, reason="real-machine probe: set KV_ASCEND_TEST_REAL=1")


def _seam(module_name, attr, predicate=None):
    """Import one seam and return (ok, detail)."""
    try:
        module = __import__(module_name, fromlist=[attr])
        obj = getattr(module, attr)
        if predicate is not None and not predicate(obj):
            return False, f"{module_name}.{attr} exists but predicate failed"
        return True, f"{module_name}.{attr}"
    except Exception as exc:  # noqa: BLE001
        return False, f"{module_name}.{attr}: {type(exc).__name__}: {exc}"


SEAMS = [
    # vllm-ascend worker side
    ("vllm_ascend.worker.worker", "NPUWorker"),
    ("vllm_ascend.worker.model_runner_v1", "NPUModelRunner"),
    ("vllm_ascend.worker.npu_input_batch", "NPUInputBatch"),
    ("vllm_ascend.worker.block_table", "MultiGroupBlockTable"),
    ("vllm_ascend.worker.block_table", "BlockTable"),
    # vllm V1 scheduler / kv cache side
    ("vllm.v1.core.sched.scheduler", "Scheduler"),
    ("vllm.v1.outputs", "ModelRunnerOutput"),
    ("vllm.v1.outputs", "KVConnectorOutput"),
]


@pytest.mark.scheduling
class TestRealSeamProbe:
    def test_all_patch_seams_exist(self):
        failures = []
        for module_name, attr in SEAMS:
            ok, detail = _seam(module_name, attr)
            if not ok:
                failures.append(detail)
        assert not failures, "missing seams:\n" + "\n".join(failures)

    def test_worker_class_has_patched_methods(self):
        from vllm_ascend.worker.worker import NPUWorker

        for method in ("init_device", "execute_model"):
            assert callable(getattr(NPUWorker, method, None)), f"NPUWorker.{method} missing"

    def test_block_table_fields(self):
        """The worker rewrite path reads exactly these fields (L1 contract)."""
        from vllm_ascend.worker.block_table import BlockTable

        for field in ("block_table", "num_blocks_per_row", "block_size"):
            assert hasattr(BlockTable, field), f"BlockTable.{field} missing"
        # instance-level np buffer is created in __init__; the class surface
        # plus a probe of the attribute contract is the L1 guarantee.
        assert callable(getattr(BlockTable, "add_row", None))
        assert callable(getattr(BlockTable, "commit_block_table", None))

    def test_scheduler_kv_cache_manager_surface(self):
        """The scheduler reclaim path reads manager/block_pool fields."""
        from vllm.v1.core.sched.scheduler import Scheduler

        assert hasattr(Scheduler, "update_from_output")
        assert hasattr(Scheduler, "schedule")

    def test_model_runner_output_kv_connector(self):
        """The cross-process event field used by the worker->scheduler path."""
        from vllm.v1.outputs import KVConnectorOutput

        assert hasattr(KVConnectorOutput, "kv_cache_events")

    def test_installed_packages_resolve(self):
        """The two adapters must import in the real environment."""
        import kvpress_ascend
        import squeezeattention_ascend

        assert kvpress_ascend.__version__
        assert squeezeattention_ascend.__version__

    def test_vllm_version_is_023(self):
        import vllm

        major, minor = vllm.__version__.split(".")[:2]
        assert (int(major), int(minor)) == (0, 23), f"vllm {vllm.__version__} != 0.23.x"
