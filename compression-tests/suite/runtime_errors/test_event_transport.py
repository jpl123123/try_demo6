"""Runtime-error coverage: cross-process event transport.

Events must survive pickling (worker → engine-core), attach to outputs that
lack ``kv_connector_output``, degrade when the output is ``None`` (async
scheduling path), and round-trip through the read side.

Fidelity: L1 (skill §4.2).
"""

from __future__ import annotations

import pickle

import pytest

from kvpress_ascend.core.events import (
    KVPressEventBag,
    attach_events,
    build_compression_event,
    read_events,
)

from plugin import build_applied_event, make_group_payload


@pytest.mark.runtime_errors
class TestEventTransport:
    def _event(self):
        return build_compression_event(
            req_id="r1",
            step=3,
            press_name="SnapKV",
            core_params="ratio=0.5",
            status="applied",
            reason="prefill",
            cache_len_after=1024,
            retained_cache_len=1024,
            prefill_len=2048,
            scheduled_tokens=0,
            num_computed_tokens=2048,
            groups=[make_group_payload(0, [1, 2, 3, 4], [1, 4])],
            stats={"kept": 1024},
        )

    def test_pickle_round_trip(self):
        bag = KVPressEventBag([self._event()])
        restored = pickle.loads(pickle.dumps(bag))
        assert restored.events[0]["req_id"] == "r1"
        assert restored.events[0]["groups"][0]["block_ids_after"] == [1, 4]

    def test_attach_to_plain_output_creates_connector(self):
        output = type("Out", (), {})()
        attached = attach_events(output, [self._event()])[1]
        assert attached is True
        assert read_events(output)[0]["req_id"] == "r1"

    def test_attach_to_none_output_is_noop(self):
        output, attached = attach_events(None, [self._event()])
        assert output is None
        assert attached is False

    def test_attach_empty_events_is_noop(self):
        output = type("Out", (), {})()
        output, attached = attach_events(output, [])
        assert attached is False

    def test_in_process_fallback_attribute(self):
        class Frozen:
            def __setattr__(self, name, value):
                raise AttributeError("frozen")

        output = Frozen()
        output, attached = attach_events(output, [self._event()])
        # Both the connector path (no vllm here) and the fallback failed, so
        # it reports not attached without raising.
        assert attached is False

    def test_read_events_returns_empty_for_garbage(self):
        assert read_events(None) == []
        assert read_events(type("X", (), {})()) == []

    def test_event_bag_state_protocol(self):
        bag = KVPressEventBag([self._event()])
        state = bag.__getstate__()
        restored = KVPressEventBag.__new__(KVPressEventBag)
        restored.__setstate__(state)
        assert restored.events[0]["press"] == "SnapKV"

    def test_scheduler_output_fallback_read(self):
        out = type("Out", (), {})()
        out.kvpress_ascend_events = [self._event()]
        assert read_events(None, out)[0]["step"] == 3
