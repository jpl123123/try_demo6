# SPDX-FileCopyrightText: Copyright (c) 2025 SqueezeAttention-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Simulation subpackage for SqueezeAttention-ascend."""

from squeezeattention_ascend.simulate.fake_objects import (
    FakeBlockPool,
    FakeBlockTable,
    FakeInputBatch,
    FakeKVCacheManager,
    FakeMultiGroupBlockTable,
    FakeRequest,
    FakeScheduler,
    FakeSchedulerOutput,
    FakeSingleTypeManager,
)

__all__ = [
    "FakeBlockPool",
    "FakeBlockTable",
    "FakeInputBatch",
    "FakeKVCacheManager",
    "FakeMultiGroupBlockTable",
    "FakeRequest",
    "FakeScheduler",
    "FakeSchedulerOutput",
    "FakeSingleTypeManager",
]
