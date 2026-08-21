# SPDX-FileCopyrightText: Copyright (c) 2025 SqueezeAttention-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Allow ``python -m squeezeattention_ascend.simulate``."""

import sys

from squeezeattention_ascend.simulate.debug_runner import main

if __name__ == "__main__":
    sys.exit(main())
