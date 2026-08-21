# SPDX-FileCopyrightText: Copyright (c) 2025 kvpress-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Allow ``python -m kvpress_ascend.simulate``."""

import sys

from kvpress_ascend.simulate.debug_runner import main

if __name__ == "__main__":
    sys.exit(main())
