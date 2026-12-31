"""Compatibility import for the shared product implementation."""

import sys

from freefall.perception.fields import copy_observation as _impl

sys.modules[__name__] = _impl
