"""Compatibility import for the shared product implementation."""

import sys

from freefall.perception.fields import field_unchanged as _impl

sys.modules[__name__] = _impl
