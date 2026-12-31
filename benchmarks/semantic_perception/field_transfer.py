"""Keep the historical transfer interface while sharing the product observer."""

from freefall.perception.fields import field_transfer as _impl

if __package__:
    from . import spoken_fields
else:
    import spoken_fields

analyze_table = _impl.analyze_table
expectation = _impl.expectation
_spoken_rows = _impl._spoken_rows


class Transfer(_impl.Transfer):
    # Existing callers replace the readers in this module for isolated replay.
    _measure = staticmethod(lambda *args, **kwargs: analyze_table(*args, **kwargs))
    _expectation = staticmethod(lambda *args, **kwargs: expectation(*args, **kwargs))
    _speech_rows = staticmethod(lambda *args, **kwargs: _spoken_rows(*args, **kwargs))

    def __init__(self, instructions, plan, log):
        super().__init__(instructions, plan, log, complete=spoken_fields.complete)
        self._extract = spoken_fields.extract


def __getattr__(name):
    return getattr(_impl, name)
