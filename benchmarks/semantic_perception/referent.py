"""Adapt the local model transport to the shared tracked relation observer."""

from freefall.perception.referent import Reference, contains, cue, parse, select, terms
from freefall.perception.referent import extract_referent as _extract_referent

if __package__:
    from .local_planner import Request, _complete, loads
else:
    from local_planner import Request, _complete, loads

__all__ = ["Reference", "contains", "cue", "extract_referent", "parse", "select", "terms"]


def extract_referent(instructions):
    def complete(context, schema, prompt):
        return loads(_complete(Request("planner", context, schema, prompt), 25))

    return _extract_referent(instructions, complete)
