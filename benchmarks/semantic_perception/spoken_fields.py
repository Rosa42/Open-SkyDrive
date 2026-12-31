"""Supply the local planner to the shared spoken-field validator."""

from freefall.perception.fields import spoken_fields as _impl

if __package__:
    from . import local_planner
else:
    import local_planner


def complete(context, schema, prompt):
    request = local_planner.Request("planner", context, schema, prompt)
    return local_planner.loads(local_planner._complete(request, 25))


def extract(instructions, utterance, row_labels, column_labels):
    return _impl.extract(instructions, utterance, row_labels, column_labels, complete=complete)


def __getattr__(name):
    return getattr(_impl, name)
