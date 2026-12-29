"""Decode model JSON without silently resolving duplicate members."""

import json


def loads(content):
    def members(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON member")
            result[key] = value
        return result

    try:
        return json.loads(content, object_pairs_hook=members)
    except RecursionError as exc:
        raise ValueError("model JSON is too deeply nested") from exc
