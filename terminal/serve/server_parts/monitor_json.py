"""Bounded JSON serialization for API monitor request/response previews.

Stops serializing once `limit + 1` characters are collected, avoiding multi-megabyte
allocations and GIL stalls on large long-context or multimodal payloads. For valid JSON
values it produces the exact same `(prefix, truncated)` tuple as
`raw = json.dumps(...); (raw[:limit], len(raw) > limit)` (values or cycles strictly past
the `limit + 1` prefix are not traversed).
"""
from __future__ import annotations

import json

MONITOR_CHARS = 262144


def _clip_for_dump(root, cap: int):
    """Iteratively copy only the prefix needed for `cap` JSON chars (zero Python recursion).

    Every Unicode codepoint encodes to at least one JSON character with `ensure_ascii=False` (plus two quotes),
    and each container opening/closing brace or non-container scalar emits at least one character. Subtracting
    only those lower bounds guarantees the encoded prefix matches the full dump up to `limit`, while handling
    str/dict/list subclasses and deep nesting without RecursionError.
    """
    budget = cap
    if budget <= 0:
        return None

    def clip_leaf(obj):
        nonlocal budget
        if budget <= 0:
            return None, False
        if isinstance(obj, str):
            need = len(obj) + 2
            if need > budget:
                cut = obj[:budget]
                budget = 0
                return cut, False
            budget -= need
            return obj, False
        if isinstance(obj, (dict, list, tuple)):
            return obj, True
        budget -= 1
        return obj, False

    val, is_container = clip_leaf(root)
    if not is_container:
        return val

    seen: set[int] = set()
    holder: list = [None]

    def push_container(obj, target, slot):
        nonlocal budget
        oid = id(obj)
        if oid in seen:
            raise ValueError("Circular reference detected")
        seen.add(oid)
        budget -= 1
        if isinstance(obj, dict):
            out: dict = {}
            target[slot] = out
            return ("dict", oid, iter(obj.items()), out)
        out_list: list = []
        target[slot] = out_list
        return ("seq", oid, iter(obj), out_list)

    stack = [push_container(val, holder, 0)]
    while stack:
        kind, oid, it, out = stack[-1]
        if budget <= 0:
            seen.remove(oid)
            stack.pop()
            continue
        if kind == "dict":
            try:
                k, v = next(it)
            except StopIteration:
                budget -= 1
                seen.remove(oid)
                stack.pop()
                continue
            if isinstance(k, str):
                need = len(k) + 2
                if need > budget:
                    n = budget
                    nk = k[:n]
                    while nk in out and n < len(k):
                        n += 1
                        nk = k[:n]
                    out[nk] = None
                    budget = 0
                    seen.remove(oid)
                    stack.pop()
                    continue
                budget -= need
                nk = k
            else:
                budget -= 1
                nk = k
            cv, c_is_cont = clip_leaf(v)
            if c_is_cont:
                stack.append(push_container(cv, out, nk))
            else:
                out[nk] = cv
        else:
            try:
                item = next(it)
            except StopIteration:
                budget -= 1
                seen.remove(oid)
                stack.pop()
                continue
            cv, c_is_cont = clip_leaf(item)
            if c_is_cont:
                idx = len(out)
                out.append(None)
                stack.append(push_container(cv, out, idx))
            else:
                out.append(cv)
    return holder[0]


def dump_bounded(obj, limit: int = MONITOR_CHARS, *, indent: int | None = 2) -> tuple[str, bool]:
    """Serialize `obj` to JSON, stopping once `limit + 1` characters are collected."""
    if limit < 0:
        limit = 0
    cap = limit + 1
    view = _clip_for_dump(obj, cap)
    chunks: list[str] = []
    size = 0
    for chunk in json.JSONEncoder(ensure_ascii=False, indent=indent).iterencode(view):
        need = cap - size
        if len(chunk) >= need:
            chunks.append(chunk[:need])
            size = cap
            break
        chunks.append(chunk)
        size += len(chunk)
    raw = "".join(chunks)
    if len(raw) > limit:
        return raw[:limit], True
    return raw, False
