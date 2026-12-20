"""Module references for decorated strategies and indicators."""

from typing import Any
lazy import sys
lazy from collections.abc import Callable


def find_decorated_ref(
    fn: Callable[..., Any], matches: Callable[[Any], bool]
) -> tuple[str, str] | None:
    """Return a pickle reference only if the loaded module still exposes the wrapper."""
    mod_name = getattr(fn, "__module__", None)
    qualname = getattr(fn, "__qualname__", None)
    if (
        not isinstance(mod_name, str)
        or not mod_name
        or not isinstance(qualname, str)
        or not qualname
        or "<locals>" in qualname
    ):
        return None
    obj: Any = sys.modules.get(mod_name)
    if obj is None:
        return None
    for part in qualname.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            return None
    if matches(obj):
        return (mod_name, qualname)
    return None
