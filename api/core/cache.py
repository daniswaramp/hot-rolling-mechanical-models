"""Framework-agnostic in-process caching decorators (drop-in replacement for st.cache_*)."""

from functools import lru_cache, wraps


def _make_cache(maxsize=None):
    def decorator(fn):
        cached = lru_cache(maxsize=maxsize)(fn)

        @wraps(fn)
        def wrapper(*args, **kwargs):
            # Convert unhashable kwargs if needed by falling back to direct call
            try:
                return cached(*args, **kwargs)
            except TypeError:
                return fn(*args, **kwargs)

        wrapper.clear = cached.cache_clear
        wrapper.cache_info = cached.cache_info
        return wrapper

    return decorator


def cache_resource(_func=None, *, show_spinner=False, max_entries=None, ttl=None):
    """Drop-in replacement for @st.cache_resource without Streamlit."""
    del show_spinner, ttl
    dec = _make_cache(maxsize=max_entries)
    if _func is not None:
        return dec(_func)
    return dec


def cache_data(_func=None, *, show_spinner=False, max_entries=None, ttl=None):
    """Drop-in replacement for @st.cache_data without Streamlit."""
    del show_spinner, ttl
    dec = _make_cache(maxsize=max_entries)
    if _func is not None:
        return dec(_func)
    return dec
