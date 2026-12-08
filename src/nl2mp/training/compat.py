"""Compatibility helpers for the ``transformers`` versions in the wild.

The model-loading call changed its keyword argument across the versions of
``transformers``:

* 4.x accepts ``torch_dtype=``, and ``dtype=`` only from 4.56 onwards.
* 5.x removed ``torch_dtype=`` from the public signature and accepts only
  ``dtype=``.

A project that has to run on the training box and on a laptop has to work
with both.  Rather than sprinkling ``try``/``except`` around every call
site, everything goes through :func:`from_pretrained_causal_lm` and
:func:`load_causal_lm` here, and the version is detected once.
"""

from __future__ import annotations

import inspect
from typing import Any, Optional

__all__ = [
    "DTYPE_KEYWORD",
    "from_pretrained_causal_lm",
    "load_causal_lm",
]

#: The keyword that this installation of ``transformers`` expects.
DTYPE_KEYWORD: Optional[str] = None


def _dtype_keyword() -> str:
    """Return the keyword that this version of ``transformers`` expects.

    The signature is inspected once and the answer is cached, because
    ``AutoModelForCausalLM.from_pretrained`` is a classmethod that forwards
    its arguments and the real work happens far away from the call site.
    """
    global DTYPE_KEYWORD
    if DTYPE_KEYWORD is not None:
        return DTYPE_KEYWORD

    try:
        from transformers import AutoModelForCausalLM
    except ImportError:  # pragma: no cover - transformers is a hard dependency
        DTYPE_KEYWORD = "dtype"
        return DTYPE_KEYWORD

    try:
        params = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
    except (TypeError, ValueError):  # pragma: no cover - defensive
        params = {}

    # 5.x and later: only "dtype".
    if "dtype" in params:
        DTYPE_KEYWORD = "dtype"
    elif "torch_dtype" in params:
        DTYPE_KEYWORD = "torch_dtype"
    else:
        # The signature is hidden behind **kwargs.  Try the modern name
        # first and fall back to the old one.
        DTYPE_KEYWORD = "dtype"
    return DTYPE_KEYWORD


def from_pretrained_causal_lm(path: str, *, dtype: Any = None, **kwargs: Any) -> Any:
    """Load a causal language model, whatever the ``transformers`` version.

    Parameters
    ----------
    path:
        The directory or the hub identifier to load from.
    dtype:
        The torch dtype to load the weights in.  ``None`` leaves the
        decision to ``transformers``.
    **kwargs:
        Passed straight through to ``from_pretrained``.
    """
    from transformers import AutoModelForCausalLM

    if dtype is not None:
        key = _dtype_keyword()
        try:
            return AutoModelForCausalLM.from_pretrained(path, **{key: dtype}, **kwargs)
        except TypeError:
            # The signature lied (or the version has both names).  Try the
            # other spelling before giving up.
            other = "torch_dtype" if key == "dtype" else "dtype"
            try:
                return AutoModelForCausalLM.from_pretrained(
                    path, **{other: dtype}, **kwargs
                )
            except TypeError:
                # Neither name is accepted: load it without a dtype and
                # cast afterwards.
                model = AutoModelForCausalLM.from_pretrained(path, **kwargs)
                try:
                    model = model.to(dtype)
                except (TypeError, ValueError):  # pragma: no cover - defensive
                    pass
                return model
    return AutoModelForCausalLM.from_pretrained(path, **kwargs)


def load_causal_lm(path: str, *, dtype: Any = None, **kwargs: Any) -> Any:
    """An alias of :func:`from_pretrained_causal_lm` for readability."""
    return from_pretrained_causal_lm(path, dtype=dtype, **kwargs)
