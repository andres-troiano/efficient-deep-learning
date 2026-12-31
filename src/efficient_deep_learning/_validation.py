"""Shared input validation for the analytical models."""

from __future__ import annotations

import math
from numbers import Real


def require_positive_int(name: str, value: object) -> int:
    """Return ``value`` if it is a positive integer (bools rejected)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}")
    return value


def require_positive_real(name: str, value: object) -> int | float:
    """Return ``value`` if it is a finite real number greater than zero.

    Integers are returned unchanged so exact integer byte arithmetic is preserved.
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a positive real number, got {value!r}")
    if not math.isfinite(float(value)) or float(value) <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return value  # type: ignore[return-value]


def require_nonnegative_real(name: str, value: object) -> int | float:
    """Return ``value`` if it is a finite real number greater than or equal to zero."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a nonnegative real number, got {value!r}")
    if not math.isfinite(float(value)) or float(value) < 0.0:
        raise ValueError(f"{name} must be finite and nonnegative, got {value!r}")
    return value  # type: ignore[return-value]
