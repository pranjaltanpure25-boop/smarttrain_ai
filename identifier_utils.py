"""Stable helpers for mixed-type identifiers used in transit datasets."""
from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd


def identifier_key(value: Any) -> tuple[str, str, str]:
    if isinstance(value, np.generic):
        value = value.item()
    value_type = type(value)
    return value_type.__module__, value_type.__qualname__, repr(value)


def identifier_options(values: Iterable[Any]) -> list[Any]:
    series = pd.Series(list(values), dtype=object).dropna()
    unique_by_key = {}
    for value in series.tolist():
        unique_by_key.setdefault(identifier_key(value), value)
    return [unique_by_key[key] for key in sorted(unique_by_key)]


def identifier_codes(values: Iterable[Any]) -> dict[tuple[str, str, str], int]:
    return {
        identifier_key(value): index
        for index, value in enumerate(identifier_options(values))
    }


def identifier_mapping(values: Iterable[Any], codes: Iterable[Any] | None = None):
    values = list(values)
    if codes is None:
        return identifier_codes(values)
    mapping = {}
    for value, code in zip(values, codes):
        if pd.isna(value) or pd.isna(code):
            continue
        mapping[identifier_key(value)] = int(code)
    return mapping
