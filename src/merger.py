"""Second-order deterministic JSON merger; no LLM reasoning involved."""

from __future__ import annotations

import numbers
from typing import Any


class DeterministicMerger:
    """Merge chunk JSON while preserving conflicts and insertion order."""

    def merge(self, results: list[dict[str, Any]]) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        for result in results or []:
            if isinstance(result, dict):
                self._merge_mapping(merged, result)
        return merged

    def _merge_mapping(self, target: dict[str, Any], source: dict[str, Any]) -> None:
        for key, incoming in source.items():
            if key not in target:
                target[key] = self._copy_value(incoming)
            else:
                target[key] = self._merge_value(target[key], incoming)

    def _merge_value(self, current: Any, incoming: Any) -> Any:
        if incoming is None:
            return current
        if current is None:
            return self._copy_value(incoming)
        if isinstance(current, dict) and isinstance(incoming, dict):
            self._merge_mapping(current, incoming)
            return current
        if isinstance(current, list) or isinstance(incoming, list):
            return self._merge_lists(current, incoming)
        if self._is_number(current) and self._is_number(incoming):
            return max(current, incoming)
        if current == incoming:
            return current
        values = current if isinstance(current, list) else [current]
        return self._append_unique(values, incoming)

    def _merge_lists(self, current: Any, incoming: Any) -> list[Any]:
        initial = list(current) if isinstance(current, list) else [current]
        values: list[Any] = []
        for item in initial:
            self._append_unique(values, item)
        for item in (incoming if isinstance(incoming, list) else [incoming]):
            if item is not None:
                self._append_unique(values, item)
        return values

    @staticmethod
    def _append_unique(values: list[Any], item: Any) -> list[Any]:
        normalized = item.strip() if isinstance(item, str) else item
        if isinstance(normalized, str) and not normalized:
            return values
        if not any(existing == normalized for existing in values):
            values.append(normalized)
        return values

    @staticmethod
    def _is_number(value: Any) -> bool:
        return isinstance(value, numbers.Real) and not isinstance(value, bool)

    @staticmethod
    def _copy_value(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: DeterministicMerger._copy_value(item) for key, item in value.items()}
        if isinstance(value, list):
            return [DeterministicMerger._copy_value(item) for item in value]
        return value