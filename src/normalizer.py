"""Lightweight, field-scoped semantic normalization for merged JSON."""

from __future__ import annotations

import copy
import json
from typing import Any


NORMALIZATION_SYSTEM_PROMPT = """你是医学术语对齐 API，只处理传入的一个术语数组。
你只能做同义词合并和术语归一化，不能添加数组中没有依据的新实体，不能解释或总结。
当一个术语包含另一个术语时，保留最具体、描述最详尽的术语，删除宽泛的上位概念。
例如：保留“原发性高血压3级”而删除“高血压”；将“布洛芬”和“芬必得”统一为“布洛芬”。
必须返回且仅返回合法 JSON 对象，格式严格为 {"normalized_list": ["术语1", "术语2"]}。
normalized_list 必须是字符串数组，保持首次出现顺序；不确定时保留原术语，不要编造。"""


class LlmNormalizer:
    """Normalize only medication/diagnosis lists with a local Ollama call."""

    TARGET_FIELDS = ("medications", "diagnoses")

    def __init__(self, model_name: str = "qwen2.5:7b", chain: Any | None = None) -> None:
        if chain is not None:
            self._chain = chain
        else:
            # Lazy imports keep deterministic conflict handling testable even
            # in environments where the optional model dependencies are not
            # installed yet.
            from langchain_core.prompts import ChatPromptTemplate
            from langchain_ollama import ChatOllama

            from .llm_extractor import RobustJsonParser

            prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", NORMALIZATION_SYSTEM_PROMPT),
                    ("human", "术语数组（JSON）：\n{items}"),
                ]
            )
            llm = ChatOllama(model=model_name, temperature=0.0, format="json")
            self._chain = prompt | llm | RobustJsonParser()

    def normalize(self, merged_json: dict[str, Any]) -> dict[str, Any]:
        """Return a copied, conflict-safe and selectively normalized object."""
        result = copy.deepcopy(merged_json) if isinstance(merged_json, dict) else {}
        warnings: list[str] = []
        self._resolve_scalar_conflicts(result, warnings)
        for field in self.TARGET_FIELDS:
            values = result.get(field)
            if not isinstance(values, list):
                continue
            values = self._clean_list(values)
            if len(values) > 1:
                result[field] = self._normalize_list(field, values)
            else:
                result[field] = values
        if warnings:
            existing = result.get("__warnings__")
            result["__warnings__"] = self._clean_list(
                (existing if isinstance(existing, list) else []) + warnings
            )
        return result

    def _normalize_list(self, field: str, values: list[Any]) -> list[Any]:
        """Send only one target list; retain the input on any unsafe response."""
        try:
            response = self._chain.invoke({"items": json.dumps(values, ensure_ascii=False)})
            if not isinstance(response, dict):
                return values
            normalized = response.get("normalized_list")
            if not isinstance(normalized, list) or not all(isinstance(item, str) for item in normalized):
                return values
            cleaned = self._clean_list(normalized)
            return cleaned if cleaned else values
        except Exception:
            return values

    def _resolve_scalar_conflicts(self, value: Any, warnings: list[str], path: str = "") -> None:
        """Resolve merger-produced scalar conflict lists without LLM guessing."""
        if isinstance(value, dict):
            for key in list(value):
                child_path = f"{path}.{key}" if path else key
                child = value[key]
                if key in self.TARGET_FIELDS:
                    continue
                if isinstance(child, list) and self._is_scalar_list(child):
                    if self._has_boolean_conflict(child):
                        value[key] = None
                        warnings.append(f"{child_path}: boolean conflict reset to null")
                    elif len(child) > 1:
                        value[key] = self._first_valid(child)
                else:
                    self._resolve_scalar_conflicts(child, warnings, child_path)
        elif isinstance(value, list):
            for item in value:
                self._resolve_scalar_conflicts(item, warnings, path)

    @staticmethod
    def _is_scalar_list(value: list[Any]) -> bool:
        return all(item is None or not isinstance(item, (dict, list)) for item in value)

    @staticmethod
    def _has_boolean_conflict(value: list[Any]) -> bool:
        booleans = {item for item in value if isinstance(item, bool)}
        return booleans == {True, False}

    @staticmethod
    def _first_valid(value: list[Any]) -> Any:
        return next((item for item in value if item is not None and item != ""), None)

    @staticmethod
    def _clean_list(value: list[Any]) -> list[Any]:
        cleaned: list[Any] = []
        for item in value:
            item = item.strip() if isinstance(item, str) else item
            if item is not None and item != "" and item not in cleaned:
                cleaned.append(item)
        return cleaned