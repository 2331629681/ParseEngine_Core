"""Strict local Ollama extraction chain with a physical JSON fallback."""

from __future__ import annotations

import json
import re
from typing import Any, ClassVar

from langchain_core.output_parsers import BaseOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama


SYSTEM_PROMPT = """你是一个无状态、只读的数据提取 API，不是聊天助手。
只从 USER_TEXT 原文复制明确出现的事实，禁止推理、补全、纠错、医学建议或编造。
必须返回一个且仅一个合法 JSON 对象，不要 Markdown、解释、前后缀或注释。
固定输出字段：
{
  "patient": {"name": null, "age": null, "gender": null},
  "chief_complaint": null,
  "history": {"present_illness": null, "past_history": null, "allergies": null},
  "fever": {"present": null, "onset": null, "maximum_temperature": null},
  "medications": [],
  "examinations": [],
  "diagnoses": []
}
没有明确数据的字段必须保持 null；数组没有明确数据时必须为 []。
数值、日期和原文单位按原文保留。不要把否认内容改成阳性。"""


class RobustJsonParser(BaseOutputParser[dict[str, Any]]):
    """Parse JSON despite accidental fences/prefix text from a local model."""

    code_block_pattern: ClassVar[re.Pattern[str]] = re.compile(r"```(?:json|JSON)?\s*(.*?)\s*```", re.DOTALL)

    def parse(self, text: str) -> dict[str, Any]:
        if not isinstance(text, str):
            text = getattr(text, "content", str(text))
        candidates = self.code_block_pattern.findall(text) or [text.strip()]
        for candidate in candidates:
            try:
                value = json.loads(candidate.strip())
                if isinstance(value, dict):
                    return value
            except json.JSONDecodeError:
                pass
            # raw_decode tolerates harmless prose before/after the object.
            for index, char in enumerate(candidate):
                if char != "{":
                    continue
                try:
                    value, _ = json.JSONDecoder().raw_decode(candidate[index:])
                    if isinstance(value, dict):
                        return value
                except json.JSONDecodeError:
                    continue
        raise ValueError("模型输出中未找到合法 JSON 对象")

    def get_format_instructions(self) -> str:
        return "只输出合法 JSON 对象，不输出 Markdown 或解释文字。"


def create_extraction_chain(model_name: str):
    """Create Prompt -> local ChatOllama -> robust parser runnable chain."""
    if not model_name or not model_name.strip():
        raise ValueError("model_name 不能为空")
    prompt = ChatPromptTemplate.from_messages(
        [("system", SYSTEM_PROMPT), ("human", "USER_TEXT:\n{text}")]
    )
    llm = ChatOllama(model=model_name, temperature=0.0, format="json")
    return prompt | llm | RobustJsonParser()
