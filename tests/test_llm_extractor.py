import pytest

from src.llm_extractor import RobustJsonParser


def test_parser_strips_json_markdown_fence() -> None:
    assert RobustJsonParser().parse("说明\n```json\n{\"a\": {\"b\": 1}}\n```\n") == {"a": {"b": 1}}


def test_parser_finds_object_in_accidental_prose() -> None:
    assert RobustJsonParser().parse("结果如下： {\"ok\": true} 谢谢") == {"ok": True}


def test_parser_rejects_non_json() -> None:
    with pytest.raises(ValueError):
        RobustJsonParser().parse("没有结构化结果")
