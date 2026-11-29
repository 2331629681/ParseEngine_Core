import pytest

from src.chunker import AdvancedChunker, HeuristicChunker


def test_chunker_uses_anchors_and_hard_limit() -> None:
    text = "患者男性，病史：" + "无特殊。" * 80 + "发热时间：昨晚。"
    chunks = HeuristicChunker(max_chars=300).split(text)
    assert chunks
    assert all(0 < len(chunk) <= 300 for chunk in chunks)
    assert any("发热时间" in chunk for chunk in chunks)


def test_chunker_empty_input() -> None:
    assert HeuristicChunker().split("  \n") == []


def test_sliding_windows_have_exact_overlap() -> None:
    text = "患者：" + "无胸痛无呼吸困难但是持续发热，" * 30
    chunks = AdvancedChunker(max_chars=100, overlap=40).split(text)
    assert len(chunks) > 1
    for previous, current in zip(chunks, chunks[1:]):
        assert previous[-40:] == current[:40]


def test_negation_list_is_not_cut_at_comma() -> None:
    text = "患者否认高血压，糖尿病以及药物过敏史，同时否认冠心病和肾病，之后出现持续发热。"
    chunks = AdvancedChunker(max_chars=60, overlap=30).split(text)
    assert all("否认高血压，" not in chunk or "糖尿病" in chunk for chunk in chunks)


def test_invalid_overlap_is_rejected() -> None:
    with pytest.raises(ValueError):
        AdvancedChunker(overlap=20)
