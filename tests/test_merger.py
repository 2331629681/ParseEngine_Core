from src.merger import DeterministicMerger


def test_merger_preserves_scalar_conflict_and_max_temperature() -> None:
    result = DeterministicMerger().merge([
        {"fever": {"present": True, "maximum_temperature": 39.1}},
        {"fever": {"present": False, "maximum_temperature": 39.5}},
    ])
    assert result["fever"]["present"] == [True, False]
    assert result["fever"]["maximum_temperature"] == 39.5


def test_merger_deduplicates_trimmed_lists_in_order_and_handles_null() -> None:
    result = DeterministicMerger().merge([
        {"medications": [" 对乙酰氨基酚 ", "氨氯地平"], "diagnoses": None},
        {"medications": ["对乙酰氨基酚", "  ", "阿莫西林"]},
    ])
    assert result["medications"] == ["对乙酰氨基酚", "氨氯地平", "阿莫西林"]
    assert result["diagnoses"] is None


def test_merger_empty_input() -> None:
    assert DeterministicMerger().merge([]) == {}