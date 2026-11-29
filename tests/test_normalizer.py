from src.normalizer import LlmNormalizer


class FakeChain:
    def __init__(self, normalized_list):
        self.normalized_list = normalized_list
        self.calls = []

    def invoke(self, payload):
        self.calls.append(payload)
        return {"normalized_list": self.normalized_list}


def test_normalizer_only_sends_target_lists_and_writes_back() -> None:
    chain = FakeChain(["原发性高血压3级", "布洛芬"])
    source = {
        "patient": {"name": "张某"},
        "medications": ["芬必得", "布洛芬"],
        "diagnoses": ["高血压", "原发性高血压3级"],
        "fever": {"maximum_temperature": 39.5},
    }
    result = LlmNormalizer(chain=chain).normalize(source)
    assert len(chain.calls) == 2
    assert set(chain.calls[0]) == {"items"}
    assert set(chain.calls[1]) == {"items"}
    assert result["medications"] == ["原发性高血压3级", "布洛芬"]
    assert result["diagnoses"] == ["原发性高血压3级", "布洛芬"]
    assert result["patient"] == {"name": "张某"}


def test_boolean_conflict_is_null_with_warning_and_string_keeps_first() -> None:
    chain = FakeChain(["药物A", "药物B"])
    source = {
        "fever": {"present": [True, False]},
        "history": {"past_history": ["高血压", "高血压病史"]},
        "medications": ["药物A", "药物B"],
    }
    result = LlmNormalizer(chain=chain).normalize(source)
    assert result["fever"]["present"] is None
    assert result["history"]["past_history"] == "高血压"
    assert any("fever.present" in warning for warning in result["__warnings__"])


def test_normalizer_does_not_call_llm_for_single_or_empty_list() -> None:
    chain = FakeChain(["unexpected"])
    result = LlmNormalizer(chain=chain).normalize({"medications": ["药物A"], "diagnoses": []})
    assert chain.calls == []
    assert result == {"medications": ["药物A"], "diagnoses": []}