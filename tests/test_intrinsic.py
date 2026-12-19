from kotopa.intrinsic import compute_token_efficiency


class _Encoding:
    def __init__(self, tokens):
        self.tokens = tokens


class _Tokenizer:
    def encode_batch(self, texts):
        tokens = {
            "가 나": ["가", "[UNK]"],
            "다": ["나다"],
        }
        return [_Encoding(tokens[text]) for text in texts]


class _TransformResult:
    def __init__(self, transformed_text):
        self.transformed_text = transformed_text


class _SplitStrategy:
    def transform(self, text):
        assert text == "대학생들이 과제를 한다"
        return _TransformResult("대학생 들 이 과제 를 하 ㄴ다")


class _SplitTokenizer:
    def encode_batch(self, texts):
        assert texts == ["대학생 들 이 과제 를 하 ㄴ다"]
        return [_Encoding(["대학생", "들", "이", "과제", "를", "하", "ㄴ다"])]


def test_unknown_tokens_are_reported_separately_from_fertility(tmp_path):
    corpus = tmp_path / "valid.txt"
    corpus.write_text("가 나\n다\n", encoding="utf-8")

    metrics = compute_token_efficiency(_Tokenizer(), corpus, efficiency_batch_size=2)

    assert metrics["total_eojeols"] == 3.0
    assert metrics["fertility"] == 1.0
    assert metrics["unk_count"] == 1.0
    assert metrics["unk_token_rate"] == 1 / 3


def test_fertility_uses_original_eojeols_before_morphological_splitting(tmp_path):
    corpus = tmp_path / "intrinsic.txt"
    corpus.write_text("대학생들이 과제를 한다\n", encoding="utf-8")

    metrics = compute_token_efficiency(
        _SplitTokenizer(),
        corpus,
        strategy=_SplitStrategy(),
        efficiency_batch_size=1,
    )

    assert metrics["total_eojeols"] == 3.0
    assert metrics["total_tokens"] == 7.0
    assert metrics["fertility"] == 7 / 3
