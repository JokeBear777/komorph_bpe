import transformers
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit

from kotopa.training.downstream import _load_tokenizer
from kotopa.tokenization.strategies import _finalize_bert_template


def test_load_tokenizer_uses_raw_tokenizer_json(monkeypatch, tmp_path):
    tokenizer_file = tmp_path / "tokenizer.json"
    tokenizer_file.write_text("{}", encoding="utf-8")
    captured = {}

    monkeypatch.setattr(
        transformers,
        "PreTrainedTokenizerFast",
        lambda **kwargs: captured.update(kwargs) or object(),
    )

    _load_tokenizer(tmp_path)

    assert captured["tokenizer_file"] == str(tokenizer_file)
    assert captured["pad_token"] == "[PAD]"


def test_pair_template_uses_only_type_zero():
    tokenizer = Tokenizer(
        WordLevel(
            {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "a": 3, "b": 4},
            unk_token="[UNK]",
        )
    )
    tokenizer.pre_tokenizer = WhitespaceSplit()
    _finalize_bert_template(tokenizer)

    assert set(tokenizer.encode("a", "b").type_ids) == {0}
