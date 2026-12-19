import json

import pytest

from kotopa.morph import MorphToken
from kotopa.tokenization.runtime import build_runtime_strategy, transform_text
from kotopa.tokenization.strategies import REGISTRY, build_strategy


def test_runtime_tokenization_contract(tmp_path, monkeypatch):
    assert sorted(REGISTRY) == ["b0", "b1", "b2", "b3"]

    tokenizer_dir = tmp_path / "tok"
    tokenizer_dir.mkdir()
    (tokenizer_dir / "strategy.txt").write_text("b1\n", encoding="utf-8")

    class FakeAnalyzer:
        def analyze(self, text):
            return [MorphToken("foo", "NNG"), MorphToken("bar", "JKO")]

    monkeypatch.setattr(
        "kotopa.tokenization.strategies.build_analyzer",
        lambda name: FakeAnalyzer(),
    )

    strategy = build_runtime_strategy(tokenizer_dir, morph_analyzer="fake")

    assert transform_text("  foobar\x00  ", strategy) == "▁foo bar"
    assert transform_text("  a\nb  ", None) == "a b"
    assert build_strategy("b0").transform_line("나는 학교에") == "▁나는 ▁학교에"


def test_transform_line_matches_full_transform(monkeypatch, tmp_path):
    class FakeAnalyzer:
        def analyze(self, text):
            return [
                MorphToken(text[:-1], "NNG"),
                MorphToken(text[-1], "JKO"),
            ]

    monkeypatch.setattr(
        "kotopa.tokenization.strategies.build_analyzer",
        lambda name: FakeAnalyzer(),
    )
    for policy_name in ("b0", "b1", "b2", "b3"):
        strategy = build_strategy(policy_name, morph_analyzer="fake")
        text = "foobar baz"
        expected = strategy.transform(text).transformed_text
        monkeypatch.setattr(
            strategy,
            "transform",
            lambda text: pytest.fail("transform_line must not build diagnostics"),
        )

        assert strategy.transform_line(text) == expected
        corpus = tmp_path / f"corpus-{policy_name}.txt"
        corpus.write_text(text + "\n", encoding="utf-8")
        prepared, _ = strategy.prepare_training_corpus(
            corpus,
            cache_dir=tmp_path / f"cache-{policy_name}",
            collect_stats=False,
            progress_interval_seconds=3600,
        )
        assert prepared.read_text(encoding="utf-8") == expected + "\n"


def test_b0_fast_corpus_path_matches_runtime_transform(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("  나는   학교에  \nCAFÉ\n\n", encoding="utf-8")
    strategy = build_strategy("b0")

    prepared, status = strategy.prepare_training_corpus(
        corpus,
        cache_dir=tmp_path / "cache",
        chunk_lines=1,
        progress_interval_seconds=3600,
    )

    assert status == "built"
    assert prepared.read_text(encoding="utf-8") == "▁나는 ▁학교에\n▁CAFÉ\n"
    stats = json.loads(
        prepared.with_suffix(".boundary_stats.json").read_text(encoding="utf-8")
    )
    assert stats["line_count"] == 2
    assert stats["eojeol_count"] == 3
    assert stats["aggregate_counts"] == {"failures": 0, "protected": 0}


def test_pretokenize_settings_validate_parallelism(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("테스트\n", encoding="utf-8")
    strategy = build_strategy("b1")

    for keyword in ("num_proc", "chunk_lines"):
        with pytest.raises(ValueError):
            strategy.prepare_training_corpus(
                corpus,
                cache_dir=tmp_path / keyword,
                **{keyword: 0},
            )


def test_parallel_mecab_pretokenization_matches_sequential(tmp_path):
    pytest.importorskip("mecab")
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        "나는 학교에 간다\n친구와 공부를 한다\n형태소 경계를 테스트한다\n",
        encoding="utf-8",
    )
    strategy = build_strategy("b1")

    sequential, _ = strategy.prepare_training_corpus(
        corpus,
        cache_dir=tmp_path / "sequential",
        num_proc=1,
        chunk_lines=1,
        progress_interval_seconds=3600,
    )
    parallel, _ = strategy.prepare_training_corpus(
        corpus,
        cache_dir=tmp_path / "parallel",
        num_proc=2,
        chunk_lines=1,
        progress_interval_seconds=3600,
    )

    assert sequential.read_bytes() == parallel.read_bytes()
    sequential_stats = json.loads(
        sequential.with_suffix(".boundary_stats.json").read_text(encoding="utf-8")
    )
    parallel_stats = json.loads(
        parallel.with_suffix(".boundary_stats.json").read_text(encoding="utf-8")
    )
    assert sequential_stats == parallel_stats
