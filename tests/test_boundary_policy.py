import pytest

from kotopa.morph import MorphToken
from kotopa.tokenization.strategies import (
    BoundaryCategory,
    BoundaryFailure,
    BoundaryPolicy,
    BoundaryPolicyError,
    WORD_START_MARKER,
)


def test_boundary_policy_contract():
    policy = BoundaryPolicy.from_config("b1")

    assert policy.classify("NNG", "JKO") == BoundaryCategory.J
    assert policy.classify("NNG", "EP") == BoundaryCategory.E
    assert policy.classify("NNG", "XSV") == BoundaryCategory.X
    assert policy.classify("NNG", "XR") == BoundaryCategory.OTHER

    applied = policy.segment_eojeol(
        "foobar",
        [MorphToken("foo", "NNG"), MorphToken("bar", "JKO")],
    )
    assert applied.segments == ("foo", "bar")
    assert applied.protected_offsets == (3,)
    assert applied.failure is None

    failed = policy.segment_eojeol("abc", [MorphToken("zzz", "NNG")])
    assert failed.segments == ("abc",)
    assert failed.failure == BoundaryFailure.SURFACE_MISMATCH

    with pytest.raises(BoundaryPolicyError):
        BoundaryPolicy.from_config("b1", strict=True).segment_eojeol(
            "abc", [MorphToken("zzz", "NNG")]
        )


def test_word_start_marker_only_prefixes_first_segment():
    class FakeAnalyzer:
        def analyze(self, text):
            return [MorphToken("foo", "NNG"), MorphToken("bar", "JKO")]

    for policy_name in ("b1", "b2", "b3"):
        result = BoundaryPolicy.from_config(policy_name).transform_text(
            "foobar", FakeAnalyzer()
        )

        assert WORD_START_MARKER == "▁"
        assert result.transformed_text == "▁foo bar"
