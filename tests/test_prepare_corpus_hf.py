from kotopa.sanitation import TokenizationSettings, normalize_text, sanitize_text


def test_text_sanitation_contract():
    cleaned = sanitize_text("  a\n\tb\u00a0\x00\u200b\ufffd\x01  ")

    assert cleaned.text == "a b"
    assert cleaned.removed_characters == {
        "nul": 1,
        "replacement_character": 1,
        "invisible_control": 2,
    }
    assert sanitize_text(b"\xff").rejection_reason == "utf8_decode_failure"
    assert sanitize_text(" \t\n").rejection_reason == "empty_or_whitespace"

    settings = TokenizationSettings(
        unicode_normalizer="NFKC",
        lowercase=True,
        strip_accents=True,
    )
    assert normalize_text("\uff21 Cafe\u0301", settings) == "a cafe"
