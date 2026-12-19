from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re
import unicodedata
from typing import Any


WHITESPACE_RE = re.compile(r"\s+")
REMOVED_FORMAT_CHARACTERS = {"\u200b", "\u2060", "\ufeff"}


@dataclass(frozen=True)
class SanitationResult:
    text: str
    removed_characters: dict[str, int]
    rejection_reason: str | None = None

    @property
    def accepted(self) -> bool:
        return self.rejection_reason is None


@dataclass(frozen=True)
class TokenizationSettings:
    unicode_normalizer: str | None = None
    lowercase: bool = False
    strip_accents: bool = False

    def as_metadata(self) -> dict[str, str]:
        return {
            "unicode_normalizer": str(self.unicode_normalizer),
            "lowercase": str(self.lowercase),
            "strip_accents": str(self.strip_accents),
        }


def settings_from_config(config: dict[str, Any] | None = None) -> TokenizationSettings:
    config = config or {}
    normalization = config.get("normalization", {})
    return TokenizationSettings(
        unicode_normalizer=normalization.get("unicode_normalizer"),
        lowercase=bool(normalization.get("lowercase", False)),
        strip_accents=bool(normalization.get("strip_accents", False)),
    )


def sanitize_text(value: Any) -> SanitationResult:
    """Apply the shared minimal input-sanitation contract.

    The function does not perform Unicode normalization or content filtering.
    It rejects invalid UTF-8 byte strings and empty results, removes only
    replacement/NUL/non-whitespace control characters, and collapses each run
    of Unicode whitespace to one ASCII space.
    """
    if value is None:
        return SanitationResult("", {}, "missing_text")
    if isinstance(value, bytes):
        try:
            text = value.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            return SanitationResult("", {}, "utf8_decode_failure")
    elif isinstance(value, str):
        text = value
    else:
        return SanitationResult("", {}, "unsupported_type")

    removed: Counter[str] = Counter()
    kept: list[str] = []
    for character in text:
        if character == "\x00":
            removed["nul"] += 1
            continue
        if character == "\ufffd":
            removed["replacement_character"] += 1
            continue
        if character == "\ufffc":
            removed["object_replacement_character"] += 1
            continue
        if character.isspace():
            kept.append(" ")
            continue
        if (
            unicodedata.category(character) in {"Cc", "Cs"}
            or character in REMOVED_FORMAT_CHARACTERS
        ):
            removed["invisible_control"] += 1
            continue
        kept.append(character)

    sanitized = WHITESPACE_RE.sub(" ", "".join(kept)).strip()
    if not sanitized:
        return SanitationResult(
            "",
            dict(sorted(removed.items())),
            "empty_or_whitespace",
        )
    return SanitationResult(sanitized, dict(sorted(removed.items())))


def normalize_text(value: Any, settings: TokenizationSettings | None = None) -> str:
    settings = settings or TokenizationSettings()
    text = sanitize_text(value).text
    if settings.unicode_normalizer:
        text = unicodedata.normalize(settings.unicode_normalizer.upper(), text)
    if settings.lowercase:
        text = text.lower()
    if settings.strip_accents:
        text = "".join(
            character
            for character in unicodedata.normalize("NFD", text)
            if unicodedata.category(character) != "Mn"
        )
    return text
