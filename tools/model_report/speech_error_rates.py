"""Word and character error rates for speech recognition accuracy (stdlib only).

English uses Whisper's normalizer, Japanese spells digits and '%' as kanji/katakana before plain normalization,
and other languages use plain NFKC normalization. Unspaced languages report CER alone.
"""

from __future__ import annotations

import functools
import re
import unicodedata
from collections.abc import Callable, Sequence

from .english_normalizer import EnglishTextNormalizer

# Languages written without spaces between words, by base language code: scored by character error rate alone.
UNSPACED_LANGUAGES = frozenset({"ja"})

_KANJI_DIGITS = "零一二三四五六七八九"
_MYRIADS = ((12, "兆"), (8, "億"), (4, "万"), (0, ""))
_GROUP_UNITS = ((3, "千"), (2, "百"), (1, "十"), (0, ""))
# Match 3-digit thousands separators (e.g. 5,000) without fusing comma-separated lists like "1,2時間".
_THOUSANDS_SEPARATOR = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_NUMBER = re.compile(r"(\d+)(?:\.(\d+))?")


def error_rates(references: Sequence[str], hypotheses: Sequence[str], language: str) -> dict[str, float]:
    """Corpus speech error rates for one dataset, or {"cer": ...} alone for UNSPACED_LANGUAGES."""
    if _base(language) in UNSPACED_LANGUAGES:
        return {"cer": char_error_rate(references, hypotheses, language)}
    return {
        "wer": word_error_rate(references, hypotheses, language),
        "wer_as_written": word_error_rate_as_written(references, hypotheses),
        "cer": char_error_rate(references, hypotheses, language),
    }


def normalize(text: str) -> str:
    """The text as written: NFKC, lowercase, punctuation and symbols as spaces, single spaces between words."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(" " if unicodedata.category(char)[0] in "PS" else char for char in text)
    return " ".join(text.split())


def normalize_japanese(text: str) -> str:
    """Spell digits and '%' as Japanese words, then apply normalize()."""
    text = unicodedata.normalize("NFKC", text)
    text = _THOUSANDS_SEPARATOR.sub("", text)
    text = _NUMBER.sub(_spell_number, text).replace("%", "パーセント")
    return normalize(text)


def word_error_rate(references: Sequence[str], hypotheses: Sequence[str], language: str) -> float:
    """Word edits over reference words separated by whitespace."""
    scored = _normalizer(language)
    return _error_rate(references, hypotheses, lambda text: scored(text).split())


def word_error_rate_as_written(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """The word error rate with numbers, spelling and contractions compared as written, in any language."""
    return _error_rate(references, hypotheses, lambda text: normalize(text).split())


def char_error_rate(references: Sequence[str], hypotheses: Sequence[str], language: str) -> float:
    """Character edits over reference characters in a language, with whitespace removed after normalizing.

    Meant for languages written without spaces, where word boundaries are not marked in the text.
    """
    scored = _normalizer(language)
    return _error_rate(references, hypotheses, lambda text: list("".join(scored(text).split())))


def _base(language: str) -> str:
    if not language:
        raise ValueError("language must name the spoken language, such as en")
    return language.partition("-")[0].lower()


def _normalizer(language: str) -> Callable[[str], str]:
    base = _base(language)
    if base == "en":
        return _english()
    return normalize_japanese if base == "ja" else normalize


@functools.cache
def _english() -> EnglishTextNormalizer:
    return EnglishTextNormalizer()


def _spell_number(number: re.Match[str]) -> str:
    digits, decimals = number[1], number[2]
    # Units up to 兆 cover 16 digits. Leave longer numeric strings unchanged rather than splitting them.
    if len(digits) > 16:
        return number[0]

    whole = int(digits)
    groups = []
    for power, myriad in _MYRIADS:
        group = whole // 10**power % 10_000
        if group:
            groups.append(_spell_group(group) + myriad)

    spelled = "".join(groups) or _KANJI_DIGITS[0]
    if not decimals:
        return spelled

    fraction = "".join(_KANJI_DIGITS[int(digit)] for digit in decimals)
    return f"{spelled}点{fraction}"


def _spell_group(group: int) -> str:
    """Spell an integer from 1 to 9,999 in kanji, omitting 一 before 千, 百, or 十."""
    parts = []
    for power, unit in _GROUP_UNITS:
        digit = group // 10**power % 10
        if not digit:
            continue
        prefix = "" if digit == 1 and unit else _KANJI_DIGITS[digit]
        parts.append(prefix + unit)
    return "".join(parts)


def _error_rate(references: Sequence[str], hypotheses: Sequence[str], tokens: Callable[[str], list[str]]) -> float:
    if len(references) != len(hypotheses):
        raise ValueError(f"got {len(references)} references but {len(hypotheses)} hypotheses")
    edits = length = 0
    for reference, hypothesis in zip(references, hypotheses, strict=True):
        expected = tokens(reference)
        edits += _edit_distance(expected, tokens(hypothesis))
        length += len(expected)
    if not length:
        raise ValueError("the references hold no words to score against")
    return edits / length


def _edit_distance(reference: list[str], hypothesis: list[str]) -> int:
    """The fewest substitutions, deletions and insertions that turn the reference into the hypothesis."""
    previous = list(range(len(hypothesis) + 1))
    for row, expected in enumerate(reference, 1):
        current = [row]
        for column, actual in enumerate(hypothesis, 1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (expected != actual),
                )
            )
        previous = current
    return previous[-1]
