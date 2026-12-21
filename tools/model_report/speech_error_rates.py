"""Word and character error rates for speech recognition accuracy.

A speech model's accuracy.py scores its transcripts with error_rates(), so every model is measured the same
way. Needs only the Python standard library, like the rest of model_report.

Both texts are normalized before they are compared. English uses Whisper's normalizer (english_normalizer.py), the one
published English error rates are commonly scored with: "15" matches "fifteen", "it's" matches "it is", and
"travellers" matches "travelers". Japanese uses normalize_japanese(), which first writes numbers and the percent
sign the way they are spoken, so "15%" matches "十五パーセント": a model that writes numerals in kanji is not counted
wrong against a reference that writes digits. Every other language, and word_error_rate_as_written(), uses
normalize(): Unicode NFKC, lowercase, every punctuation or symbol character replaced with a space, and whitespace
collapsed. It compares numbers as written, so "15" and "fifteen" differ, and keeps combining marks, so scripts such as
Devanagari keep their vowel signs.

A rate is a corpus total: the edits of every utterance divided by the reference words (or characters) of every
utterance, so each recording weighs by its length. It can exceed 1 when a model inserts many words.

A language written without spaces, such as Japanese, has no word boundaries in its text, so error_rates() gives
it the character error rate alone: a word error rate over whitespace-separated runs would score whole sentences
as single words.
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
# A thousands separator, and a number of up to sixteen digits, the most the units up to 兆 can name, with its decimals.
_THOUSANDS_SEPARATOR = re.compile(r"(?<=\d),(?=\d)")
_NUMBER = re.compile(r"(\d{1,16})(?:\.(\d+))?")


def error_rates(references: Sequence[str], hypotheses: Sequence[str], language: str) -> dict[str, float]:
    """Every speech accuracy metric of one dataset, under its name in metrics.json.

    Args:
        references: Each recording's transcription as the dataset wrote it.
        hypotheses: The model's transcript of each recording, in the same order.
        language: The language the recordings are spoken in, such as "en", "hi-IN" or "ja". One of
            UNSPACED_LANGUAGES gets only "cer".
    """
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
    """Japanese with numbers as spoken, then normalize(): "1万5,000" becomes "一万五千" and "20%" "二十パーセント".

    Digits become kanji numerals read as one number, and a decimal's digits are read one by one after 点. Kanji
    numerals, and every other choice between kanji, kana and Latin letters, stay as written.
    """
    text = _THOUSANDS_SEPARATOR.sub("", unicodedata.normalize("NFKC", text))
    return normalize(_NUMBER.sub(_spell_number, text).replace("%", "パーセント"))


def word_error_rate(references: Sequence[str], hypotheses: Sequence[str], language: str) -> float:
    """Word edits over reference words in a language such as "en" or "hi-IN"; words are separated by whitespace."""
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
    whole, decimals = int(number[1]), number[2]
    spelled = (
        "".join(
            _spell_group(whole // 10**power % 10000) + myriad
            for power, myriad in ((12, "兆"), (8, "億"), (4, "万"), (0, ""))
            if whole // 10**power % 10000
        )
        or _KANJI_DIGITS[0]
    )
    return spelled + "点" + "".join(_KANJI_DIGITS[int(digit)] for digit in decimals) if decimals else spelled


def _spell_group(group: int) -> str:
    """A number from 1 to 9999 in kanji; a 1 before 千, 百 or 十 is not written."""
    spelled = ""
    for power, unit in ((3, "千"), (2, "百"), (1, "十"), (0, "")):
        digit = group // 10**power % 10
        if digit:
            spelled += (_KANJI_DIGITS[digit] if digit > 1 or not unit else "") + unit
    return spelled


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
