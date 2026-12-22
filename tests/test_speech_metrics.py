import pytest
from model_report.english_normalizer import EnglishTextNormalizer
from model_report.speech_error_rates import (
    char_error_rate,
    error_rates,
    normalize,
    normalize_japanese,
    word_error_rate,
    word_error_rate_as_written,
)


@pytest.mark.parametrize(
    ("text", "scored"),
    [
        ("Hello, World!", "hello world"),
        ("  The\tcat\n sat.  ", "the cat sat"),
        ("Don't stop", "don t stop"),
        ("“Quoted” — and … more", "quoted and more"),
        ("Ｆｕｌｌ-width ＡＢＣ", "full width abc"),
        ("15 + 3 = 18", "15 3 18"),
        ("नमस्ते दुनिया।", "नमस्ते दुनिया"),
    ],
)
def test_normalize_drops_case_punctuation_and_symbols_but_keeps_letters_marks_and_digits(text, scored):
    assert normalize(text) == scored


def test_identical_transcripts_score_zero_after_normalization():
    assert word_error_rate(["The cat sat."], ["the cat sat"], "en") == 0


@pytest.mark.parametrize(
    ("hypothesis", "rate"),
    [
        ("the dog sat on the mat", 1 / 6),
        ("the cat on the mat", 1 / 6),
        ("the cat sat on the big mat", 1 / 6),
        ("", 1.0),
        ("cat the sat on the mat", 2 / 6),
    ],
)
def test_word_error_rate_counts_substitutions_deletions_and_insertions(hypothesis, rate):
    assert word_error_rate(["the cat sat on the mat"], [hypothesis], "en") == pytest.approx(rate)


def test_insertions_can_push_the_rate_above_one():
    assert word_error_rate(["yes"], ["yes yes yes"], "en") == pytest.approx(2.0)


def test_the_rate_is_a_corpus_total_so_long_recordings_weigh_more():
    references = ["a man saw his dog run to the old barn", "hello"]
    hypotheses = ["a man saw his dog run to the old barn", "goodbye"]
    # One error in eleven reference words, not the mean of 0 and 1.
    assert word_error_rate(references, hypotheses, "en") == pytest.approx(1 / 11)


@pytest.mark.parametrize(
    ("text", "scored"),
    [
        ("Twenty-five to thirty", "25 to 30"),
        ("two thousand and eleven", "2011"),
        ("five dollars", "$5"),
        ("twenty five percent", "25%"),
        ("1,000 metres", "1000 meters"),
        ("The travellers weren't there", "the travelers were not there"),
        ("It's Mr. Smith's", "it is mister smith is"),
        ("Café — déjà vu", "cafe deja vu"),
        ("acidic or basic (alkaline) [sic]", "acidic or basic alkaline sic"),
        ('"[w]hile I was not present"', "while i was not present"),
        ("", ""),
    ],
)
def test_english_matches_numbers_contractions_and_spellings_and_keeps_bracketed_words(text, scored):
    assert EnglishTextNormalizer()(text).split() == scored.split()


@pytest.mark.parametrize("language", ["en", "en-US", "EN-gb"])
def test_english_scores_numbers_by_value(language):
    assert word_error_rate(["25 to 30 years"], ["twenty five to thirty years"], language) == 0
    assert char_error_rate(["25 to 30 years"], ["twenty five to thirty years"], language) == 0


def test_other_languages_and_the_as_written_rate_compare_numbers_as_written():
    assert word_error_rate(["fifteen apples"], ["15 apples"], "fr") == pytest.approx(0.5)
    assert word_error_rate_as_written(["fifteen apples"], ["15 apples"]) == pytest.approx(0.5)
    assert word_error_rate_as_written(["travellers"], ["travelers"]) == 1


@pytest.mark.parametrize(
    ("text", "scored"),
    [
        ("約１万5,000年前に始まり、", "約一万五千年前に始まり"),
        ("水の20%は", "水の二十パーセントは"),
        ("2017年11月に1つ", "二千十七年十一月に一つ"),
        ("人口は1億2,000万人", "人口は一億二千万人"),
        ("802.11nと6.5と0", "八百二点一一nと六点五と零"),
        ("十五キロと3km", "十五キロと三km"),
        ("1,2時間", "一 二時間"),
        ("10000000000000000", "10000000000000000"),
    ],
)
def test_japanese_writes_digits_and_the_percent_sign_as_spoken_and_keeps_kanji_numerals(text, scored):
    assert normalize_japanese(text) == scored


@pytest.mark.parametrize("language", ["ja", "ja-JP"])
def test_japanese_scores_numbers_by_value(language):
    assert char_error_rate(["1976年の時点で30%まで"], ["千九百七十六年の時点で三十パーセントまで"], language) == 0
    assert char_error_rate(["約1万年前"], ["約一年万年前"], language) == pytest.approx(1 / 5)


def test_only_japanese_spells_numbers_before_scoring_characters():
    assert char_error_rate(["15个"], ["十五个"], "zh") == pytest.approx(2 / 3)


def test_english_marks_wrong_words_as_errors():
    assert word_error_rate(["fifteen apples"], ["sixteen apples"], "en") == pytest.approx(0.5)


def test_the_language_is_required():
    with pytest.raises(ValueError, match="language"):
        word_error_rate(["a"], ["a"], "")


def test_character_error_rate_ignores_whitespace_for_unspaced_languages():
    assert char_error_rate(["今日は晴れ"], ["今日 は 晴れ"], "ja") == 0
    assert char_error_rate(["今日は晴れ"], ["今日は雨"], "ja") == pytest.approx(2 / 5)


@pytest.mark.parametrize(
    ("references", "hypotheses", "message"),
    [
        (["a", "b"], ["a"], "2 references but 1 hypotheses"),
        (["!?"], ["anything"], "no words"),
        ([], [], "no words"),
    ],
)
def test_unscorable_inputs_are_rejected(references, hypotheses, message):
    with pytest.raises(ValueError, match=message):
        word_error_rate(references, hypotheses, "en")


def test_error_rates_give_every_speech_metric_of_a_dataset():
    references, transcripts = ["The colour is 15.", "A dog ran home."], ["the color is fifteen", "a dog ran"]

    rates = error_rates(references, transcripts, "en")

    assert rates == {
        "wer": word_error_rate(references, transcripts, "en"),
        "wer_as_written": word_error_rate_as_written(references, transcripts),
        "cer": char_error_rate(references, transcripts, "en"),
    }
    # English scoring matches the spelling and the number, which differ as written.
    assert rates["wer"] == 1 / 8 and rates["wer_as_written"] == 3 / 8


@pytest.mark.parametrize("language", ["ja", "ja-JP"])
def test_error_rates_give_only_the_character_error_rate_for_an_unspaced_language(language):
    references, transcripts = ["今日は晴れです。", "明日は雨。"], ["今日は晴れです", "明日は雪"]

    rates = error_rates(references, transcripts, language)

    assert rates == {"cer": char_error_rate(references, transcripts, language)}
    assert rates["cer"] == pytest.approx(1 / 11)


def test_speech_baseline_scoring_conditions_normalizes_language_tags_and_rejects_unknown():
    from model_report import speech_baseline

    assert speech_baseline.scoring_conditions("en-US") == speech_baseline.SCORING["en"]
    assert speech_baseline.scoring_conditions("ja-JP") == speech_baseline.SCORING["ja"]
    with pytest.raises(ValueError, match="unsupported speech baseline language"):
        speech_baseline.scoring_conditions("fr")
