import pytest

from techbot.nlp.normalize import canonicalize, normalize, normalize_tokens


class TestUnicodeCleanup:
    def test_bengali_digits_become_ascii(self):
        assert canonicalize("৬০,০০০") == "60,000"

    def test_zero_width_joiner_is_removed_not_replaced_by_a_space(self):
        # The first version replaced U+200D with a space, splitting the word in two.
        with_zwj = "র\u200d্যাম"
        without_zwj = "র্যাম"
        assert canonicalize(with_zwj) == without_zwj
        assert normalize(with_zwj) == normalize(without_zwj) == "ram"

    def test_case_is_folded(self):
        assert normalize("SAMSUNG Galaxy") == "samsung galaxy"


class TestTokenization:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("60k", "60 k"),
            ("8GB RAM 5000mAh", "8 gb ram 5000 mah"),
            ("1.5lakh", "1.5 lakh"),
            ("60,000 tk", "60000 tk"),
            ("1,50,000", "150000"),
            ("6.7inch", "6.7 inch"),
        ],
    )
    def test_numbers_and_units_are_separated(self, text, expected):
        assert normalize(text) == expected

    def test_price_range_dash_becomes_to(self):
        assert normalize("50k-80k laptop") == "50 k to 80 k laptop"

    def test_cpu_names_with_hyphens_are_not_read_as_ranges(self):
        assert normalize_tokens("i5-1235U laptop") == ["i5", "1235u", "laptop"]

    def test_model_names_are_left_alone(self):
        assert normalize("iPhone 15 Pro Max") == "iphone 15 pro max"
        assert normalize("Galaxy S25 FE") == "galaxy s25 fe"

    def test_generation_suffix_is_not_split(self):
        assert normalize_tokens("13th gen") == ["13th", "gen"]


class TestLexicon:
    def test_bangla_query(self):
        assert normalize("৬০ হাজারের মধ্যে গেমিং ল্যাপটপ দাও") == "60 thousand under gaming laptop"

    def test_banglish_query(self):
        assert normalize("60k er moddhe gaming laptop dao") == "60 k under gaming laptop"

    def test_english_synonyms_collapse(self):
        assert normalize("mobile phone with good backup") == "phone with good battery"

    @pytest.mark.parametrize("inflected", ["ল্যাপটপের", "ল্যাপটপটা", "ল্যাপটপগুলো"])
    def test_inflected_bengali_words_match_their_stem(self, inflected):
        assert normalize(inflected) == "laptop"

    def test_multi_word_phrase_beats_single_word(self):
        assert normalize("কম দামের ফোন") == "cheap phone"
        assert normalize("মোবাইল ফোন") == "phone"
        assert normalize("up to 60k") == "under 60 k"

    def test_bengali_brand_names_map_to_english(self):
        assert normalize("স্যামসাং ফোন") == "samsung phone"
        assert normalize("আইফোন ১৫") == "iphone 15"

    def test_request_verbs_are_dropped(self):
        assert normalize("phone dekhao") == "phone"
        assert normalize("ফোন চাই") == "phone"

    def test_banglish_filler_and_inflected_taka(self):
        assert normalize("amar 30 hajar takar moddhe phone lagbe") == "30 thousand tk under phone"
        assert normalize("student der jonno laptop") == "student for laptop"

    def test_unknown_words_pass_through(self):
        assert normalize("ভিডিও এডিটিং ল্যাপটপ") == "ভিডিও এডিটিং laptop"

    def test_a_stem_does_not_match_unrelated_longer_words(self):
        # "ফোন" is a stem, but "ফোনেটিক" is not an inflection of it.
        assert normalize("ফোনেটিক") == "ফোনেটিক"

    def test_question_words(self):
        assert normalize("battery koto?") == "battery how much ?"

    def test_long_greeting_phrase(self):
        assert normalize("what can you do") == "help"


@pytest.mark.parametrize(
    "query",
    [
        "৬০ হাজারের মধ্যে গেমিং ল্যাপটপ দাও",
        "60k er moddhe gaming laptop dao",
        "best camera phone under 40k",
        "iPhone 15 vs Galaxy S24",
    ],
)
def test_normalization_is_idempotent(query):
    once = normalize(query)
    assert normalize(once) == once
