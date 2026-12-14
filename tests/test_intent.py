import pytest

from techbot.models import Intent
from techbot.nlp.intent import classify_intent, split_comparison


class TestComparison:
    @pytest.mark.parametrize(
        "query",
        [
            "iPhone 15 vs Galaxy S24",
            "Galaxy S25 FE vs iPhone 17e",
            "S24 versus S25",
            "compare iphone 15 and galaxy s24",
            "difference between galaxy s24 and iphone 15",
            "which is better, galaxy s24 or iphone 15?",
            "iPhone 15 নাকি Galaxy S24, কোনটা ভালো?",
            "আইফোন ১৫ বনাম গ্যালাক্সি এস২৪",
            "iPhone vs Samsung তুলনা করো",
            "iphone 15 better than galaxy s24",
        ],
    )
    def test_comparison_queries(self, query):
        assert classify_intent(query) is Intent.COMPARE
        assert split_comparison(query) is not None

    def test_fragments_keep_the_product_names(self):
        assert split_comparison("Galaxy S25 FE vs iPhone 17e") == ("galaxy s25 fe", "iphone 17e")

    def test_filler_words_are_stripped_from_fragments(self):
        left, right = split_comparison("which is better, galaxy s24 or iphone 15?")
        assert (left, right) == ("galaxy s24", "iphone 15")

    def test_difference_between_form(self):
        pair = split_comparison("difference between galaxy s24 and iphone 15")
        assert pair == ("galaxy s24", "iphone 15")

    @pytest.mark.parametrize(
        "query",
        [
            "compare phones under 40k",  # a marker word, but no two products
            "i5 or i7 laptop",  # "or" without a question context
            "which laptop is better i5 or i7",  # CPU names are not products
            "best phone",
        ],
    )
    def test_not_a_comparison(self, query):
        assert split_comparison(query) is None
        assert classify_intent(query) is not Intent.COMPARE


class TestSpecLookup:
    @pytest.mark.parametrize(
        "query",
        [
            "iPhone 15 battery koto?",
            "what is the battery of Galaxy S25 FE",
            "S25 FE এর ব্যাটারি কত",
            "iphone 17e এর দাম কত?",
            "how much is the iphone 15",
            "Samsung Galaxy A55 price in bd",
            "iPhone 15 Pro Max price",
            "macbook air m2 price",
        ],
    )
    def test_spec_lookup(self, query):
        assert classify_intent(query) is Intent.SPEC_LOOKUP

    @pytest.mark.parametrize(
        "query",
        [
            "best battery phone",
            "what is the best camera phone under 40k",
            "how much ram do I need for coding",
            "iphone under 80k",
            "samsung camera phone",  # a brand and a spec, but no single product
            "apple phone battery",
            "gaming laptop rtx4060 battery",  # GPU names are not product models
            "1080p display laptop",
            "ddr5 ram laptop",
            "cheapest samsung galaxy price",
        ],
    )
    def test_not_a_spec_lookup(self, query):
        assert classify_intent(query) is Intent.SEARCH


class TestOther:
    @pytest.mark.parametrize(
        "query",
        ["hi", "Hello!", "thanks", "ধন্যবাদ", "assalamualaikum", "what can you do", "help", "bye"],
    )
    def test_conversational_messages(self, query):
        assert classify_intent(query) is Intent.OTHER

    @pytest.mark.parametrize(
        "query",
        [
            "hello, I need a phone",
            "thanks, now show laptops under 50k",
            "help me find a gaming laptop",
        ],
    )
    def test_greeting_with_a_real_request_is_a_search(self, query):
        assert classify_intent(query) is Intent.SEARCH


class TestSearch:
    @pytest.mark.parametrize(
        "query",
        [
            "gaming laptop under 60k",
            "ভালো ল্যাপটপ চাই",
            "60k er moddhe phone dekhao",
            "something for students",
            "what is the weather today",
        ],
    )
    def test_search_is_the_default(self, query):
        assert classify_intent(query) is Intent.SEARCH
