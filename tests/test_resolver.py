import pytest

from techbot.retrieval.compare import AMBIGUOUS, MISSING, OK, ProductResolver


@pytest.fixture(scope="module")
def resolver(catalog):
    return ProductResolver(catalog)


class TestExactAndNearExact:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("galaxy s25 fe", "Samsung Galaxy S25 FE"),
            ("Samsung Galaxy S25 FE", "Samsung Galaxy S25 FE"),
            ("iphone 17e", "iPhone 17e"),
            ("iphone 17", "iPhone 17"),  # the exact name wins over "iPhone 17 Pro"
            ("iphone 17 pro", "iPhone 17 Pro"),
            ("iPhone 17 Pro Max", "iPhone 17 Pro Max"),
            ("আইফোন 17e", "iPhone 17e"),
        ],
    )
    def test_resolves(self, resolver, text, expected):
        result = resolver.resolve(text)
        assert result.status == OK
        assert result.product.name == expected

    def test_a_less_specific_name_picks_the_closest_one(self, resolver):
        result = resolver.resolve("vivobook 14")
        assert result.status == OK
        assert result.product.name.lower() == "asus vivobook 14"


class TestQuestionWordsAreIgnored:
    @pytest.mark.parametrize(
        "text",
        [
            "what is the battery of galaxy s25 fe",
            "galaxy s25 fe price in bd",
            "S25 FE এর ব্যাটারি কত",
            "galaxy s25 fe 256gb price",
            "galaxy s25 fe 256 price",
        ],
    )
    def test_noise_does_not_prevent_a_match(self, resolver, text):
        result = resolver.resolve(text)
        assert result.status == OK
        assert result.product.name == "Samsung Galaxy S25 FE"


class TestTolerance:
    def test_one_typo_in_a_word(self, resolver):
        assert resolver.resolve("galaxi s25 fe").status == OK

    def test_model_numbers_must_match_exactly(self, resolver):
        # S24 and iPhone 15 are not in the catalog; near misses must not stand in.
        assert resolver.resolve("galaxy s24").status == MISSING
        assert resolver.resolve("iphone 15").status == MISSING
        assert resolver.resolve("samsung galaxy a99").status == MISSING


class TestAmbiguity:
    def test_brand_line_alone_lists_the_options(self, resolver):
        result = resolver.resolve("iphone")
        assert result.status == AMBIGUOUS
        assert 2 <= len(result.candidates) <= 5
        assert all("iphone" in c.name.lower() for c in result.candidates)

    @pytest.mark.parametrize("text", ["dell", "samsung", "samsung galaxy", "lenovo ideapad"])
    def test_a_brand_alone_never_picks_a_product(self, resolver, text):
        result = resolver.resolve(text)
        assert result.status == AMBIGUOUS
        assert len(result.candidates) >= 2

    def test_a_brand_plus_a_model_still_resolves(self, resolver):
        assert resolver.resolve("apple macbook air").status == OK

    def test_unknown_text_is_missing(self, resolver):
        assert resolver.resolve("zzzz qqqq").status == MISSING
        assert resolver.resolve("").status == MISSING
        assert resolver.resolve("what is the price").status == MISSING


class TestVariants:
    def test_cheapest_configuration_is_returned_with_all_variants(self, resolver, catalog):
        counts = catalog.groupby(catalog["name"].str.lower()).size()
        name = counts[counts > 1].index[0]
        result = resolver.resolve(name)
        assert result.status == OK
        assert len(result.variants) == counts[name]
        prices = [v.price_bdt for v in result.variants]
        assert prices == sorted(prices)
        assert result.product.price_bdt == prices[0]
