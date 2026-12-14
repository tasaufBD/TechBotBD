import pytest

from techbot.models import SpecPriority
from techbot.nlp.extract import extract_constraints, is_model_token


def price(query: str) -> tuple[int | None, int | None]:
    c = extract_constraints(query)
    return c.price_min, c.price_max


class TestPriceCeiling:
    @pytest.mark.parametrize(
        ("query", "expected_max"),
        [
            ("laptop under 60k", 60_000),
            ("৬০ হাজারের মধ্যে ফোন", 60_000),
            ("60k er moddhe phone dekhao", 60_000),
            ("1.5 lakh gaming laptop", 150_000),
            ("২ লাখের ল্যাপটপ", 200_000),
            ("50000 tk phone", 50_000),
            ("৳৫০,০০০ এর মধ্যে ফোন", 50_000),
            ("laptop 60000", 60_000),
            ("budget 30k phone", 30_000),
            ("phone under 5k", 5_000),
            ("60k laptop", 60_000),
        ],
    )
    def test_ceiling_forms(self, query, expected_max):
        assert price(query) == (None, expected_max)


class TestPriceNotInvented:
    """Regression tests: the first version read these numbers as prices."""

    @pytest.mark.parametrize(
        "query",
        [
            "5000mAh battery phone",
            "2024 model laptop",
            "phone with 128GB storage",
            "rtx 4060 laptop",
            "dell inspiron 3520",
            "4k oled laptop",
            "iphone 15 pro max",
            "13th gen i7 laptop",
            "120hz display phone",
            "i5-1235U laptop",
        ],
    )
    def test_spec_and_model_numbers_are_not_prices(self, query):
        assert price(query) == (None, None)

    def test_model_number_does_not_steal_the_real_ceiling(self):
        assert price("rtx 4060 laptop under 100000") == (None, 100_000)
        # These model numbers are large enough to pass for a price if the guard is missing.
        assert price("rtx 5070 laptop under 100000") == (None, 100_000)
        assert price("dell latitude 7440 under 90k") == (None, 90_000)
        assert price("thinkpad 14440 gen") == (None, None)
        assert price("dell inspiron 15 3530 under 70k") == (None, 70_000)


class TestPriceRanges:
    @pytest.mark.parametrize(
        ("query", "expected"),
        [
            ("50k to 80k laptop", (50_000, 80_000)),
            ("50k-80k laptop", (50_000, 80_000)),
            ("between 50k and 80k phone", (50_000, 80_000)),
            ("৫০ হাজার থেকে ৮০ হাজারের ল্যাপটপ", (50_000, 80_000)),
            ("৫০ হাজার ও ৮০ হাজারের মধ্যে ফোন", (50_000, 80_000)),
            ("50 to 80 thousand laptop", (50_000, 80_000)),
            ("80k to 50k laptop", (50_000, 80_000)),
        ],
    )
    def test_ranges(self, query, expected):
        assert price(query) == expected

    def test_ram_ranges_are_not_price_ranges(self):
        assert price("8 to 16 gb ram laptop") == (None, None)
        assert price("13 to 14 inch laptop") == (None, None)

    def test_floor_and_ceiling_in_either_word_order(self):
        assert price("phone above 40k under 60k") == (40_000, 60_000)
        assert price("৪০ হাজারের উপরে ৬০ হাজারের নিচে ফোন") == (40_000, 60_000)

    def test_floor_only(self):
        assert price("laptop above 80k") == (80_000, None)
        assert price("৮০ হাজারের বেশি দামের ল্যাপটপ") == (80_000, None)

    def test_around_gives_a_band(self):
        assert price("around 60k phone") == (51_000, 69_000)

    def test_contradictory_bounds_keep_the_ceiling(self):
        assert price("above 80k under 50k phone") == (None, 50_000)


class TestBrand:
    @pytest.mark.parametrize(
        ("query", "brand", "category"),
        [
            ("iphone 15", "Apple", "smartphone"),
            ("macbook air m2", "Apple", "laptop"),
            ("samsung phone", "Samsung", "smartphone"),
            ("স্যামসাং ফোন", "Samsung", "smartphone"),
            ("আইফোন ১৫", "Apple", "smartphone"),
            ("thinkpad under 90k", "Lenovo", "laptop"),
            ("nothing phone 2a", "Nothing", "smartphone"),
            ("walton phone", "Walton", "smartphone"),
        ],
    )
    def test_brand_and_implied_category(self, query, brand, category):
        c = extract_constraints(query)
        assert (c.brand, c.category) == (brand, category)

    @pytest.mark.parametrize(
        "query",
        [
            "algorithm book laptop",  # "lg" is not a word here
            "programming laptop",  # contains "rog"
            "opportunity phone",  # contains "oppo"
            "I want nothing too expensive",
            "pacer phone",  # contains "acer"
        ],
    )
    def test_brand_names_inside_other_words_do_not_match(self, query):
        assert extract_constraints(query).brand is None

    def test_two_brands_means_no_brand_filter(self):
        assert extract_constraints("samsung or apple phone").brand is None

    def test_catalog_specific_brands_can_be_supplied(self):
        c = extract_constraints("zebronics laptop", extra_brands=["Zebronics"])
        assert c.brand == "Zebronics"
        assert extract_constraints("zebronics laptop").brand is None


class TestCategory:
    @pytest.mark.parametrize(
        ("query", "category"),
        [
            ("best phone", "smartphone"),
            ("ভালো ফোন চাই", "smartphone"),
            ("gaming laptop", "laptop"),
            ("ল্যাপটপ", "laptop"),
            ("mobile under 20k", "smartphone"),
        ],
    )
    def test_category(self, query, category):
        assert extract_constraints(query).category == category

    @pytest.mark.parametrize(
        "query", ["headphone under 3000", "laptop or phone", "show me something"]
    )
    def test_no_category(self, query):
        assert extract_constraints(query).category is None


class TestSubCategoryAndUseCase:
    def test_gaming_laptop_and_phone(self):
        assert extract_constraints("gaming laptop").sub_category == "gaming_laptop"
        assert extract_constraints("গেমিং ফোন").sub_category == "gaming_phone"

    def test_gaming_without_category_is_only_a_use_case(self):
        c = extract_constraints("gaming under 60k")
        assert c.sub_category is None
        assert c.use_cases == ("gaming",)

    def test_lightweight_implies_laptop(self):
        c = extract_constraints("হালকা ওজনের ল্যাপটপ")
        assert (c.category, c.sub_category) == ("laptop", "lightweight_laptop")

    def test_flagship_implies_smartphone(self):
        c = extract_constraints("flagship phone")
        assert (c.category, c.sub_category) == ("smartphone", "flagship_phone")


class TestSpecs:
    def test_priority_from_free_text(self):
        assert extract_constraints("best camera phone").priorities == (SpecPriority.CAMERA,)

    def test_multiple_priorities_keep_order(self):
        c = extract_constraints("ক্যামেরা ও ব্যাটারি ভালো ফোন")
        assert c.priorities == (SpecPriority.CAMERA, SpecPriority.BATTERY)

    @pytest.mark.parametrize(
        "query", ["16gb ram laptop", "ram 16 laptop", "১৬ জিবি র‍্যাম ল্যাপটপ", "16 GB RAM laptop"]
    )
    def test_labelled_ram_is_a_minimum_not_a_priority(self, query):
        c = extract_constraints(query)
        assert c.min_ram_gb == 16
        assert SpecPriority.RAM not in c.priorities

    def test_unlabelled_small_gb_is_ambiguous_and_ignored(self):
        c = extract_constraints("laptop 16gb")
        assert (c.min_ram_gb, c.min_storage_gb) == (None, None)

    @pytest.mark.parametrize(
        ("query", "expected"),
        [
            ("laptop 16gb 512gb", 512),
            ("128gb phone", 128),
            ("1tb laptop", 1024),
            ("phone 256 gb", 256),
        ],
    )
    def test_unlabelled_large_amounts_can_only_be_storage(self, query, expected):
        assert extract_constraints(query).min_storage_gb == expected

    def test_unlabelled_amount_before_a_ram_label_is_not_storage(self):
        c = extract_constraints("laptop 128 gb ram")
        assert (c.min_ram_gb, c.min_storage_gb) == (128, None)

    @pytest.mark.parametrize(
        ("query", "expected"),
        [("512gb ssd laptop", 512), ("1tb storage laptop", 1024), ("storage 256 gb phone", 256)],
    )
    def test_labelled_storage(self, query, expected):
        assert extract_constraints(query).min_storage_gb == expected

    def test_ram_and_storage_with_price(self):
        c = extract_constraints("laptop 16GB RAM 512GB SSD under 70000")
        assert (c.min_ram_gb, c.min_storage_gb, c.price_max) == (16, 512, 70_000)

    def test_bangla_ram_and_storage_labels(self):
        c = extract_constraints("ল্যাপটপ ৮ জিবি র‍্যাম ২৫৬ জিবি এসএসডি ৫০ হাজার")
        assert (c.min_ram_gb, c.min_storage_gb, c.price_max) == (8, 256, 50_000)

    def test_ram_and_storage_numbers_do_not_leak_into_each_other(self):
        c = extract_constraints("phone 4gb ram 64gb storage")
        assert (c.min_ram_gb, c.min_storage_gb) == (4, 64)

    def test_bare_ram_word_is_still_a_priority(self):
        assert extract_constraints("more ram").priorities == (SpecPriority.RAM,)


class TestCheapest:
    def test_cheapest_flag(self):
        assert extract_constraints("cheapest phone").cheapest
        c = extract_constraints("সবচেয়ে সস্তা Apple ফোন")
        assert (c.cheapest, c.brand, c.category) == (True, "Apple", "smartphone")

    def test_plain_query_is_not_cheapest(self):
        assert not extract_constraints("best phone under 40k").cheapest


def test_empty_query_has_no_constraints():
    assert extract_constraints("").is_empty
    assert extract_constraints("hello there").is_empty


@pytest.mark.parametrize(
    ("token", "expected"),
    [("s25", True), ("17e", True), ("a55", True), ("2a", True), ("i5", False),
     ("13th", False), ("8gb", False), ("60k", False), ("laptop", False), ("2024", False),
     ("rtx4060", False), ("1080p", False), ("13700h", False), ("4060ti", False),
     ("ddr5", False), ("wifi6", False)],
)  # fmt: skip
def test_is_model_token(token, expected):
    assert is_model_token(token) is expected
