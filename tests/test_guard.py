import pytest

from techbot.generation.fallback import render
from techbot.generation.guard import check_reply, known_names

QUERIES = [
    "best camera phone under 40k",
    "laptop under 60k",
    "৫০ হাজার থেকে ৮০ হাজারের ল্যাপটপ",
    "সবচেয়ে সস্তা Apple ফোন",
    "gaming laptop under 60k",
    "laptop 16GB RAM 1TB SSD",
    "Galaxy S25 FE vs iPhone 17e",
    "iPhone 17e price",
    "iphone 17 pro",
    "apple macbook air price",
    "Samsung phone under 60k",
    "cheapest laptop",
    "phone with best battery under 30000",
    "laptop under 12000",
]


@pytest.fixture(scope="module")
def names(catalog):
    return known_names(catalog["name"])


@pytest.fixture(scope="module")
def phone_plan(pipeline):
    return pipeline.plan("best camera phone under 40k")


def verdict(text, plan, names):
    return check_reply(text, plan, names)


class TestTemplatesPassTheirOwnGuard:
    """A template reply must never be rejected, or the fallback would have no fallback."""

    @pytest.mark.parametrize("query", QUERIES)
    @pytest.mark.parametrize("language", ["en", "bn"])
    def test_template_replies_are_grounded(self, pipeline, names, query, language):
        plan = pipeline.plan(query)
        result = verdict(render(plan, language), plan, names)
        assert result.ok, result.issues


class TestPrices:
    def test_a_supplied_price_is_fine(self, phone_plan, names):
        p = phone_plan.products[0]
        assert verdict(
            f"{p.name} costs ৳{p.price_bdt:,} and has a big camera.", phone_plan, names
        ).ok

    def test_an_invented_price_is_rejected(self, phone_plan, names):
        result = verdict(
            "The Infinix Hot 60 Pro is a bargain at ৳19,990 right now.", phone_plan, names
        )
        assert not result.ok
        assert "19,990" in result.issues[0]

    @pytest.mark.parametrize(
        "template",
        ["৳{n}", "{n} taka", "{n} tk", "{n} BDT", "BDT {n}", "{n} টাকা"],
    )
    def test_currency_formats_are_all_understood(self, phone_plan, names, template):
        p = phone_plan.products[0]
        text = f"Good value: {p.name} at " + template.format(n=f"{p.price_bdt:,}") + " in total."
        assert verdict(text, phone_plan, names).ok
        wrong = template.format(n=f"{p.price_bdt + 777:,}")
        assert not verdict(f"Good value: {p.name} at {wrong} in total.", phone_plan, names).ok

    def test_bengali_digits_are_read(self, phone_plan, names):
        p = phone_plan.products[0]
        to_bengali = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
        right = f"{p.price_bdt:,}".translate(to_bengali)
        wrong = f"{p.price_bdt + 777:,}".translate(to_bengali)
        assert verdict(f"{p.name} এর দাম ৳{right} মাত্র।", phone_plan, names).ok
        assert not verdict(f"{p.name} এর দাম ৳{wrong} মাত্র।", phone_plan, names).ok

    def test_rounding_is_tolerated_but_invention_is_not(self, pipeline, names):
        plan = pipeline.plan("Samsung Galaxy S25 FE price")  # costs ৳60,990
        assert verdict("It costs about ৳61,000 in total.", plan, names).ok
        assert verdict("It costs about 61k in total.", plan, names).ok
        assert not verdict("It costs about ৳75,000 in total.", plan, names).ok

    def test_differences_and_the_budget_are_derivable(self, pipeline, names):
        plan = pipeline.plan("Galaxy S25 FE vs iPhone 17e")  # ৳60,990 vs ৳77,990
        assert verdict(
            "The Galaxy is ৳17,000 cheaper than the iPhone, which is quite a gap.", plan, names
        ).ok
        plan = pipeline.plan("gaming laptop under 60k")
        first = plan.near_misses[0]
        over = first.price_bdt - 60_000
        text = f"{first.name} is ৳{first.price_bdt:,}, which is ৳{over:,} over your ৳60,000 budget."
        assert verdict(text, plan, names).ok

    def test_numbers_that_are_not_prices_are_left_alone(self, phone_plan, names):
        text = "A 2025 model with 5 stars from 120 reviews; it ships in 3 days. " * 2
        assert verdict(text, phone_plan, names).ok

    def test_a_price_the_user_typed_may_be_repeated(self, pipeline, names):
        plan = pipeline.plan("laptop around 62,500 taka")
        assert verdict("Your budget of ৳62,500 gets you plenty of choice here.", plan, names).ok


class TestSpecs:
    def test_supplied_specs_pass(self, phone_plan, names):
        p = phone_plan.products[0]
        text = f"{p.camera_mp}MP camera, {p.battery_mah:,} mAh battery and {p.ram_gb}GB RAM."
        assert verdict(text, phone_plan, names).ok

    @pytest.mark.parametrize(
        "claim", ["a 200MP camera", "a 7000mAh battery", "32GB RAM", "a 9.1 inch screen"]
    )
    def test_unsupplied_specs_are_rejected(self, phone_plan, names, claim):
        assert not verdict(f"This phone comes with {claim} which is great.", phone_plan, names).ok

    def test_inch_notations(self, phone_plan, names):
        size = phone_plan.products[0].display_inch
        for notation in (f'{size:g}"', f"{size:g}-inch", f"{size:g} inch", f"{size:g} inches"):
            assert verdict(f"It has a {notation} display and more.", phone_plan, names).ok

    def test_bengali_unit_words(self, phone_plan, names):
        ram = phone_plan.products[0].ram_gb
        bengali = str(ram).translate(str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯"))
        assert verdict(f"এতে আছে {bengali} জিবি RAM এবং আরও অনেক কিছু।", phone_plan, names).ok
        assert not verdict("এতে আছে ৯৯ জিবি RAM এবং আরও অনেক কিছু।", phone_plan, names).ok

    def test_terabytes(self, pipeline, names):
        plan = pipeline.plan("laptop 16GB RAM 1TB SSD")
        assert verdict("Every option has a 1TB SSD and 16GB of memory for work.", plan, names).ok

    def test_what_the_user_asked_for_can_be_repeated(self, pipeline, names):
        plan = pipeline.plan("laptop 16GB RAM 1TB SSD")
        assert verdict("You asked for at least 16GB RAM, and these meet that need.", plan, names).ok


class TestProductNames:
    def test_mentioning_a_catalog_product_that_was_not_supplied_is_rejected(
        self, phone_plan, names
    ):
        result = verdict(
            "Also consider the Samsung Galaxy S25 FE for its balance.", phone_plan, names
        )
        assert not result.ok
        assert any("samsung galaxy s25 fe" in i for i in result.issues)

    def test_supplied_products_may_be_named_freely(self, phone_plan, names):
        listed = " and ".join(p.name for p in phone_plan.products[:2])
        assert verdict(f"I would pick {listed} for camera quality.", phone_plan, names).ok

    def test_a_longer_product_name_is_not_mistaken_for_a_shorter_one(self, pipeline, names):
        plan = pipeline.plan("iphone 17 pro")  # "iPhone 17" is also in the catalog
        assert verdict(
            "The iPhone 17 Pro is the model you asked about, with a great display.", plan, names
        ).ok

    def test_a_product_the_user_asked_about_may_be_mentioned(self, pipeline, names):
        plan = pipeline.plan("laptop under 60k, is it better than the iPhone 17?")
        assert verdict(
            "Those are different kinds of devices, so compare them with care.", plan, names
        ).ok


class TestShape:
    @pytest.mark.parametrize("text", ["", "   ", "Ok."])
    def test_empty_or_trivial_replies_are_rejected(self, phone_plan, names, text):
        assert not verdict(text, phone_plan, names).ok

    def test_long_replies_are_not_truncated(self, phone_plan, names):
        filler = "This phone has a very good camera for the price. " * 40
        bad = filler + "It costs ৳19,990."
        assert not verdict(bad, phone_plan, names).ok
