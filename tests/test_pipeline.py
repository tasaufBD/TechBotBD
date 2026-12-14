import io

import pytest

from techbot.catalog import ingest_shop_csv
from techbot.conversation import ConversationState
from techbot.models import Intent
from techbot.pipeline import AMBIGUOUS_PRODUCT, MISSING_PRODUCT, UNCLEAR, Pipeline


def run(pipeline, *messages):
    """Play messages as one conversation; return every plan."""
    state, plans = ConversationState(), []
    for message in messages:
        plan = pipeline.plan(message, state)
        state = plan.state
        plans.append(plan)
    return plans


class TestSearch:
    def test_bangla_budget_query(self, pipeline):
        plan = pipeline.plan("৬০ হাজারের মধ্যে ল্যাপটপ")
        assert plan.intent is Intent.SEARCH
        assert plan.constraints.price_max == 60_000
        assert plan.products
        assert all(p.category == "laptop" and p.price_bdt <= 60_000 for p in plan.products)

    def test_banglish_query(self, pipeline):
        plan = pipeline.plan("60k er moddhe phone dekhao")
        assert plan.products
        assert all(p.category == "smartphone" and p.price_bdt <= 60_000 for p in plan.products)

    def test_price_range(self, pipeline):
        plan = pipeline.plan("৫০ হাজার থেকে ৮০ হাজারের ল্যাপটপ")
        assert plan.products
        assert all(50_000 <= p.price_bdt <= 80_000 for p in plan.products)

    def test_brand_and_cheapest(self, pipeline):
        plan = pipeline.plan("সবচেয়ে সস্তা Apple ফোন")
        assert plan.products
        assert {p.brand for p in plan.products} == {"Apple"}
        prices = [p.price_bdt for p in plan.products]
        assert prices == sorted(prices)

    def test_gaming_laptop_over_budget_returns_near_misses_not_unrelated_laptops(self, pipeline):
        plan = pipeline.plan("gaming laptop under 60k")
        assert plan.products == []
        assert plan.relaxed == ("price",)
        assert plan.near_misses
        assert all(
            p.sub_category == "gaming_laptop" and p.price_bdt > 60_000 for p in plan.near_misses
        )

    def test_ram_and_storage_filters_reach_the_ranker(self, pipeline):
        plan = pipeline.plan("laptop 16GB RAM 1TB SSD")
        assert plan.products
        assert all(p.ram_gb >= 16 and p.storage_gb >= 1024 for p in plan.products)

    def test_plain_search_state_is_updated_with_what_was_shown(self, pipeline):
        plan = pipeline.plan("best camera phone under 40k")
        assert plan.state.constraints == plan.constraints
        assert plan.state.shown == frozenset(p.name.lower() for p in plan.products)

    def test_retrieval_mode_is_reported(self, pipeline):
        assert pipeline.plan("laptop").retrieval_mode == "lexical"


class TestFollowUps:
    def test_refinement_keeps_the_category_and_budget(self, pipeline):
        first, second = run(pipeline, "Samsung phone under 60k", "what about Apple?")
        assert first.constraints.brand == "Samsung"
        assert (second.constraints.category, second.constraints.brand) == ("smartphone", "Apple")
        assert second.constraints.price_max == 60_000
        assert any("Carried over" in n for n in second.notes)

    def test_topic_switch_does_not_inherit_the_old_brand(self, pipeline):
        # The first version turned this into an Apple-only laptop search.
        _, second = run(pipeline, "Apple phone dekhao", "gaming laptop under 80k")
        assert second.constraints.brand is None
        assert second.constraints.category == "laptop"
        assert not any("Carried over" in n for n in second.notes)

    def test_asking_for_more_excludes_what_was_already_shown(self, pipeline):
        first, second = run(pipeline, "laptop under 150000", "show me more")
        assert first.products and second.products
        assert not {p.name for p in first.products} & {p.name for p in second.products}
        assert second.constraints == first.constraints
        assert first.state.shown < second.state.shown


class TestCompare:
    def test_two_known_products(self, pipeline):
        plan = pipeline.plan("Galaxy S25 FE vs iPhone 17e")
        assert plan.intent is Intent.COMPARE
        assert plan.clarification is None
        assert [p.name for p in plan.comparison] == ["Samsung Galaxy S25 FE", "iPhone 17e"]
        assert plan.products == list(plan.comparison)

    def test_comparing_does_not_disturb_the_search_context(self, pipeline):
        before, compare = run(pipeline, "laptop under 90k", "Galaxy S25 FE vs iPhone 17e")
        assert compare.state == before.state

    def test_unknown_model_is_reported_not_guessed(self, pipeline):
        plan = pipeline.plan("iPhone 15 vs Galaxy S25 FE")
        assert plan.clarification.kind == MISSING_PRODUCT
        assert plan.clarification.subject == "iphone 15"
        assert plan.comparison is None and plan.products == []

    def test_vague_side_asks_which_model(self, pipeline):
        plan = pipeline.plan("iphone vs Galaxy S25 FE")
        assert plan.clarification.kind == AMBIGUOUS_PRODUCT
        assert len(plan.clarification.options) >= 2
        assert all("iphone" in o.name.lower() for o in plan.clarification.options)


class TestSpecLookup:
    @pytest.mark.parametrize(
        ("message", "name"),
        [
            ("iPhone 17e price", "iPhone 17e"),
            ("S25 FE battery koto?", "Samsung Galaxy S25 FE"),
            ("what is the camera of Samsung Galaxy S25 FE", "Samsung Galaxy S25 FE"),
        ],
    )
    def test_named_product(self, pipeline, message, name):
        plan = pipeline.plan(message)
        assert plan.intent is Intent.SPEC_LOOKUP
        assert plan.products[0].name == name

    def test_naming_a_product_without_a_question_is_still_a_lookup(self, pipeline):
        plan = pipeline.plan("iphone 17 pro")
        assert plan.intent is Intent.SPEC_LOOKUP
        assert plan.products[0].name == "iPhone 17 Pro"

    def test_all_configurations_are_listed(self, pipeline, catalog):
        counts = catalog["name"].str.lower().value_counts()
        name = counts[counts > 1].index[0]
        plan = pipeline.plan(f"{name} price")
        assert len(plan.products) > 1
        assert len({p.name.lower() for p in plan.products}) == 1

    def test_unknown_model_falls_back_to_a_search_with_a_note(self, pipeline):
        plan = pipeline.plan("Samsung Galaxy A99 price")
        assert plan.intent is Intent.SEARCH
        assert any("not in the catalog" in n for n in plan.notes)
        assert plan.products  # similar Samsung phones
        assert {p.brand for p in plan.products} == {"Samsung"}

    def test_lookup_does_not_disturb_the_search_context(self, pipeline):
        before, lookup = run(pipeline, "laptop under 90k", "iPhone 17e price")
        assert lookup.state == before.state


class TestConversationalAndOffTopic:
    @pytest.mark.parametrize("message", ["hello", "thanks", "ধন্যবাদ", "what can you do"])
    def test_other(self, pipeline, message):
        plan = pipeline.plan(message)
        assert plan.intent is Intent.OTHER
        assert plan.products == [] and plan.clarification is None

    @pytest.mark.parametrize(
        "message", ["what is the weather today", "recommend something", "", "   "]
    )
    def test_requests_with_no_gadget_content_ask_for_details(self, pipeline, message):
        plan = pipeline.plan(message)
        assert plan.clarification.kind == UNCLEAR
        assert plan.products == []

    def test_a_topic_word_is_enough_to_search(self, pipeline):
        plan = pipeline.plan("something for video editing")
        assert plan.clarification is None
        assert plan.products


def test_shop_mode_recognises_the_shops_own_brands(encoder):
    csv_text = (
        "name,category,price_bdt,brand\n"
        "Zeb Book 14,laptop,45000,Zebronics\n"
        "Zeb Book 15,laptop,52000,Zebronics\n"
        "Other Book,laptop,48000,Acme\n"
    )
    upload = ingest_shop_csv(io.StringIO(csv_text), "Zeb Store")
    plan = Pipeline(upload.catalog, encoder).plan("zebronics laptop")
    assert plan.constraints.brand == "Zebronics"
    assert {p.brand for p in plan.products} == {"Zebronics"}
