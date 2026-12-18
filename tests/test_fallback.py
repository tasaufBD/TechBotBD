import re

import pytest

from techbot.generation.facts import key_specs, money, shortfall
from techbot.generation.fallback import TEXT, render

BENGALI = re.compile(r"[\u0980-\u09ff]")


def test_both_languages_define_the_same_keys():
    assert set(TEXT["en"]) == set(TEXT["bn"])


@pytest.mark.parametrize("language", ["en", "bn"])
class TestEveryKindOfReply:
    @pytest.mark.parametrize(
        "message",
        [
            "laptop under 100k",
            "iphone 17e price",
            "Galaxy S25 FE vs iPhone 17e",
            "gaming laptop under 60k",
            "laptop 128GB RAM",
            "dell phone",
            "iphone vs Galaxy S25 FE",
            "iPhone 15 vs Galaxy S25 FE",
            "hello",
            "thanks",
            "bye",
            "what can you do",
            "what is the weather",
        ],
    )
    def test_reply_is_clean_text(self, pipeline, message, language):
        reply = render(pipeline.plan(message), language)
        assert reply.strip()
        assert not re.search(r"[{}]", reply), "an unfilled placeholder is left in the reply"
        has_bengali = bool(
            BENGALI.search(reply.replace("৳", ""))
        )  # the taka sign is Bengali script
        assert has_bengali == (language == "bn")

    def test_the_language_changes_the_wording_not_the_numbers(self, pipeline, language):
        plan = pipeline.plan("laptop under 60k")
        reply = render(plan, language)
        for product in plan.products:
            assert product.name in reply
            assert money(product.price_bdt) in reply


class TestContent:
    def test_single_result_uses_the_singular_title(self, pipeline):
        plan = pipeline.plan("laptop under 60k")
        plan.products = plan.products[:1]
        assert render(plan, "en").startswith("Here is the best option")

    def test_near_misses_state_the_exact_shortfall(self, pipeline):
        plan = pipeline.plan("gaming laptop under 60k")
        reply = render(plan, "en")
        for product in plan.near_misses:
            assert money(product.price_bdt - 60_000) + " over your budget" in reply
        assert "couldn't find anything that meets all your requirements" in reply

    def test_ram_shortfall(self, pipeline):
        plan = pipeline.plan("laptop 128GB RAM")
        reply = render(plan, "en")
        assert "64GB RAM, you asked for at least 128GB" in reply

    def test_comparison_names_the_cheaper_product_and_the_gap(self, pipeline):
        plan = pipeline.plan("Galaxy S25 FE vs iPhone 17e")
        reply = render(plan, "en")
        assert "Samsung Galaxy S25 FE is ৳17,000 cheaper." in reply
        assert "a bigger battery (4900mAh vs 3500mAh)" in reply
        # The iPhone's camera is missing from the data, so no camera claim is made.
        assert "camera" not in reply.split("Key differences:")[1]

    def test_phone_storage_is_described_as_up_to(self, pipeline):
        reply = render(pipeline.plan("Galaxy S25 FE vs iPhone 17e"), "en")
        assert "up to 512GB vs up to 256GB" in reply

    def test_lookup_lists_every_configuration(self, pipeline, catalog):
        counts = catalog["name"].str.lower().value_counts()
        name = counts[counts > 1].index[0]
        plan = pipeline.plan(f"{name} price")
        reply = render(plan, "en")
        assert reply.count("\n- ") == len(plan.products)
        assert "several configurations" in reply

    def test_ambiguous_product_lists_the_options_with_prices(self, pipeline):
        plan = pipeline.plan("iphone vs Galaxy S25 FE")
        reply = render(plan, "en")
        for option in plan.clarification.options:
            assert f"**{option.name}** · {money(option.price_bdt)}" in reply

    def test_conversational_replies(self, pipeline):
        assert "Hello" in render(pipeline.plan("hello"), "en")
        assert "welcome" in render(pipeline.plan("thanks"), "en")
        assert "Goodbye" in render(pipeline.plan("bye"), "en")
        assert "Compare two models" in render(pipeline.plan("what can you do"), "en")
        assert "ধন্যবাদ" in render(pipeline.plan("bye"), "bn")

    def test_unknown_language_falls_back_to_english(self, pipeline):
        assert render(pipeline.plan("hello"), "fr") == render(pipeline.plan("hello"), "en")


class TestFacts:
    def test_money(self):
        assert money(58_990) == "৳58,990"
        assert money(1_234_567) == "৳1,234,567"

    def test_laptop_generation_is_shown_only_when_it_is_an_ordinal(self, catalog):
        from techbot.models import Product

        rows = catalog[catalog["category"] == "laptop"]
        intel = Product.from_mapping(rows[rows["generation"] == "13th (Intel)"].iloc[0])
        ryzen = Product.from_mapping(rows[rows["generation"] == "Ryzen"].iloc[0])
        assert "13th gen" in key_specs(intel)[0]
        assert key_specs(ryzen)[0] == ryzen.processor

    def test_shortfall_is_empty_when_requirements_are_met(self, pipeline):
        plan = pipeline.plan("laptop under 100k")
        assert not any(shortfall(p, plan.constraints) for p in plan.products)
