import pytest

from techbot.generation.facts import money
from techbot.generation.prompts import (
    SYSTEM_PROMPT,
    build_messages,
    needs_llm,
    resolve_language,
)
from techbot.pipeline import Clarification, TurnPlan
from techbot.settings import MAX_HISTORY_TURNS


class TestResolveLanguage:
    @pytest.mark.parametrize(
        ("message", "preference", "expected"),
        [
            ("৬০ হাজারের মধ্যে ফোন", "auto", "bn"),
            ("phone under 60k", "auto", "en"),
            ("60k er moddhe phone dekhao", "auto", "en"),  # Banglish gets an English reply
            ("phone under 60k", "bn", "bn"),
            ("৬০ হাজারের মধ্যে ফোন", "en", "en"),
            ("hello", "klingon", "en"),
        ],
    )
    def test_resolve(self, message, preference, expected):
        assert resolve_language(message, preference) == expected


class TestBuildMessages:
    def test_structure(self, pipeline):
        plan = pipeline.plan("best camera phone under 40k")
        messages = build_messages(plan, language="en")
        assert [m["role"] for m in messages] == ["system", "user"]
        assert "Reply in English" in messages[0]["content"]
        assert messages[1]["content"].startswith("best camera phone under 40k")

    def test_language_is_named_in_the_system_prompt(self, pipeline):
        plan = pipeline.plan("best camera phone under 40k")
        assert "Reply in Bangla" in build_messages(plan, language="bn")[0]["content"]

    def test_every_product_and_price_is_in_the_catalog_block(self, pipeline):
        plan = pipeline.plan("laptop under 60k")
        block = build_messages(plan)[-1]["content"]
        assert "PRODUCTS (best match first):" in block
        for product in plan.products:
            assert product.name in block
            assert money(product.price_bdt) in block

    def test_requirements_and_notes_are_included(self, pipeline):
        first, second = (
            pipeline.plan("Samsung phone under 60k"),
            None,
        )
        second = pipeline.plan("what about Apple?", first.state)
        block = build_messages(second)[-1]["content"]
        assert "User requirements:" in block
        assert "Brand: Apple" in block
        assert "Carried over from your previous message" in block

    def test_products_outside_the_plan_never_appear(self, pipeline, catalog):
        plan = pipeline.plan("Galaxy S25 FE vs iPhone 17e")
        block = build_messages(plan)[-1]["content"]
        supplied = {p.name for p in plan.products}
        # Blank out the supplied names first: "iPhone 17" is a substring of "iPhone 17e".
        remaining = block
        for name in sorted(supplied, key=len, reverse=True):
            remaining = remaining.replace(name, "")
        others = [n for n in catalog["name"].unique() if n not in supplied]
        assert not any(name in remaining for name in others)

    def test_near_misses_say_how_they_miss(self, pipeline):
        plan = pipeline.plan("gaming laptop under 60k")
        block = build_messages(plan)[-1]["content"]
        assert "No product matched every requirement" in block
        assert "missing on: price" in block
        first = plan.near_misses[0]
        assert f"{money(first.price_bdt - 60_000)} above the budget" in block

    def test_comparison_and_lookup_tasks(self, pipeline):
        compare = build_messages(pipeline.plan("Galaxy S25 FE vs iPhone 17e"))[-1]["content"]
        lookup = build_messages(pipeline.plan("iPhone 17e price"))[-1]["content"]
        assert "Compare the two products" in compare
        assert "Answer the user's question about this product" in lookup

    def test_history_is_trimmed_and_ordered(self, pipeline):
        plan = pipeline.plan("best camera phone under 40k")
        history = [("user" if i % 2 == 0 else "assistant", f"turn {i}") for i in range(20)]
        messages = build_messages(plan, history)
        middle = messages[1:-1]
        assert len(middle) == 2 * MAX_HISTORY_TURNS
        assert middle[-1]["content"] == "turn 19"
        assert middle[0]["content"] == f"turn {20 - 2 * MAX_HISTORY_TURNS}"

    def test_system_prompt_keeps_its_safety_rules(self):
        for phrase in (
            "Never mention any other product",
            "Do not round",
            "৳",
            "do not have that information",
        ):
            assert phrase in SYSTEM_PROMPT


class TestNeedsLlm:
    def test_results_comparisons_lookups_and_near_misses_use_the_llm(self, pipeline):
        for message in (
            "laptop under 60k",
            "Galaxy S25 FE vs iPhone 17e",
            "iPhone 17e price",
            "gaming laptop under 60k",
        ):
            assert needs_llm(pipeline.plan(message)), message

    def test_social_clarifications_and_empty_results_do_not(self, pipeline):
        for message in ("hello", "what is the weather", "iPhone 15 vs Galaxy S25 FE", "dell phone"):
            assert not needs_llm(pipeline.plan(message)), message

    def test_a_hand_built_plan(self, pipeline):
        plan = pipeline.plan("laptop under 60k")
        plan.clarification = Clarification("unclear")
        assert not needs_llm(plan)
        assert isinstance(plan, TurnPlan)
