from techbot.conversation import ConversationState, advance, merge_constraints
from techbot.models import Constraints, SpecPriority


def phones(**kw):
    return Constraints(category="smartphone", **kw)


def laptops(**kw):
    return Constraints(category="laptop", **kw)


class TestRefinement:
    """A message without a category refines the previous search."""

    def test_new_price_replaces_the_old_one(self):
        previous = phones(brand="Apple", price_max=80_000)
        merged = merge_constraints(previous, Constraints(price_max=50_000))
        assert (merged.category, merged.brand, merged.price_max) == ("smartphone", "Apple", 50_000)

    def test_a_price_range_is_replaced_as_a_whole(self):
        previous = laptops(price_min=50_000, price_max=80_000)
        merged = merge_constraints(previous, Constraints(price_max=40_000))
        assert (merged.price_min, merged.price_max) == (None, 40_000)

    def test_switching_brand_keeps_category_and_budget(self):
        previous = phones(brand="Apple", price_max=80_000)
        merged = merge_constraints(previous, Constraints(brand="Samsung"))
        assert (merged.category, merged.brand, merged.price_max) == (
            "smartphone",
            "Samsung",
            80_000,
        )

    def test_a_message_with_no_constraints_changes_nothing(self):
        previous = phones(brand="Apple", price_max=80_000)
        assert merge_constraints(previous, Constraints()) == previous

    def test_cheapest_survives_a_budget_change_but_not_a_new_priority(self):
        previous = phones(cheapest=True)
        assert merge_constraints(previous, Constraints(price_max=30_000)).cheapest
        new_wish = Constraints(priorities=(SpecPriority.CAMERA,))
        merged = merge_constraints(previous, new_wish)
        assert not merged.cheapest and merged.priorities == (SpecPriority.CAMERA,)

    def test_minimum_ram_carries_over(self):
        merged = merge_constraints(laptops(min_ram_gb=16), Constraints(price_max=90_000))
        assert (merged.min_ram_gb, merged.price_max) == (16, 90_000)


class TestNewTopic:
    def test_a_different_category_starts_fresh(self):
        previous = phones(brand="Apple", price_max=80_000, priorities=(SpecPriority.CAMERA,))
        current = laptops(sub_category="gaming_laptop", use_cases=("gaming",))
        assert merge_constraints(previous, current) == current

    def test_the_brand_does_not_leak_into_a_new_category(self):
        merged = merge_constraints(phones(brand="Apple"), laptops(price_max=80_000))
        assert merged.brand is None


class TestRestatingTheSameCategory:
    def test_budget_carries_but_identity_does_not(self):
        previous = laptops(
            sub_category="gaming_laptop", price_max=80_000, use_cases=("gaming",), brand="Asus"
        )
        current = laptops(use_cases=("student",))
        merged = merge_constraints(previous, current)
        assert merged.price_max == 80_000
        assert merged.sub_category is None
        assert merged.use_cases == ("student",)
        assert merged.brand is None

    def test_restating_with_a_new_budget(self):
        merged = merge_constraints(
            phones(brand="Apple", price_max=80_000), phones(price_max=30_000)
        )
        assert (merged.brand, merged.price_max) == (None, 30_000)


def test_empty_previous_state_returns_the_new_constraints():
    current = phones(price_max=40_000)
    assert merge_constraints(Constraints(), current) is current


def test_advance_updates_constraints_and_shown_names():
    state = advance(ConversationState(), phones(), frozenset({"iphone 17"}))
    assert state.constraints == phones()
    assert state.shown == frozenset({"iphone 17"})
