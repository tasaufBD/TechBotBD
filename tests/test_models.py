from techbot.models import Constraints, SpecPriority


def test_empty_constraints():
    c = Constraints()
    assert c.is_empty
    assert not c.has_hard_filters


def test_ranking_hints_are_not_hard_filters():
    c = Constraints(priorities=(SpecPriority.CAMERA,), cheapest=True, use_cases=("gaming",))
    assert not c.has_hard_filters
    assert not c.is_empty


def test_any_filter_makes_constraints_non_empty():
    assert Constraints(price_max=50_000).has_hard_filters
    assert Constraints(min_ram_gb=16).has_hard_filters


def test_priority_columns_match_the_catalog():
    assert SpecPriority.CAMERA.column == "camera_mp"
    assert SpecPriority.BATTERY.column == "battery_mah"
    assert SpecPriority.STORAGE.column == "storage_gb"


def test_describe_is_readable():
    c = Constraints(
        category="laptop",
        brand="Dell",
        sub_category="gaming_laptop",
        price_min=50_000,
        price_max=80_000,
        min_ram_gb=16,
        priorities=(SpecPriority.BATTERY,),
        cheapest=True,
    )
    assert c.describe() == {
        "Category": "laptop",
        "Brand": "Dell",
        "Sub-category": "gaming laptop",
        "Price": "৳50,000 to ৳80,000",
        "RAM": "at least 16 GB",
        "Priority": "battery",
        "Order": "cheapest first",
    }


def test_describe_single_sided_prices():
    assert Constraints(price_max=40_000).describe() == {"Price": "up to ৳40,000"}
    assert Constraints(price_min=40_000).describe() == {"Price": "from ৳40,000"}
