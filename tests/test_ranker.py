import numpy as np
import pytest

from techbot.models import Constraints, SpecPriority
from techbot.retrieval.ranker import Ranker, product_text, semantic_text


@pytest.fixture(scope="module")
def ranker(catalog, encoder):
    return Ranker(catalog, encoder)


def names(products):
    return [p.name for p in products]


class TestHardFilters:
    def test_category_and_price_ceiling(self, ranker):
        result = ranker.search("laptop", Constraints(category="laptop", price_max=60_000))
        assert result.products
        assert all(p.category == "laptop" and p.price_bdt <= 60_000 for p in result.products)

    def test_price_range_is_inclusive_on_both_sides(self, ranker):
        c = Constraints(category="smartphone", price_min=30_000, price_max=50_000)
        result = ranker.search("phone", c, k=20)
        assert result.products
        assert all(30_000 <= p.price_bdt <= 50_000 for p in result.products)

    def test_brand_is_case_insensitive(self, ranker):
        result = ranker.search("phone", Constraints(brand="apple", category="smartphone"))
        assert result.products
        assert {p.brand for p in result.products} == {"Apple"}

    def test_minimum_ram_and_storage(self, ranker):
        c = Constraints(category="laptop", min_ram_gb=16, min_storage_gb=1024)
        result = ranker.search("laptop", c, k=20)
        assert result.products
        assert all(p.ram_gb >= 16 and p.storage_gb >= 1024 for p in result.products)

    def test_results_are_unique_by_name_and_capped(self, ranker):
        result = ranker.search("laptop", Constraints(category="laptop"), k=5)
        assert len(result.products) == 5
        assert len({n.lower() for n in names(result.products)}) == 5

    def test_excluded_names_never_come_back(self, ranker):
        c = Constraints(category="laptop", price_max=80_000)
        first = ranker.search("laptop", c).products
        again = ranker.search(
            "laptop", c, exclude_names=frozenset(p.name.lower() for p in first)
        ).products
        assert again
        assert not {p.name for p in first} & {p.name for p in again}


class TestRankingSignals:
    def test_camera_priority_favours_better_cameras(self, ranker, catalog):
        phones = catalog[catalog["category"] == "smartphone"]
        c = Constraints(category="smartphone", priorities=(SpecPriority.CAMERA,))
        picked = ranker.search("camera phone", c).products
        assert np.mean([p.camera_mp for p in picked]) > phones["camera_mp"].median() * 1.5

    def test_battery_priority(self, ranker, catalog):
        phones = catalog[catalog["category"] == "smartphone"]
        c = Constraints(category="smartphone", priorities=(SpecPriority.BATTERY,))
        picked = ranker.search("battery phone", c).products
        assert np.mean([p.battery_mah for p in picked]) > phones["battery_mah"].median()

    def test_priority_without_data_is_ignored_with_a_note(self, ranker):
        c = Constraints(category="laptop", priorities=(SpecPriority.CAMERA,))
        result = ranker.search("laptop", c)
        assert result.products
        assert any("no 'camera' data" in n for n in result.notes)

    def test_cheapest_pushes_towards_low_prices(self, ranker, catalog):
        laptops = catalog[catalog["category"] == "laptop"]
        c = Constraints(category="laptop", cheapest=True)
        picked = ranker.search("laptop", c).products
        assert np.mean([p.price_bdt for p in picked]) < laptops["price_bdt"].median()

    def test_budget_ceiling_prefers_using_the_budget(self, ranker, catalog):
        ceiling = 100_000
        pool = catalog[(catalog["category"] == "laptop") & (catalog["price_bdt"] <= ceiling)]
        picked = ranker.search("laptop", Constraints(category="laptop", price_max=ceiling)).products
        assert np.mean([p.price_bdt for p in picked]) > pool["price_bdt"].median()

    def test_scores_are_descending(self, ranker):
        scores = [
            p.score for p in ranker.search("phone", Constraints(category="smartphone")).products
        ]
        assert scores == sorted(scores, reverse=True)
        assert all(0.0 <= s <= 1.0 for s in scores)


class TestSubCategory:
    def test_enough_labelled_products_means_only_labelled_ones(self, ranker):
        c = Constraints(category="laptop", sub_category="gaming_laptop")
        result = ranker.search("gaming laptop", c)
        assert {p.sub_category for p in result.products} == {"gaming_laptop"}

    def test_a_few_labelled_products_come_first_then_the_closest_others(self, ranker, catalog):
        gaming = catalog[catalog["sub_category"] == "gaming_laptop"].sort_values("price_bdt")
        ceiling = int(gaming["price_bdt"].iloc[1])  # exactly two gaming laptops fit
        c = Constraints(category="laptop", sub_category="gaming_laptop", price_max=ceiling)
        result = ranker.search("gaming laptop", c)
        labels = [p.sub_category for p in result.products]
        assert labels[:2] == ["gaming_laptop", "gaming_laptop"]
        assert "gaming_laptop" not in labels[2:]
        assert any("closest matches by description" in n for n in result.notes)

    def test_no_labelled_product_in_budget_offers_labelled_ones_above_it(self, ranker, catalog):
        cheapest_gaming = int(
            catalog.loc[catalog["sub_category"] == "gaming_laptop", "price_bdt"].min()
        )
        c = Constraints(
            category="laptop", sub_category="gaming_laptop", price_max=cheapest_gaming - 5_000
        )
        result = ranker.search("gaming laptop", c)
        assert result.products == []
        assert result.relaxed == ("price",)
        assert [p.price_bdt for p in result.near_misses][0] == cheapest_gaming
        assert {p.sub_category for p in result.near_misses} == {"gaming_laptop"}

    def test_label_that_exists_nowhere_falls_back_to_description_matches(self, ranker):
        c = Constraints(category="smartphone", brand="Apple", sub_category="gaming_phone")
        result = ranker.search("gaming phone", c)
        assert result.products  # Apple phones, since no Apple gaming phone exists
        assert any("No product labelled 'gaming phone'" in n for n in result.notes)


class TestNearMisses:
    def test_budget_too_low_returns_the_cheapest_above_it(self, ranker, catalog):
        floor = int(catalog.loc[catalog["category"] == "laptop", "price_bdt"].min())
        result = ranker.search("laptop", Constraints(category="laptop", price_max=floor - 1_000))
        assert result.products == []
        assert result.relaxed == ("price",)
        prices = [p.price_bdt for p in result.near_misses]
        assert len(prices) == 3
        assert prices == sorted(prices)
        assert prices[0] == floor

    def test_requirement_too_high_returns_the_closest_below_it(self, ranker):
        result = ranker.search("laptop", Constraints(category="laptop", min_ram_gb=128))
        assert result.products == []
        assert result.relaxed == ("RAM/storage",)
        assert result.near_misses[0].ram_gb == 64  # the most RAM any laptop has

    def test_nothing_can_be_relaxed(self, ranker):
        result = ranker.search("dell phone", Constraints(category="smartphone", brand="Dell"))
        assert result.products == [] and result.near_misses == []
        assert result.relaxed == ()


class TestQueryText:
    def test_price_words_are_removed_from_the_embedding_query(self):
        tokens = ["gaming", "laptop", "under", "60", "thousand"]
        assert semantic_text(tokens) == "gaming laptop"

    def test_model_numbers_survive(self):
        assert semantic_text(["iphone", "17", "pro", "under", "150000"]) == "iphone 17 pro"

    def test_spec_amounts_survive(self):
        assert semantic_text(["16", "gb", "ram", "laptop"]) == "16 gb ram laptop"

    def test_product_text_describes_the_specs(self, catalog):
        row = catalog[catalog["name"] == "Samsung Galaxy S25 FE"].iloc[0].to_dict()
        text = product_text(row)
        assert text.startswith("Samsung Galaxy S25 FE")
        assert "50MP camera" in text and "4900mAh battery" in text and "8GB RAM" in text
