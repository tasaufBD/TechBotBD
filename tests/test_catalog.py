import io

import pandas as pd
import pytest

from techbot.catalog import (
    CATALOG_COLUMNS,
    CATEGORIES,
    CatalogError,
    catalog_stats,
    dataframe_to_products,
    ingest_shop_csv,
    load_catalog,
    normalize_catalog,
    parse_storage_gb,
    shop_template_csv,
)
from techbot.models import Product


class TestParseStorage:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("512GB SSD", 512),
            ("1TB SSD", 1024),
            ("128", 128),
            ("128/256/512", 512),
            ("128/256/512/1TB", 1024),
            ("256GB SSD + 1TB HDD", 1280),
            ("", 0),
            (None, 0),
            (float("nan"), 0),
            ("no storage info", 0),
        ],
    )
    def test_parse_storage_gb(self, value, expected):
        assert parse_storage_gb(value) == expected


class TestPackagedCatalog:
    def test_schema_and_types(self, catalog):
        assert tuple(catalog.columns) == CATALOG_COLUMNS
        assert not catalog.isna().any().any()
        assert str(catalog["price_bdt"].dtype) == "int64"

    def test_contents(self, catalog):
        assert len(catalog) == 413
        assert set(catalog["category"]) == set(CATEGORIES)
        assert (catalog["price_bdt"] > 0).all()
        assert (catalog["name"] != "").all()

    def test_storage_is_numeric_for_every_row(self, catalog):
        assert (catalog["storage_gb"] > 0).all()

    def test_no_unknown_brand_placeholder(self, catalog):
        assert not catalog["brand"].str.lower().isin({"unknown", "n/a"}).any()

    def test_stats(self, catalog):
        stats = catalog_stats(catalog)
        assert stats["total"] == 413
        assert sum(stats["by_category"].values()) == 413
        assert stats["price_min"] < stats["price_max"]

    def test_converts_to_products(self, catalog):
        products = dataframe_to_products(catalog)
        assert len(products) == len(catalog)
        assert all(isinstance(p, Product) for p in products)
        assert products[0].name == catalog.iloc[0]["name"]


class TestLoadCatalogErrors:
    def test_missing_file_explains_how_to_build_it(self, tmp_path):
        with pytest.raises(CatalogError, match="build_dataset"):
            load_catalog(tmp_path / "nope.csv")

    def test_invalid_rows_are_reported(self, tmp_path):
        path = tmp_path / "bad.csv"
        path.write_text("name,category,price_bdt\nA,tablet,100\nB,laptop,0\n", encoding="utf-8")
        with pytest.raises(CatalogError) as info:
            load_catalog(path)
        assert len(info.value.problems) == 2


class TestNormalizeCatalog:
    def test_fills_missing_columns_and_canonicalises(self):
        raw = pd.DataFrame(
            {
                "name": [" Phone A ", "Laptop B"],
                "category": ["Phones", "LAPTOP"],
                "price_bdt": ["25000", None],
                "brand": ["Unknown", "Dell"],
                "storage": ["128/256", "512GB SSD"],
            }
        )
        out = normalize_catalog(raw, default_shop="My Shop")
        assert tuple(out.columns) == CATALOG_COLUMNS
        assert list(out["name"]) == ["Phone A", "Laptop B"]
        assert list(out["category"]) == ["smartphone", "laptop"]
        assert list(out["price_bdt"]) == [25_000, 0]
        assert list(out["brand"]) == ["", "Dell"]
        assert list(out["storage_gb"]) == [256, 512]
        assert list(out["shop"]) == ["My Shop", "My Shop"]
        assert list(out["sub_category"]) == ["smartphone", "laptop"]

    def test_input_frame_is_not_modified(self):
        raw = pd.DataFrame({"name": ["A"], "category": ["Laptop"], "price_bdt": [1]})
        normalize_catalog(raw)
        assert list(raw.columns) == ["name", "category", "price_bdt"]
        assert raw.loc[0, "category"] == "Laptop"


class TestShopUpload:
    @staticmethod
    def _csv(text: str) -> io.StringIO:
        return io.StringIO(text)

    def test_valid_upload(self):
        csv_text = (
            "name,category,price_bdt,brand,ram_gb\n"
            "Zed 15,laptop,55000,Zed,16\n"
            "Zed Phone,smartphone,22000,Zed,8\n"
        )
        upload = ingest_shop_csv(self._csv(csv_text), "Zed Store")
        assert len(upload.catalog) == 2
        assert set(upload.catalog["shop"]) == {"Zed Store"}
        assert upload.warnings == []

    def test_friendly_column_names_are_accepted(self):
        csv_text = "Title,Category,Price,RAM\nZed 15,Laptop,55000,16\n"
        upload = ingest_shop_csv(self._csv(csv_text), "S")
        row = upload.catalog.iloc[0]
        assert (row["name"], row["price_bdt"], row["ram_gb"]) == ("Zed 15", 55_000, 16)

    def test_utf8_bom_is_handled(self):
        data = "\ufeffname,category,price_bdt\nZed 15,laptop,55000\n".encode()
        assert len(ingest_shop_csv(io.BytesIO(data), "S").catalog) == 1

    def test_missing_required_columns(self):
        with pytest.raises(CatalogError) as info:
            ingest_shop_csv(self._csv("name,price_bdt\nA,100\n"), "S")
        assert info.value.problems == ["missing column: category"]

    def test_unknown_category_lists_the_offending_values(self):
        with pytest.raises(CatalogError) as info:
            ingest_shop_csv(self._csv("name,category,price_bdt\nA,tablet,100\n"), "S")
        assert "tablet" in str(info.value)

    def test_unusable_rows_are_skipped_with_a_warning(self):
        csv_text = "name,category,price_bdt\nGood,laptop,50000\nFree,laptop,0\n,laptop,40000\nBad,laptop,abc\n"
        upload = ingest_shop_csv(self._csv(csv_text), "S")
        assert list(upload.catalog["name"]) == ["Good"]
        assert "3 row(s)" in upload.warnings[0]

    def test_all_rows_unusable(self):
        with pytest.raises(CatalogError, match="No usable rows"):
            ingest_shop_csv(self._csv("name,category,price_bdt\nA,laptop,0\n"), "S")

    def test_empty_file(self):
        with pytest.raises(CatalogError, match="Could not read"):
            ingest_shop_csv(self._csv(""), "S")

    def test_template_is_itself_a_valid_upload(self):
        upload = ingest_shop_csv(self._csv(shop_template_csv()), "Template Shop")
        assert len(upload.catalog) == 2
        assert set(upload.catalog["category"]) == {"laptop", "smartphone"}


class TestProduct:
    def test_from_mapping_tolerates_missing_and_nan_values(self):
        product = Product.from_mapping(
            {"name": "A", "category": "laptop", "price_bdt": "55000", "ram_gb": float("nan"),
             "display_inch": "15.6", "brand": None}
        )  # fmt: skip
        assert product.price_bdt == 55_000
        assert product.ram_gb == 0
        assert product.display_inch == 15.6
        assert product.brand == ""

    def test_score_is_attached_without_mutating(self):
        product = Product(name="A", category="laptop", price_bdt=1)
        scored = product.with_score(0.8)
        assert product.score is None
        assert scored.score == 0.8
