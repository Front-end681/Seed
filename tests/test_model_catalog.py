from voice_dataset_factory.model_catalog import MODEL_CATALOG, model_size_gib


def test_model_catalog_has_pinned_revisions_and_sizes() -> None:
    assert MODEL_CATALOG["voxcpm2"].revision == (
        "7936080b41163874f38610f46f438e2c0757f9fd"
    )
    assert MODEL_CATALOG["seed-vc"].size_bytes > 800_000_000
    assert MODEL_CATALOG["separator"].sha256 == (
        "5b84f37e8d444c8cb30c79d77f613a41c05868ff9c9ac6c7049c00aefae115aa"
    )
    assert model_size_gib(MODEL_CATALOG["voxcpm2"].size_bytes) > 4
    assert MODEL_CATALOG["dnsmos"].revision == (
        "785ab12275d5cf9341c5e946b0eee9f8825ece3b"
    )
