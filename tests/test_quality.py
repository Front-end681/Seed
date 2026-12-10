from voice_dataset_factory.adapters.quality import dnsmos_polyfit


def test_dnsmos_polyfit_returns_mos_values() -> None:
    sig, bak, ovr = dnsmos_polyfit(1.0, 1.0, 1.0)
    assert sig > 0
    assert bak > 0
    assert ovr > 0
