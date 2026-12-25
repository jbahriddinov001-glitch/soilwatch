"""The 'latest satellite conditions' summary: pure logic, no Earth Engine."""
import datetime as dt

import pytest

import refresh as live

RAW = {f"{w}_{i}": 0.2 for w in ("now", "before") for i in live.INDICES}


def test_windows_cover_same_length_one_year_apart():
    w = live.windows(dt.date(2026, 12, 25))
    assert w["now"] == ("2026-11-26", "2026-12-26")
    assert w["before"] == ("2025-11-26", "2025-12-26")


def test_too_cloudy_gives_no_numbers():
    r = live.summarise({**RAW, "share": 0.05}, [{"date": "2026-12-01", "share": 0.02}])
    assert r["values"] is None and r["latest_clear"] is None and r["image_dates"] == 1


def test_latest_clear_ignores_cloudy_dates():
    r = live.summarise({**RAW, "share": 0.8}, [{"date": "2026-12-20", "share": 0.01},
                                             {"date": "2026-12-10", "share": 0.7}])
    assert r["latest_clear"] == "2026-12-10" and r["values"]["NDVI"] == {"now": 0.2, "before": 0.2}


@pytest.mark.parametrize("bad", [None, 7.0])
def test_bad_numbers_fail_loudly(bad):
    with pytest.raises(ValueError):
        live.summarise({**RAW, "now_NDVI": bad, "share": 0.8}, [])
