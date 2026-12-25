"""Refresh live.json for the SoilWatch UZ website. Runs on GitHub Actions every 2 hours.

For each basin: Sentinel-2 cropland medians over the last 30 days, compared with the same
dates one year earlier. Both years use the same pixels: cropland, inside Uzbekistan, and
clear of cloud and snow in both windows. This is NOT salinity.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

S2_SR = "COPERNICUS/S2_SR_HARMONIZED"
CLOUD_SCORE_PLUS = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
CS_BAND = "cs_cdf"
WORLDCOVER = "ESA/WorldCover/v200"
WORLDCOVER_BAND = "Map"
CROPLAND_CLASS = 40
COUNTRY_ASSET = "USDOS/LSIB_SIMPLE/2017"
COUNTRY_NAME = "Uzbekistan"
BASINS = {
    "syrdarya": [68.40, 40.35, 68.90, 40.70],   # training + spatial block CV
    "khorezm": [60.40, 41.35, 60.85, 41.70],    # zero-shot cross-basin holdout
    "samarkand": [66.75, 39.55, 67.20, 39.90],  # low-salinity negative control
}
CS_THRESHOLD = 0.60
REFLECTANCE_SCALE = 0.0001
OPTICAL_BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]
WINDOW_DAYS = 30
SCALE_M = 100                # basin-wide medians do not need 20 m
MIN_SHARE = 0.10             # below this share of cropland, report no numbers
SNOW_CLASS = 11              # Sentinel-2 scene classification (SCL)
INDICES = ["NDVI", "SI1", "NDSI_SWIR"]


def study_region(ee, bbox):
    """The basin's box, cut to Uzbekistan."""
    country = ee.FeatureCollection(COUNTRY_ASSET).filter(ee.Filter.eq("country_na", COUNTRY_NAME)).geometry()
    return ee.Geometry.Rectangle(bbox, proj="EPSG:4326", geodesic=False).intersection(country, maxError=10)


def cropland_mask(ee):
    return ee.ImageCollection(WORLDCOVER).first().select(WORLDCOVER_BAND).eq(CROPLAND_CLASS)


def indices(ee, refl, prefix):
    b3, b4, b8, b11, b12 = (refl.select(b) for b in ("B3", "B4", "B8", "B11", "B12"))
    return ee.Image.cat([
        b8.subtract(b4).divide(b8.add(b4)).rename(f"{prefix}_NDVI"),
        b3.pow(2).add(b4.pow(2)).sqrt().rename(f"{prefix}_SI1"),
        b11.subtract(b12).divide(b11.add(b12)).rename(f"{prefix}_NDSI_SWIR")]).toFloat()


def retry(fn, what, tries=4):
    for i in range(tries):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - re-raised after the last try
            if i == tries - 1:
                raise
            print(f"[retry] {what}: {exc}", file=sys.stderr)
            time.sleep(5 * 2 ** i)


def windows(today: dt.date) -> dict[str, tuple[str, str]]:
    """ISO start (inclusive) and end (exclusive) for this year and one year earlier."""
    end = today + dt.timedelta(days=1)
    start = end - dt.timedelta(days=WINDOW_DAYS)
    year = dt.timedelta(days=365)
    return {"now": (start.isoformat(), end.isoformat()),
            "before": ((start - year).isoformat(), (end - year).isoformat())}


def _collection(ee, region, start, end):
    """Reflectance with cloud, cloud shadow and snow removed."""
    col = (ee.ImageCollection(S2_SR).filterBounds(region).filterDate(start, end)
           .linkCollection(ee.ImageCollection(CLOUD_SCORE_PLUS), [CS_BAND])
           .filter(ee.Filter.listContains("system:band_names", CS_BAND)))

    def prep(img):
        refl = img.select(OPTICAL_BANDS).multiply(REFLECTANCE_SCALE)
        ok = (img.select(CS_BAND).gte(CS_THRESHOLD)
              .And(img.select("SCL").neq(SNOW_CLASS)).And(refl.reduce(ee.Reducer.min()).gt(0)))
        return ee.Image(refl.updateMask(ok).copyProperties(img, ["system:time_start"]))

    return col.map(prep)


def summarise(raw: dict, dates: list[dict]) -> dict:
    """Earth Engine numbers -> one basin's record. No numbers when too little cropland is clear."""
    share = float(raw.get("share") or 0)
    clear = sorted(d["date"] for d in dates if (d.get("share") or 0) >= MIN_SHARE)
    out = {"latest_clear": clear[-1] if clear else None, "image_dates": len(dates),
           "share": round(share, 3), "values": None}
    if share >= MIN_SHARE:
        vals = {}
        for i in INDICES:
            now, before = raw.get(f"now_{i}"), raw.get(f"before_{i}")
            if now is None or before is None:
                raise ValueError(f"missing {i} although {share:.0%} of cropland is clear")
            if not (-1 <= now <= 1.5 and -1 <= before <= 1.5):
                raise ValueError(f"{i} outside its possible range: {now}, {before}")
            vals[i] = {"now": round(now, 3), "before": round(before, 3)}
        out["values"] = vals
    return out


def basin_conditions(ee, basin: str, win: dict) -> dict:
    region = study_region(ee, BASINS[basin])
    crop = cropland_mask(ee)
    now, before = (_collection(ee, region, *win[k]) for k in ("now", "before"))
    millis = retry(lambda: now.aggregate_array("system:time_start").getInfo(), f"{basin} image dates")
    days = sorted({dt.datetime.fromtimestamp(m / 1000, dt.timezone.utc).date().isoformat() for m in millis})
    n_before = retry(lambda: before.size().getInfo(), f"{basin} earlier images")

    def share_of_cropland(mask):
        # mean of a 0/1 image over cropland pixels
        return ee.Image(mask).unmask(0).updateMask(crop).rename("s").reduceRegion(
            ee.Reducer.mean(), region, SCALE_M, maxPixels=1e9, tileScale=4).get("s")

    dates = []
    if days:
        def per_day(d):
            d = ee.Date(d)
            day = now.filterDate(d, d.advance(1, "day")).mosaic()
            return ee.Dictionary({"date": d.format("YYYY-MM-dd"), "share": share_of_cropland(day.select("B4").mask())})
        dates = retry(lambda: ee.List(days).map(per_day).getInfo(), f"{basin} clear dates")
    if not days or not n_before:
        return summarise({}, dates)

    stack = indices(ee, now.median(), "now").addBands(indices(ee, before.median(), "before"))
    stack = stack.select([f"{w}_{i}" for w in ("now", "before") for i in INDICES])
    both = stack.mask().reduce(ee.Reducer.min())
    med = stack.updateMask(both).updateMask(crop).reduceRegion(
        ee.Reducer.median(), region, SCALE_M, maxPixels=1e9, tileScale=4)
    raw = retry(lambda: ee.Dictionary(med).combine({"share": share_of_cropland(both)}).getInfo(),
                     f"{basin} medians")
    return summarise(raw, dates)


def compute(ee, today: dt.date | None = None) -> dict:
    now = dt.datetime.now(dt.timezone.utc)
    win = windows(today or now.date())
    with ThreadPoolExecutor(len(BASINS)) as pool:
        res = dict(zip(BASINS, pool.map(lambda b: basin_conditions(ee, b, win), BASINS)))
    if not any(r["image_dates"] for r in res.values()):
        raise RuntimeError("no Sentinel-2 images found for any basin; keeping the previous file")
    return {"checked": now.isoformat(timespec="seconds"), "window_days": WINDOW_DAYS,
            "windows": win, "basins": res}


def write_json(data: dict, out: Path) -> None:
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, out)


def main() -> None:
    import ee
    import google.auth
    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/earthengine",
                                           "https://www.googleapis.com/auth/cloud-platform"])
    ee.Initialize(creds, project=os.environ["GCP_PROJECT_ID"])
    data = compute(ee)
    write_json(data, Path(__file__).with_name("live.json"))
    print(json.dumps(data["basins"], indent=1))


if __name__ == "__main__":
    main()
