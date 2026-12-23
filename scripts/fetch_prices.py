"""Download day-ahead price snapshots from public sources and record provenance.

Usage:
    python scripts/fetch_prices.py gb          # LCCC IMRP actuals (GB, hourly, OGL v3.0)
    python scripts/fetch_prices.py de          # Energy-Charts / SMARD DE-LU day-ahead (CC BY 4.0)
    python scripts/fetch_prices.py elexon      # Elexon BMRS national wind forecast (WINDFOR) as published by
                                               # 08:00 UTC on D-1, for every delivery day D (GB exogenous input)
    python scripts/fetch_prices.py all

Each run writes a raw CSV into data/raw/ and a JSON manifest next to it with the
source URL, retrieval time (UTC), row count, SHA-256 and licence text. Raw files
are never edited by hand; every later step reads them through batteryquant.data.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import pathlib
import time

import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
UA = {"User-Agent": "batteryquant-research-fetch/0.1"}

GB_RESOURCE = "d0e58993-d8b2-4ab5-90e0-518b1e7b2f1e"
GB_API = "https://dp.lowcarboncontracts.uk/api/3/action/datastore_search"
GB_META = "https://dp.lowcarboncontracts.uk/api/3/action/package_show?id=imrp-actuals"
DE_API = "https://api.energy-charts.info/price"


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_manifest(csv_path: pathlib.Path, info: dict) -> None:
    info = dict(info)
    info["file"] = csv_path.name
    info["sha256"] = _sha256(csv_path)
    info["retrieved_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    csv_path.with_suffix(".manifest.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def fetch_gb() -> pathlib.Path:
    """Page through the CKAN DataStore (the CSV dump URL returns 403 to scripts)."""
    meta = requests.get(GB_META, headers=UA, timeout=60).json()["result"]
    rows, offset, limit = [], 0, 32000
    while True:
        r = requests.get(GB_API, params={"resource_id": GB_RESOURCE, "limit": limit, "offset": offset, "sort": "_id asc"}, headers=UA, timeout=120)
        r.raise_for_status()
        batch = r.json()["result"]["records"]
        rows += batch
        if len(batch) < limit:
            break
        offset += limit
        time.sleep(1)
    out = RAW / "gb_imrp_actuals.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["imrp_date", "settlement_period", "imrp_gbp_per_mwh"])
        for rec in rows:
            w.writerow([rec["IMRP_Date"][:10], int(rec["Settlement_Period"]), rec["IMRP_Amount"]])
    _write_manifest(out, {
        "market": "GB",
        "series": "Intermittent Market Reference Price (IMRP) actuals, hourly",
        "publisher": "Low Carbon Contracts Company (LCCC)",
        "source_api": f"{GB_API}?resource_id={GB_RESOURCE}",
        "dataset_page": "https://dp.lowcarboncontracts.uk/dataset/imrp-actuals",
        "description_from_publisher": meta.get("notes", "").strip(),
        "licence": meta.get("license_title"),
        "attribution": "Contains public sector information licensed under the Open Government Licence v3.0. Source: Low Carbon Contracts Company, IMRP actuals.",
        "rows": len(rows),
        "unit": "GBP/MWh",
    })
    return out


def fetch_de(start_year: int = 2022, end_date: str | None = None) -> pathlib.Path:
    end_date = end_date or dt.date.today().isoformat()
    stamps, prices, licence = [], [], None
    year = start_year
    while True:
        s = f"{year}-01-01"
        e = min(f"{year}-12-31", end_date)
        if s > end_date:
            break
        for attempt in range(6):
            r = requests.get(DE_API, params={"bzn": "DE-LU", "start": s, "end": e}, headers=UA, timeout=120)
            if r.status_code not in (429, 502, 503, 504):
                break
            time.sleep(10 * 2 ** attempt)
        r.raise_for_status()
        d = r.json()
        licence = d.get("license_info")
        stamps += d["unix_seconds"]
        prices += d["price"]
        year += 1
        time.sleep(1)
    out = RAW / "de_lu_day_ahead.csv"
    seen = set()
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["start_utc", "eur_per_mwh"])
        for t, p in zip(stamps, prices):
            if t in seen:
                continue
            seen.add(t)
            w.writerow([dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "" if p is None else p])
    _write_manifest(out, {
        "market": "DE-LU",
        "series": "Day-ahead auction price, bidding zone DE-LU (hourly until 2025-09-30, 15-minute from 2025-10-01)",
        "publisher": "Bundesnetzagentur | SMARD.de, served by Fraunhofer ISE Energy-Charts API",
        "source_api": f"{DE_API}?bzn=DE-LU",
        "licence": licence,
        "attribution": "Day-ahead prices: Bundesnetzagentur | SMARD.de (CC BY 4.0), via Energy-Charts (Fraunhofer ISE).",
        "rows": len(seen),
        "unit": "EUR/MWh",
    })
    return out


ELEXON = "https://data.elexon.co.uk/bmrs/api/v1"


def _get_json(url, params, tries=6):
    for attempt in range(tries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=60)
            if r.status_code == 200:
                return r.json()
        except requests.RequestException:
            pass
        time.sleep(3 * 2 ** attempt)
    raise RuntimeError(f"failed: {url} {params}")


def fetch_elexon(start: str = "2022-11-01", end: str | None = None) -> pathlib.Path:
    """For each delivery day D, ask for the latest forecast published at or before
    08:00 UTC on D-1 (09:00 UK in summer, 08:00 in winter; earlier than the GB
    day-ahead auctions, which close at 09:20 and 09:50 UK time) and keep the rows for D.
    """
    end = end or (dt.date.today() - dt.timedelta(days=1)).isoformat()
    out = RAW / "gb_elexon_forecasts_d1_0800utc.csv"
    done = set()
    if out.exists():
        with out.open(encoding="utf-8") as f:
            done = {row["delivery_date"] for row in csv.DictReader(f)}
    new = not out.exists()
    with out.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["delivery_date", "settlement_period", "start_utc", "series", "mw", "publish_utc"])
        todo = [d for d in pd_date_range(start, end) if d not in done]

        def one(d):
            asof = (dt.date.fromisoformat(d) - dt.timedelta(days=1)).isoformat() + "T08:00Z"
            data = _get_json(ELEXON + "/forecast/generation/wind/history", {"publishTime": asof, "format": "json"})["data"]
            return d, [r for r in data if r["settlementDate"] == d and r.get("generation") is not None]

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=8) as ex:
            for i, (d, recs) in enumerate(ex.map(one, todo)):
                for rec in recs:
                    w.writerow([d, rec["settlementPeriod"], rec["startTime"], "wind", rec["generation"], rec["publishTime"]])
                f.flush()
                if i % 100 == 0:
                    print("elexon", d, flush=True)
    _write_manifest(out, {
        "market": "GB", "series": "Elexon BMRS WINDFOR national wind generation forecast (hourly, MW), latest publication at or before 08:00 UTC on D-1",
        "publisher": "Elexon (BMRS), Insights Solution API",
        "source_api": ELEXON + "/forecast/generation/wind/history?publishTime=<D-1>T08:00Z",
        "note": "Day-ahead demand forecast history was checked but publications before 08:00 UTC on D-1 only cover about 10 of the 48 periods of D, so demand is not used.",
        "licence": "BMRS data, Elexon licence terms (https://www.elexon.co.uk/data/balancing-mechanism-reporting-agent/copyright-licence-bmrs-data/)",
        "attribution": "Contains BMRS data © Elexon Limited copyright and database right.",
        "unit": "MW",
    })
    return out


def pd_date_range(start: str, end: str):
    d0, d1 = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    while d0 <= d1:
        yield d0.isoformat()
        d0 += dt.timedelta(days=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("market", choices=["gb", "de", "elexon", "all"])
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    if a.market in ("gb", "all"):
        print("GB ->", fetch_gb())
    if a.market in ("de", "all"):
        print("DE ->", fetch_de())
    if a.market in ("elexon", "all"):
        print("Elexon ->", fetch_elexon())


if __name__ == "__main__":
    main()
