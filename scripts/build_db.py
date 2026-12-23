"""Load the cleaned prices (and results, if present) into a local DuckDB file for SQL exploration.

    python scripts/build_db.py            # writes data/batteryquant.duckdb (git-ignored)
    python scripts/build_db.py --sql sql/daily_spreads.sql

The database is a convenience copy. The Python pipeline reads the raw CSVs directly,
so the numbers in results/ never depend on this file.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import duckdb

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from batteryquant.data import load_gb_exogenous, load_market  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sql", help="run a .sql file after loading and print the result")
    a = ap.parse_args()
    db = ROOT / "data" / "batteryquant.duckdb"
    con = duckdb.connect(str(db))
    prices = __import__("pandas").concat([load_market("GB"), load_market("DE")])
    con.execute("CREATE OR REPLACE TABLE prices AS SELECT * FROM prices")
    try:
        wind = load_gb_exogenous()
        con.execute("CREATE OR REPLACE TABLE gb_wind_forecast AS SELECT * FROM wind")
    except FileNotFoundError:
        pass
    for market in ("GB", "DE"):
        res = ROOT / "results" / market
        for name in ("backtest", "errors"):
            f = res / f"{name}.csv"
            if f.exists():
                con.execute(f"CREATE OR REPLACE TABLE {name}_{market.lower()} AS SELECT * FROM read_csv_auto('{f.as_posix()}')")
    print(con.execute("SELECT market, count(*) AS hours, min(delivery_date) AS first_day, max(delivery_date) AS last_day FROM prices GROUP BY 1").df())
    if a.sql:
        print(con.execute(pathlib.Path(a.sql).read_text(encoding="utf-8")).df().to_string(index=False))
    con.close()
    print("wrote", db)


if __name__ == "__main__":
    main()
