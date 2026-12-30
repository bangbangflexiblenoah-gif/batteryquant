"""Build paired tables and a self-contained bilingual wind forecast value explorer."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from batteryquant.wind_value import FAMILIES, day_pairs, summarise  # noqa: E402


def build(folder: Path):
    info = json.loads((folder / "run_info.json").read_text(encoding="utf8"))
    bt = pd.read_csv(folder / "backtest.csv", parse_dates=["delivery_date"])
    errors = pd.read_csv(folder / "errors.csv", parse_dates=["delivery_date"])
    dates = pd.date_range(info["first_day"], info["last_day"])
    if info["market"] != "GB" or len(dates) != info["common_days"]:
        raise ValueError("expected an unbroken GB run")
    for frame in (bt, errors):
        if not pd.DatetimeIndex(frame.delivery_date.unique()).sort_values().equals(dates):
            raise ValueError("delivery dates do not match the run")
    data = {"hashes": {}, "panels": [], "assets": info["batteries"]}
    for name in ("run_info.json", "backtest.csv", "errors.csv"):
        # Match the LF bytes in a public checkout even if the generator wrote CRLF.
        canonical = (folder / name).read_bytes().replace(b"\r\n", b"\n")
        data["hashes"][name] = hashlib.sha256(canonical).hexdigest()
    rows = []
    for family in FAMILIES:
        for battery, settings in info["batteries"].items():
            if settings["power_mw"] != 1 or settings["round_trip_eff"] != 0.88:
                raise ValueError("review labels for new battery specification")
            paired = day_pairs(errors, bt, dates, family, battery)
            for label, (start, end) in info["periods"].items():
                part = paired.loc[start:end]
                if len(part) != info["days_by_period"][label]:
                    raise ValueError("inconsistent window length")
                metrics = dict(period=label, model=family, battery=battery, **summarise(part))
                rows.append(metrics)
                # Send original daily numbers. The browser computes differences independently.
                values = part[["mae_base", "mae_wind", "net_base", "net_wind", "perfect"]]
                data["panels"].append(dict(stats=metrics, start=part.index[0].date().isoformat(),
                                           values=values.to_numpy().tolist()))
    return pd.DataFrame(rows), data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/GB")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--table-only", action="store_true")
    args = parser.parse_args()
    table, data = build(args.results)
    outputs = {args.results / "wind_value.csv": table.to_csv(index=False, float_format="%.6f", lineterminator="\n")}
    if not args.table_only:
        case = pd.read_csv(args.results / "replay_2026-01-01.csv")
        anchor = next(p for p in data["panels"] if p["stats"]["model"] == "ridge"
                      and p["stats"]["battery"] == "2h_deg10" and p["start"] == "2026-01-01")
        if case.local_hour.tolist() != list(range(24)) or not case.delivery_date.eq(anchor["start"]).all():
            raise ValueError("unexpected replay day")
        for i, side in enumerate(("base", "wind")):
            if abs(case[side + "_net_gbp"].sum() - anchor["values"][0][i + 2]) > .01:
                raise ValueError("daily replay mismatch")
        data["replay"] = case.to_dict("records")
        template = (ROOT / "scripts/wind_page.html").read_text(encoding="utf8")
        payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
        if template.count("__STUDY__") != 1:
            raise ValueError("unexpected page template")
        outputs[ROOT / "docs/wind-value.html"] = template.replace("__STUDY__", payload)
    for path, text in outputs.items():
        if args.check:
            if path.read_text(encoding="utf8") != text:
                raise ValueError(f"outdated output {path.name}")
        else:
            path.write_text(text, encoding="utf8", newline="\n")
    print(table.query("battery == '2h_deg10'").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
