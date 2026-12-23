"""Step 3: turn results/<market>/*.csv into tables, figures and a JSON summary.

    python scripts/analyse.py GB

Questions answered (see docs/RESEARCH-QUESTIONS.md):
  A1  Across models, does lower MAE mean more battery revenue?
  A2  Day by day, which error measure explains lost revenue (regret) best?
  A3  At equal MAE, does the *structure* of the error change revenue? (synthetic)
  B   How does the degradation cost change cycling, revenue and the model ranking?
  C   On the most volatile days, do the models still capture value?
Uncertainty: moving-block bootstrap over days (7-day blocks) for revenue differences.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
MAIN_BATTERY = "2h_deg10"
ORDER = ["naive_d7", "median4w", "naive_d1", "ridge", "lgbm", "ridge_exo", "lgbm_exo"]
LABEL = {"naive_d7": "Same hour last week", "median4w": "Median of 4 weeks", "naive_d1": "Yesterday",
         "ridge": "Ridge (per hour)", "lgbm": "LightGBM", "ridge_exo": "Ridge + wind fc", "lgbm_exo": "LightGBM + wind fc",
         "perfect": "Perfect foresight"}
CURRENCY = {"GB": "£", "DE": "€"}


def period_of(d: pd.Series) -> pd.Series:
    return np.where(d.dt.year == 2025, "dev_2025", "test_2026")


def block_bootstrap_diff(a: np.ndarray, b: np.ndarray, block=7, n=4000, seed=5):
    """95% interval for mean(a-b) per day, resampling 7-day blocks of consecutive days."""
    d = a - b
    T = len(d)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(T / block))
    starts = rng.integers(0, T - block + 1, size=(n, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n, -1)[:, :T]
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def r2(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return np.nan
    return float(np.corrcoef(x[m], y[m])[0, 1] ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("market", choices=["GB", "DE"])
    a = ap.parse_args()
    res = ROOT / "results" / a.market
    fig = res / "figures"
    fig.mkdir(exist_ok=True)
    cur = CURRENCY[a.market]
    bt = pd.read_csv(res / "backtest.csv", parse_dates=["delivery_date"])
    err = pd.read_csv(res / "errors.csv", parse_dates=["delivery_date"])
    bt["period"] = period_of(bt["delivery_date"])
    err["period"] = period_of(err["delivery_date"])
    models = [m for m in ORDER if m in err["forecast"].unique()]
    out = {"market": a.market, "currency": cur, "main_battery": MAIN_BATTERY}

    # ---------- A1: model table per period ----------
    tables = {}
    for per, b in bt.groupby("period"):
        e = err[err["period"] == per]
        rows = []
        for m in models + ["perfect"]:
            bb = b[(b["battery"] == MAIN_BATTERY) & (b["forecast"] == m)]
            ee = e[e["forecast"] == m]
            days = len(bb)
            rows.append({
                "model": m, "days": days,
                "mae": ee["mae"].mean() if len(ee) else 0.0,
                "rmse": float(np.sqrt((ee["rmse"] ** 2).mean())) if len(ee) else 0.0,
                "shape_mae": ee["shape_mae"].mean() if len(ee) else 0.0,
                "spearman": ee["spearman"].mean() if len(ee) else 1.0,
                "spread_err": ee["spread_err"].mean() if len(ee) else 0.0,
                "net_per_mw_year": bb["net"].sum() / days * 365,
                "capture": bb["net"].sum() / bb["pf_net"].sum(),
                "cycles_per_day": bb["cycles"].mean(),
                "losing_days": int((bb["net"] < -1e-6).sum()),
            })
        t = pd.DataFrame(rows)
        tables[per] = t
        t.to_csv(res / f"table_models_{per}.csv", index=False, float_format="%.4f")
    out["tables"] = {k: v.to_dict(orient="records") for k, v in tables.items()}

    out["a1_rank_corr_mae_vs_capture"] = {
        per: float(pd.Series(t[t.model != "perfect"]["mae"]).corr(pd.Series(t[t.model != "perfect"]["capture"]), method="spearman"))
        for per, t in tables.items()}
    # does the MAE-selected model also earn the most? (per period)
    out["a1_best_by_mae_vs_best_by_revenue"] = {
        per: {"best_mae": t[t.model != "perfect"].sort_values("mae").iloc[0]["model"],
              "best_revenue": t[t.model != "perfect"].sort_values("net_per_mw_year", ascending=False).iloc[0]["model"]}
        for per, t in tables.items()}

    # paired block bootstrap: each model vs 'naive_d1' and best two learned models vs each other
    main = bt[bt["battery"] == MAIN_BATTERY].pivot_table(index="delivery_date", columns="forecast", values="net")
    boots = []
    for per in ("dev_2025", "test_2026"):
        sub = main[period_of(main.index.to_series()) == per]
        for m in models:
            if m == "naive_d1":
                continue
            mean, lo, hi = block_bootstrap_diff(sub[m].to_numpy(), sub["naive_d1"].to_numpy())
            boots.append({"period": per, "model": m, "vs": "naive_d1", "mean_diff_per_day": mean, "lo95": lo, "hi95": hi,
                          "per_mw_year": mean * 365})
    out["bootstrap_vs_yesterday"] = boots
    pd.DataFrame(boots).to_csv(res / "bootstrap_vs_yesterday.csv", index=False, float_format="%.4f")

    # ---------- A2: which daily error metric explains daily regret? ----------
    reg = bt[(bt["battery"] == MAIN_BATTERY) & (bt["forecast"] != "perfect")][["delivery_date", "forecast", "regret", "pf_net"]]
    j = reg.merge(err, on=["delivery_date", "forecast"])
    j["abs_spread_err"] = j["spread_err"].abs()
    j["one_minus_spearman"] = 1 - j["spearman"]
    metrics = ["mae", "rmse", "shape_mae", "one_minus_spearman", "abs_spread_err"]
    a2 = []
    for m in models + ["all"]:
        jj = j if m == "all" else j[j["forecast"] == m]
        rel = jj["regret"] / jj["actual_spread"].clip(lower=1)
        a2.append({"model": m, **{f"r2_{k}": r2(jj[k].to_numpy(), jj["regret"].to_numpy()) for k in metrics},
                   **{f"r2rel_{k}": r2(jj[k].to_numpy(), rel.to_numpy()) for k in metrics}})
    out["a2_r2_daily_regret"] = a2
    pd.DataFrame(a2).to_csv(res / "a2_metric_vs_regret.csv", index=False, float_format="%.4f")

    # ---------- A3: synthetic equal-MAE experiment ----------
    syn_path = res / "synthetic.csv"
    if syn_path.exists():
        syn = pd.read_csv(syn_path)
        s = syn.groupby(["battery", "structure", "target_mae"]).agg(net=("net", "sum"), pf=("pf_net", "sum"), cycles=("cycles", "mean")).reset_index()
        s["capture"] = s["net"] / s["pf"]
        s.to_csv(res / "a3_synthetic_capture.csv", index=False, float_format="%.4f")
        out["a3_synthetic"] = s.to_dict(orient="records")
        fig_a3, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
        for ax, bname in zip(axes, ["2h_deg0", "2h_deg10", "2h_deg20"]):
            for k, mk in zip(["level", "noise", "damped", "timing"], "osD^"):
                q = s[(s.battery == bname) & (s.structure == k)]
                ax.plot(q["target_mae"], 100 * q["capture"], marker=mk, label=k)
            ax.set_title(f"degradation {bname.split('deg')[1]} {cur}/MWh")
            ax.set_xlabel(f"MAE of forecast ({cur}/MWh)")
            ax.grid(alpha=.3)
        axes[0].set_ylabel("share of perfect-foresight revenue (%)")
        axes[0].legend(title="error structure")
        fig_a3.suptitle(f"{a.market}: same MAE, different error shape, different revenue")
        fig_a3.tight_layout()
        fig_a3.savefig(fig / "a3_synthetic.png", dpi=150)
        fig_a3.savefig(fig / "a3_synthetic.svg")
        plt.close(fig_a3)

    # ---------- B: degradation sweep ----------
    deg = bt[bt["battery"].str.startswith("2h_deg")].copy()
    deg["k"] = deg["battery"].str.replace("2h_deg", "").astype(float)
    b_tab = deg.groupby(["period", "k", "forecast"]).agg(net=("net", "sum"), pf=("pf_net", "sum"), cycles=("cycles", "mean"), days=("net", "size")).reset_index()
    b_tab["net_per_mw_year"] = b_tab["net"] / b_tab["days"] * 365
    b_tab["capture"] = b_tab["net"] / b_tab["pf"]
    b_tab.to_csv(res / "b_degradation.csv", index=False, float_format="%.4f")
    out["b_degradation"] = b_tab.to_dict(orient="records")
    dur = bt[bt["battery"].isin(["1h_deg10", "2h_deg10", "4h_deg10"])].groupby(["period", "battery", "forecast"]).agg(
        net=("net", "sum"), pf=("pf_net", "sum"), days=("net", "size"), cycles=("cycles", "mean")).reset_index()
    dur["capture"] = dur["net"] / dur["pf"]
    dur["net_per_mw_year"] = dur["net"] / dur["days"] * 365
    dur.to_csv(res / "b_duration.csv", index=False, float_format="%.4f")
    out["b_duration"] = dur.to_dict(orient="records")

    # ---------- C: volatile days ----------
    spread = err.drop_duplicates("delivery_date").set_index("delivery_date")["actual_spread"]
    thr = spread.quantile(0.9)
    vol_days = spread[spread >= thr].index
    mb = bt[bt["battery"] == MAIN_BATTERY].copy()
    mb["volatile"] = mb["delivery_date"].isin(vol_days)
    c_tab = mb.groupby(["volatile", "forecast"]).agg(net=("net", "sum"), pf=("pf_net", "sum"), days=("net", "size")).reset_index()
    c_tab["capture"] = c_tab["net"] / c_tab["pf"]
    c_tab["share_of_pf_value"] = c_tab["pf"] / c_tab.groupby("forecast")["pf"].transform("sum")
    c_tab.to_csv(res / "c_volatile_days.csv", index=False, float_format="%.4f")
    out["c_volatile"] = {"spread_threshold": float(thr), "n_days": int(len(vol_days)), "table": c_tab.to_dict(orient="records")}

    # ---------- figures ----------
    for per, t in tables.items():
        tt = t[t.model != "perfect"]
        f, ax = plt.subplots(figsize=(6.2, 4.2))
        ax.scatter(tt["mae"], 100 * tt["capture"], s=60, color="#2f6b9a")
        for _, r in tt.iterrows():
            ax.annotate(LABEL.get(r["model"], r["model"]), (r["mae"], 100 * r["capture"]), textcoords="offset points", xytext=(5, 4), fontsize=8)
        ax.set_xlabel(f"mean daily MAE ({cur}/MWh)  - lower is more accurate")
        ax.set_ylabel("share of perfect-foresight revenue (%)")
        ax.set_title(f"{a.market} {per.replace('_', ' ')}: accuracy vs value (2 h, {cur}10/MWh wear)")
        ax.grid(alpha=.3)
        f.tight_layout()
        f.savefig(fig / f"a1_mae_vs_capture_{per}.png", dpi=150)
        f.savefig(fig / f"a1_mae_vs_capture_{per}.svg")
        plt.close(f)

    f, ax = plt.subplots(figsize=(6.2, 4.2))
    for m in ["perfect", "lgbm_exo" if "lgbm_exo" in models else "lgbm", "ridge", "naive_d1"]:
        q = b_tab[(b_tab.forecast == m)].groupby("k")[["net", "days"]].sum()
        ax.plot(q.index, q["net"] / q["days"] * 365 / 1000, marker="o", label=LABEL[m])
    ax.set_xlabel(f"degradation cost ({cur} per MWh discharged)")
    ax.set_ylabel(f"net revenue (k{cur} per MW-year)")
    ax.set_title(f"{a.market}: wear cost lowers revenue, 2025-2026, 2 h battery")
    ax.legend()
    ax.grid(alpha=.3)
    f.tight_layout()
    f.savefig(fig / "b_degradation.png", dpi=150)
    f.savefig(fig / "b_degradation.svg")
    plt.close(f)

    (res / "summary.json").write_text(json.dumps(out, indent=2, default=float) + "\n", encoding="utf-8")
    for per, t in tables.items():
        print("\n", per)
        print(t.round(3).to_string(index=False))
    print("\nA1 rank corr MAE vs capture:", out["a1_rank_corr_mae_vs_capture"])
    print("A1 best:", out["a1_best_by_mae_vs_best_by_revenue"])
    print(pd.DataFrame(a2).round(3).to_string(index=False))
    print(pd.DataFrame(boots).round(2).to_string(index=False))
    if syn_path.exists():
        print(s[s.battery == "2h_deg10"].round(3).to_string(index=False))
    print(c_tab.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
