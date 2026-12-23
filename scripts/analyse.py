"""Step 3: turn results/<market>/*.csv into tables, figures and a JSON summary.

    python scripts/analyse.py GB

Questions answered (findings are in README.md). 2025 chose the model settings and 2026 is held
out, so tables that rank or score models are split by year:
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
    """Percentile 95% interval for mean(a-b) per day, resampling 7-day blocks of consecutive days
    (moving-block bootstrap, not bias-corrected)."""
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
    # permutation p-value (exact, all orderings) and partial rank correlation of MAE with
    # capture after controlling for the within-day hour-rank correlation (review item a)
    import itertools
    a1x = {}
    for per, t in tables.items():
        tt = t[t.model != "perfect"].reset_index(drop=True)
        rk = tt[["mae", "capture", "spearman"]].rank()
        obs = rk["mae"].corr(rk["capture"])
        perms = [np.corrcoef(rk["mae"].to_numpy(), np.array(p))[0, 1] for p in itertools.permutations(rk["capture"].to_numpy())]
        pval = float(np.mean(np.abs(perms) >= abs(obs) - 1e-12))
        r_mc, r_ms, r_cs = obs, rk["mae"].corr(rk["spearman"]), rk["capture"].corr(rk["spearman"])
        partial = (r_mc - r_ms * r_cs) / np.sqrt(max(1e-12, (1 - r_ms ** 2) * (1 - r_cs ** 2)))
        a1x[per] = {"n_models": len(tt), "spearman_mae_capture": float(obs), "perm_p_two_sided": pval,
                    "spearman_hourrank_capture": float(r_cs), "partial_mae_capture_given_hourrank": float(partial)}
    out["a1_extra"] = a1x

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
    # review item b: within-model R2 only, two-variable fit, unscaled regret, drop flat days
    def ols_r2(cols, y):
        Xm = np.column_stack([np.ones(len(y))] + cols)
        beta, *_ = np.linalg.lstsq(Xm, y, rcond=None)
        resid = y - Xm @ beta
        return float(1 - resid.var() / y.var())
    a2x = []
    for m in models:
        jj = j[(j["forecast"] == m)].dropna(subset=["spearman"])
        for label, sub in (("all days", jj), ("top 90% spread", jj[jj["actual_spread"] >= jj["actual_spread"].quantile(0.1)]),
                           ("2025 only", jj[jj["period"] == "dev_2025"]), ("2026 only", jj[jj["period"] == "test_2026"])):
            rel = (sub["regret"] / sub["actual_spread"]).to_numpy()
            a2x.append({"model": m, "days": label, "n": len(sub),
                        "r2rel_rank": ols_r2([sub["one_minus_spearman"].to_numpy()], rel),
                        "r2rel_mae": ols_r2([sub["mae"].to_numpy()], rel),
                        "r2rel_shape": ols_r2([sub["shape_mae"].to_numpy()], rel),
                        "r2rel_rank_plus_shape": ols_r2([sub["one_minus_spearman"].to_numpy(), sub["shape_mae"].to_numpy()], rel),
                        "r2abs_rank": ols_r2([sub["one_minus_spearman"].to_numpy()], sub["regret"].to_numpy()),
                        "r2abs_mae": ols_r2([sub["mae"].to_numpy()], sub["regret"].to_numpy())})
    a2x = pd.DataFrame(a2x)
    a2x.to_csv(res / "a2_within_model.csv", index=False, float_format="%.4f")
    out["a2_within_model"] = a2x.to_dict(orient="records")
    out["a2_within_model_median"] = a2x.groupby("days")[[c for c in a2x.columns if c.startswith("r2")]].median().to_dict(orient="index")
    pd.DataFrame(a2).to_csv(res / "a2_metric_vs_regret.csv", index=False, float_format="%.4f")

    # ---------- A3: synthetic equal-MAE experiment ----------
    syn_path = res / "synthetic.csv.gz"
    if syn_path.exists():
        syn = pd.read_csv(syn_path)
        per_seed = syn.groupby(["battery", "structure", "target_mae", "seed"]).agg(
            net=("net", "sum"), pf=("pf_net", "sum"), cycles=("cycles", "mean"), achieved_mae=("achieved_mae", "first")).reset_index()
        per_seed["capture"] = per_seed["net"] / per_seed["pf"]
        s3 = per_seed.groupby(["battery", "structure", "target_mae"]).agg(
            capture=("capture", "mean"), capture_min=("capture", "min"), capture_max=("capture", "max"),
            cycles=("cycles", "mean"), seeds=("seed", "nunique"), achieved_mae=("achieved_mae", "mean")).reset_index()
        s3.to_csv(res / "a3_synthetic_capture.csv", index=False, float_format="%.4f")
        out["a3_synthetic"] = s3.to_dict(orient="records")
        s = s3
        fig_a3, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
        for ax, bname in zip(axes, ["2h_deg0", "2h_deg10", "2h_deg20"]):
            for k, mk in zip(["level", "ar1", "noise", "damped", "timing"], "o^sDv"):
                q = s3[(s3.battery == bname) & (s3.structure == k)]
                if q.empty:
                    continue
                ax.errorbar(q["achieved_mae"], 100 * q["capture"],
                            yerr=[100 * (q["capture"] - q["capture_min"]), 100 * (q["capture_max"] - q["capture"])],
                            marker=mk, capsize=2, label={"ar1": "AR(1) noise", "noise": "independent noise"}.get(k, k))
            ax.set_title(f"degradation {bname.split('deg')[1]} {cur}/MWh")
            ax.set_xlabel(f"MAE of forecast ({cur}/MWh)")
            ax.axhline(0, color="grey", lw=.6)
            ax.grid(alpha=.3)
        axes[0].set_ylabel("share of perfect-foresight revenue (%)")
        axes[0].legend(title="error structure", fontsize=8)
        fig_a3.suptitle(f"{a.market}: same MAE, different error shape (bars: range over 5 seeds)")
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
    mb = bt[bt["battery"] == MAIN_BATTERY].copy()
    parts, thresholds = [], {}
    for per, g in mb.groupby("period"):                     # threshold set within each year
        sp = spread[spread.index.isin(g["delivery_date"])]
        thr = sp.quantile(0.9)
        g = g.assign(volatile=g["delivery_date"].isin(sp[sp >= thr].index))
        thresholds[per] = {"spread_threshold": float(thr), "n_days": int((sp >= thr).sum())}
        q = g.groupby(["period", "volatile", "forecast"]).agg(net=("net", "sum"), pf=("pf_net", "sum"), days=("net", "size")).reset_index()
        q["share_of_pf_value"] = q["pf"] / q.groupby("forecast")["pf"].transform("sum")
        parts.append(q)
    c_tab = pd.concat(parts)
    c_tab["capture"] = c_tab["net"] / c_tab["pf"]
    c_tab.to_csv(res / "c_volatile_days.csv", index=False, float_format="%.4f")
    out["c_volatile"] = {"by_period": thresholds, "table": c_tab.to_dict(orient="records")}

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
    print("A1 extra:", json.dumps(a1x, indent=1))
    print(a2x.round(3).to_string(index=False))
    print(pd.DataFrame(boots).round(2).to_string(index=False))
    if syn_path.exists():
        print(s3[s3.battery == "2h_deg10"].round(3).to_string(index=False))
    print(c_tab.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
