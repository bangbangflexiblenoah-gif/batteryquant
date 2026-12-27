"""The hand-picked day is a worked example, not a typical-day estimate."""
from pathlib import Path
import sys

import duckdb
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from replay_day import replay  # noqa: E402


@pytest.mark.parametrize("date, count", [("2025-03-30", 23), ("2025-10-26", 25), ("2026-01-01", 24)])
def test_reconcile(date, count):
    frame = replay(date, "ridge", "2h_deg10")
    assert len(frame) == count
    assert frame.start_utc.is_unique
    assert frame.base_end_soc_mwh.iloc[-1] == pytest.approx(1)
    assert frame.wind_end_soc_mwh.iloc[-1] == pytest.approx(1)
    assert np.allclose(frame.wind_net_gbp - frame.base_net_gbp, frame.difference_gbp)
    if date == "2026-01-01":
        saved = pd.read_csv(ROOT / "results/GB/replay_2026-01-01.csv")
        np.testing.assert_allclose(saved.difference_gbp, frame.difference_gbp, atol=0.00001)
        assert frame.difference_gbp.sum() == pytest.approx(-97.55756, abs=1e-5)
        assert frame.loc[17, "difference_gbp"] == pytest.approx(-75.49)


def test_sql_matches_python(monkeypatch):
    monkeypatch.chdir(ROOT)
    sql = (ROOT / "sql/wind_value.sql").read_text(encoding="utf8")
    table = pd.read_csv(ROOT / "results/GB/wind_value.csv")
    with duckdb.connect(":memory:") as db:
        for year, n, unique, better, paradox, total, daily, median in db.execute(sql).fetchall():
            row = table.query("battery == '2h_deg10' and model == 'ridge' and period.str.endswith(@yearstr)",
                              local_dict={"yearstr": str(year)}, engine="python").iloc[0]
            assert (n, unique, better, paradox) == (row.days, row.days, row.days_lower_mae, row.accuracy_only)
            np.testing.assert_allclose([total, daily, median], [row.sum_gbp, row.mean_gbp_day, row.median_gbp_day],
                                       atol=0.00501)
