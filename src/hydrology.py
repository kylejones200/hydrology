"""Hydrology: synthetic hydrograph + NPWGD water-quality context."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import argrelmin
from usgs_npwgd.analytics import ols_fit
from usgs_npwgd.duckdb_io import require_db
from usgs_npwgd.reporting import export_metrics, export_table, log_dataframe
from usgs_npwgd.runner import npwgd_fetch
from usgs_npwgd.project_config import ProjectConfig, load_config

logger = logging.getLogger(__name__)


def load_streamflow(cfg: ProjectConfig) -> pd.DataFrame:
    return pd.read_csv(cfg.data_path("streamflow"), parse_dates=["date"])


def hydrograph_separation(daily: pd.DataFrame, order: int) -> pd.DataFrame:
    q = daily["discharge_cfs"].to_numpy(dtype=float)
    min_idx = argrelmin(q, order=order)[0]
    if min_idx.size == 0:
        return daily.assign(baseflow_cfs=q, quickflow_cfs=0.0)
    sentinel = np.finfo(float).max
    mins = np.full_like(q, sentinel)
    mins[min_idx] = q[min_idx]
    envelope = np.minimum.accumulate(mins)
    base = np.where(np.arange(len(q)) < min_idx[0], q, envelope)
    return daily.assign(baseflow_cfs=base, quickflow_cfs=daily["discharge_cfs"] - base)


def gumbel_quantile(peaks: np.ndarray, return_period: float) -> float:
    loc, scale = stats.gumbel_r.fit(peaks)
    return float(stats.gumbel_r.ppf(1 - 1 / return_period, loc=loc, scale=scale))


def plot_hydrograph(sep: pd.DataFrame, out_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(sep["date"], sep["discharge_cfs"], label="Total discharge")
    ax.plot(sep["date"], sep["baseflow_cfs"], "--", label="Estimated baseflow")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylabel("Discharge (cfs)")
    ax.set_title("Hydrograph separation — synthetic March storm")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def log_water_budget(budget: pd.Series) -> None:
    storage = budget["precip_mm"] - budget["et_mm"] - budget["runoff_mm"]
    logger.info(
        "Water budget (mm): P=%.0f ET=%.0f Q=%.0f dS=%.0f",
        budget["precip_mm"],
        budget["et_mm"],
        budget["runoff_mm"],
        storage,
    )


def main() -> None:
    cfg = load_config(Path(__file__))
    cfg.configure_logging()
    require_db()
    logger.info("=== %s ===", cfg.run.get("title", "Hydrology"))

    daily = load_streamflow(cfg)
    budget = pd.read_csv(cfg.data_path("budget")).iloc[0]
    peaks = pd.read_csv(cfg.data_path("peaks"))["peak_cfs"].to_numpy()
    return_years = float(cfg.param("flood_return_period_years", 100))

    sep = hydrograph_separation(daily, int(cfg.param("argrelmin_order", 1)))
    log_water_budget(budget)
    logger.info("%g-year peak (Gumbel): %.0f cfs", return_years, gumbel_quantile(peaks, return_years))
    qf_frac = sep["quickflow_cfs"].sum() / sep["discharge_cfs"].sum()
    bf_cv = sep["baseflow_cfs"].std() / sep["baseflow_cfs"].mean()
    logger.info("Quickflow fraction: %.1f%% | baseflow CV: %.3f", 100 * qf_frac, bf_cv)

    states = npwgd_fetch(cfg)
    reg = ols_fit(states["mean_pH"], states["mean_TDS"])
    logger.info(
        "Regional OLS mean_pH ~ mean_TDS: slope=%.2e R²=%.3f p=%.2e (n=%d states)",
        reg["slope"],
        reg["r2"],
        reg["p_value"],
        int(reg["n"]),
    )
    export_table(states, cfg.data_dir / "npwgd_tds_by_state.csv", label="NPWGD TDS by state")
    export_metrics(
        {
            "quickflow_fraction_pct": 100 * qf_frac,
            "baseflow_cv": bf_cv,
            "reg_mean_pH_slope": reg["slope"],
            "reg_mean_pH_r2": reg["r2"],
            "flood_100yr_cfs": gumbel_quantile(peaks, return_years),
        },
        cfg.data_dir / "hydrology_analytics.csv",
    )
    log_dataframe("NPWGD produced-water TDS by state", states)
    plot_hydrograph(sep, cfg.output_path("hydrograph"))
    logger.info("Plot saved to %s", cfg.output_path("hydrograph"))


if __name__ == "__main__":
    main()
