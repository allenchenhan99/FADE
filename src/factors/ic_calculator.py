"""
Factor IC (Information Coefficient) and ICIR computation for FADE project.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"


# ── Core IC computation ──────────────────────────────────────────────────────

def compute_ic(
    factor_scores: pd.Series,
    forward_returns: pd.Series,
) -> float:
    """Compute Spearman rank IC between factor scores and forward returns.

    Args:
        factor_scores: Cross-sectional factor scores indexed by ticker.
        forward_returns: Forward returns over horizon, indexed by ticker.

    Returns:
        Spearman rank correlation (IC).
    """
    common = factor_scores.index.intersection(forward_returns.index)
    if len(common) < 30:
        return np.nan
    ic, _ = stats.spearmanr(factor_scores.loc[common], forward_returns.loc[common])
    return ic


def compute_rolling_ic(
    factor_scores_df: pd.DataFrame,
    prices: pd.DataFrame,
    factor_name: str,
    horizon: int = 1,
) -> pd.DataFrame:
    """Compute monthly IC time series for a single factor.

    Args:
        factor_scores_df: DataFrame with columns [ticker, date, factor_name, factor_score].
        prices: Daily price DataFrame (tickers as columns).
        factor_name: Which factor to compute IC for.
        horizon: Forward return horizon in months.

    Returns:
        DataFrame with columns [date, ic, n_stocks].
    """
    # Filter to this factor
    fs = factor_scores_df[factor_scores_df["factor_name"] == factor_name].copy()
    fs["date"] = pd.to_datetime(fs["date"])

    # Monthly prices for forward return computation
    monthly_prices = prices.resample("ME").last()
    monthly_dates = monthly_prices.index

    records = []
    for date in sorted(fs["date"].unique()):
        # Get factor scores for this date
        scores_at_date = fs[fs["date"] == date].set_index("ticker")["factor_score"]

        # Find forward return end date
        date_pos = monthly_dates.get_indexer([date], method="nearest")[0]
        fwd_pos = date_pos + horizon
        if fwd_pos >= len(monthly_dates):
            continue

        fwd_date = monthly_dates[fwd_pos]
        # Forward returns
        fwd_ret = monthly_prices.iloc[fwd_pos] / monthly_prices.iloc[date_pos] - 1
        fwd_ret = fwd_ret.dropna()

        ic = compute_ic(scores_at_date, fwd_ret)
        records.append({
            "date": date,
            "ic": ic,
            "n_stocks": len(scores_at_date.index.intersection(fwd_ret.index)),
            "is_ff_proxy": False,
        })

    return pd.DataFrame(records)


def compute_rolling_icir(ic_series: pd.Series, window: int = 36) -> pd.Series:
    """Compute rolling ICIR = rolling_mean(IC) / rolling_std(IC).

    Args:
        ic_series: IC time series indexed by date.
        window: Rolling window in months.

    Returns:
        ICIR time series.
    """
    rolling_mean = ic_series.rolling(window, min_periods=window // 2).mean()
    rolling_std = ic_series.rolling(window, min_periods=window // 2).std()
    return rolling_mean / rolling_std


# ── FF-based factor IC proxy ────────────────────────────────────────────────

def compute_ff_factor_ic_proxy(
    ff_factor_scores: pd.DataFrame,
    factor_name: str,
    window: int = 36,
) -> pd.DataFrame:
    """For FF-based factors (no cross-sectional scores), use rolling mean
    factor return as an IC-like proxy signal.

    Unlike price-based IC (Spearman correlation, range ~[-0.1, 0.1]),
    FF proxy values are raw rolling mean returns. Their magnitude is NOT
    directly comparable with cross-sectional IC. Downstream analysis
    should treat FF-based and price-based factors separately.

    Returns:
        DataFrame with columns [date, ic, n_stocks, is_ff_proxy].
    """
    fs = ff_factor_scores[ff_factor_scores["factor_name"] == factor_name].copy()
    fs["date"] = pd.to_datetime(fs["date"])
    fs = fs.sort_values("date").set_index("date")

    # Use rolling mean of factor return directly (no artificial normalization)
    ic_proxy = fs["ff_factor_return"].rolling(window, min_periods=window // 2).mean()

    result = pd.DataFrame({
        "date": ic_proxy.index,
        "ic": ic_proxy.values,
        "n_stocks": 0,  # aggregate factor, no cross-section
        "is_ff_proxy": True,
    }).dropna()

    return result


# ── Full pipeline ────────────────────────────────────────────────────────────

def compute_all_ic_series(window: int = 36) -> pd.DataFrame:
    """Compute IC time series for all available factors.

    Returns:
        DataFrame with columns [date, factor_name, ic, n_stocks, horizon].
    """
    from src.utils.data_loader import load_factor_scores, load_equity_returns

    factor_scores = load_factor_scores()
    prices = load_equity_returns()

    # Price-based factors: cross-sectional IC
    price_factors = factor_scores["factor_name"].unique().tolist()
    all_frames = []

    for fname in price_factors:
        print(f"  Computing IC for {fname}...")
        ic_df = compute_rolling_ic(factor_scores, prices, fname, horizon=1)
        ic_df["factor_name"] = fname
        ic_df["horizon"] = 1
        all_frames.append(ic_df)

    # FF-based factors: IC proxy from factor returns
    ff_path = PROCESSED_DIR / "ff_factor_scores.parquet"
    if ff_path.exists():
        ff_scores = pd.read_parquet(ff_path)
        ff_factors = ff_scores["factor_name"].unique().tolist()
        for fname in ff_factors:
            print(f"  Computing IC proxy for {fname}...")
            ic_df = compute_ff_factor_ic_proxy(ff_scores, fname, window=window)
            ic_df["factor_name"] = fname
            ic_df["horizon"] = 1
            all_frames.append(ic_df)

    result = pd.concat(all_frames, ignore_index=True)
    result["date"] = pd.to_datetime(result["date"])
    # Add explicit metric name to avoid ambiguity
    result["metric_name"] = result["is_ff_proxy"].map(
        {False: "spearman_ic", True: "ff_return_signal"}
    )
    return result


def compute_all_icir_series(ic_df: pd.DataFrame, window: int = 36) -> pd.DataFrame:
    """Compute ICIR for all factors from IC DataFrame.

    Returns:
        DataFrame with columns [date, factor_name, icir].
    """
    frames = []
    for fname in ic_df["factor_name"].unique():
        subset = ic_df[ic_df["factor_name"] == fname].sort_values("date").set_index("date")
        icir = compute_rolling_icir(subset["ic"], window=window)
        chunk = icir.reset_index()
        chunk.columns = ["date", "icir"]
        chunk["factor_name"] = fname
        frames.append(chunk)

    return pd.concat(frames, ignore_index=True)


# ── Statistical tests ────────────────────────────────────────────────────────

def run_adf_tests(ic_df: pd.DataFrame) -> pd.DataFrame:
    """Run Augmented Dickey-Fuller test on each factor's IC series.

    Returns:
        DataFrame with ADF results per factor.
    """
    from statsmodels.tsa.stattools import adfuller

    records = []
    for fname in ic_df["factor_name"].unique():
        series = ic_df[ic_df["factor_name"] == fname].sort_values("date")["ic"].dropna()
        if len(series) < 20:
            continue
        result = adfuller(series.values, autolag="AIC")
        records.append({
            "factor_name": fname,
            "adf_statistic": result[0],
            "p_value": result[1],
            "n_lags": result[2],
            "n_obs": result[3],
            "critical_1pct": result[4]["1%"],
            "critical_5pct": result[4]["5%"],
            "critical_10pct": result[4]["10%"],
            "is_stationary_5pct": result[1] < 0.05,
        })

    return pd.DataFrame(records)


# ── Descriptive statistics ───────────────────────────────────────────────────

def compute_descriptive_stats(ic_df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics for each factor's IC series."""
    records = []
    for fname in ic_df["factor_name"].unique():
        s = ic_df[ic_df["factor_name"] == fname]["ic"].dropna()
        if len(s) == 0:
            continue
        records.append({
            "factor_name": fname,
            "mean_ic": s.mean(),
            "median_ic": s.median(),
            "ic_volatility": s.std(),
            "icir": s.mean() / s.std() if s.std() > 0 else np.nan,
            "max_ic": s.max(),
            "min_ic": s.min(),
            "skewness": s.skew(),
            "kurtosis": s.kurtosis(),
            "pct_positive": (s > 0).mean() * 100,
            "n_obs": len(s),
        })

    return pd.DataFrame(records)


# ── Plotting ─────────────────────────────────────────────────────────────────

def plot_ic_time_series(ic_df: pd.DataFrame, window: int = 36):
    """Generate IC time series plots for each factor and a summary plot."""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    factors = ic_df["factor_name"].unique()

    # Per-factor plots
    for fname in factors:
        subset = ic_df[ic_df["factor_name"] == fname].sort_values("date")
        dates = pd.to_datetime(subset["date"])
        ic = subset["ic"].values

        ic_series = pd.Series(ic, index=dates)
        rolling_mean = ic_series.rolling(window, min_periods=window // 2).mean()
        rolling_std = ic_series.rolling(window, min_periods=window // 2).std()

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.bar(dates, ic, alpha=0.3, color="steelblue", width=25, label="Monthly IC")
        ax.plot(dates, rolling_mean, color="navy", linewidth=2,
                label=f"{window}m Rolling Mean")
        ax.fill_between(dates,
                        rolling_mean - rolling_std,
                        rolling_mean + rolling_std,
                        alpha=0.15, color="navy", label="±1 SD")
        ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
        ax.set_title(f"IC Time Series: {fname}")
        ax.set_xlabel("Date")
        ax.set_ylabel("Information Coefficient")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"phase1_ic_{fname}.png", dpi=150)
        plt.close(fig)

    # Summary spaghetti plot
    fig, ax = plt.subplots(figsize=(14, 6))
    for fname in factors:
        subset = ic_df[ic_df["factor_name"] == fname].sort_values("date")
        dates = pd.to_datetime(subset["date"])
        ic_series = pd.Series(subset["ic"].values, index=dates)
        rolling_mean = ic_series.rolling(window, min_periods=window // 2).mean()
        ax.plot(dates, rolling_mean, linewidth=1.5, label=fname)

    ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
    ax.set_title(f"Rolling {window}m Mean IC — All Factors")
    ax.set_xlabel("Date")
    ax.set_ylabel("Rolling Mean IC")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "phase1_ic_summary.png", dpi=150)
    plt.close(fig)

    print(f"Saved {len(factors)} individual + 1 summary plot to {FIGURES_DIR}")


def plot_icir_time_series(icir_df: pd.DataFrame):
    """Plot ICIR evolution for each factor."""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    factors = icir_df["factor_name"].unique()

    fig, ax = plt.subplots(figsize=(14, 6))
    for fname in factors:
        subset = icir_df[icir_df["factor_name"] == fname].sort_values("date")
        dates = pd.to_datetime(subset["date"])
        ax.plot(dates, subset["icir"].values, linewidth=1.5, label=fname)

    ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
    ax.axhline(0.5, color="green", linewidth=0.5, linestyle=":", alpha=0.5)
    ax.axhline(-0.5, color="red", linewidth=0.5, linestyle=":", alpha=0.5)
    ax.set_title("Rolling 36m ICIR — All Factors")
    ax.set_xlabel("Date")
    ax.set_ylabel("ICIR")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "phase1_icir_summary.png", dpi=150)
    plt.close(fig)
    print(f"Saved ICIR plot to {FIGURES_DIR}")


# ── Sensitivity analysis ─────────────────────────────────────────────────────

def sensitivity_analysis(
    factor_name: str,
    ic_df: pd.DataFrame,
    ff_scores: pd.DataFrame | None = None,
    windows: tuple = (12, 24, 36, 48, 60),
) -> pd.DataFrame:
    """Sensitivity analysis across rolling window lengths.

    For price-based factors: IC is fixed (cross-sectional each month),
    sensitivity tests ICIR smoothing window.

    For FF-based factors: IC proxy itself uses a rolling window,
    so sensitivity recomputes the IC proxy with different windows.
    """
    is_ff = False
    subset = ic_df[ic_df["factor_name"] == factor_name].sort_values("date")
    if "is_ff_proxy" in subset.columns:
        is_ff = subset["is_ff_proxy"].any()

    records = []
    for w in windows:
        if is_ff and ff_scores is not None:
            # Recompute IC proxy with this window
            proxy_df = compute_ff_factor_ic_proxy(ff_scores, factor_name, window=w)
            ic_series = proxy_df.set_index("date")["ic"].dropna()
        else:
            ic_series = subset.set_index("date")["ic"].dropna()

        rolling_icir = compute_rolling_icir(ic_series, window=w)
        valid_icir = rolling_icir.dropna()
        records.append({
            "factor_name": factor_name,
            "is_ff_proxy": is_ff,
            "window": w,
            "mean_ic": ic_series.mean(),
            "ic_vol": ic_series.std(),
            "full_sample_icir": ic_series.mean() / ic_series.std() if ic_series.std() > 0 else np.nan,
            "mean_rolling_icir": valid_icir.mean() if len(valid_icir) > 0 else np.nan,
            "std_rolling_icir": valid_icir.std() if len(valid_icir) > 0 else np.nan,
            "n_obs": len(valid_icir),
        })
    return pd.DataFrame(records)


# ── Synthetic data validation ────────────────────────────────────────────────

def validate_on_synthetic() -> dict:
    """Validate IC computation on synthetic data with known parameters."""
    synthetic = pd.read_parquet(PROCESSED_DIR / "synthetic_ic.parquet")

    # The synthetic data has IC values directly — verify statistics
    ic = synthetic["ic"]
    true_A = synthetic["true_A"].iloc[0]
    true_c = synthetic["true_c"].iloc[0]

    # Check that early IC values are close to A + c = 0.06
    early_ic = ic.iloc[:12].mean()
    expected_early = true_A + true_c  # 0.06

    # Check that late IC values are close to c = 0.01
    late_ic = ic.iloc[-12:].mean()
    expected_late = true_c  # 0.01

    result = {
        "early_ic_mean": early_ic,
        "expected_early": expected_early,
        "early_within_ci": abs(early_ic - expected_early) < 0.02,
        "late_ic_mean": late_ic,
        "expected_late": expected_late,
        "late_within_ci": abs(late_ic - expected_late) < 0.02,
        "overall_mean": ic.mean(),
        "overall_std": ic.std(),
        "n_obs": len(ic),
    }
    return result


# ── Survivorship bias check ──────────────────────────────────────────────────

def survivorship_bias_check(ic_df: pd.DataFrame) -> pd.DataFrame:
    """Compare main universe IC with FF factor returns (survivorship-bias-free).

    For each comparable pair, we resample both series to monthly frequency,
    align on month-end dates, and compute rolling correlation.
    """
    from src.utils.data_loader import load_ff_factors

    ff = load_ff_factors()

    comparisons = [
        ("hml", "value_hml", "FF HML vs our value proxy"),
        ("smb", "size_lnprice", "FF SMB vs our size IC"),
        ("mom", "momentum_12_1", "FF Momentum vs our momentum IC"),
    ]

    records = []
    for ff_col, our_factor, desc in comparisons:
        if ff_col not in ff.columns:
            continue

        # FF factor: rolling 36-month mean return
        ff_series = ff[ff_col].copy()
        ff_series.index = pd.to_datetime(ff_series.index)
        ff_rolling = ff_series.rolling(36, min_periods=18).mean()

        # Our factor IC
        our_ic = ic_df[ic_df["factor_name"] == our_factor].sort_values("date").copy()
        if our_ic.empty:
            continue
        our_ic["date"] = pd.to_datetime(our_ic["date"])
        our_ic = our_ic.set_index("date")["ic"]
        our_rolling = our_ic.rolling(36, min_periods=18).mean()

        # Align by resampling both to month-end and joining
        ff_monthly = ff_rolling.resample("ME").last().dropna()
        our_monthly = our_rolling.resample("ME").last().dropna()

        aligned = pd.DataFrame({
            "ff_signal": ff_monthly,
            "our_ic": our_monthly,
        }).dropna()

        if len(aligned) < 12:
            continue

        corr = aligned["ff_signal"].corr(aligned["our_ic"])
        # Rank correlation (more robust)
        rank_corr, _ = stats.spearmanr(aligned["ff_signal"], aligned["our_ic"])

        records.append({
            "factor": our_factor,
            "ff_benchmark": ff_col,
            "description": desc,
            "pearson_corr": corr,
            "spearman_corr": rank_corr,
            "ff_mean": aligned["ff_signal"].mean(),
            "our_mean": aligned["our_ic"].mean(),
            "n_aligned_months": len(aligned),
        })

    return pd.DataFrame(records)


# ── CLI entry point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="FADE IC Calculator")
    parser.add_argument("--compute-ic", action="store_true")
    parser.add_argument("--compute-icir", action="store_true")
    parser.add_argument("--adf-test", action="store_true")
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--validate-synthetic", action="store_true")
    parser.add_argument("--survivorship-check", action="store_true")
    parser.add_argument("--sensitivity", action="store_true")
    parser.add_argument("--plots", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    if args.all or args.compute_ic:
        print("Computing IC series for all factors...")
        ic_df = compute_all_ic_series()
        ic_df.to_parquet(PROCESSED_DIR / "ic_series.parquet", index=False)
        print(f"Saved IC series: {ic_df.shape}")

    if args.all or args.compute_icir:
        ic_df = pd.read_parquet(PROCESSED_DIR / "ic_series.parquet")
        print("Computing ICIR series...")
        icir_df = compute_all_icir_series(ic_df)
        icir_df.to_parquet(PROCESSED_DIR / "icir_series.parquet", index=False)
        print(f"Saved ICIR series: {icir_df.shape}")

    if args.all or args.validate_synthetic:
        print("Validating on synthetic data...")
        result = validate_on_synthetic()
        for k, v in result.items():
            print(f"  {k}: {v}")

    if args.all or args.adf_test:
        ic_df = pd.read_parquet(PROCESSED_DIR / "ic_series.parquet")
        print("Running ADF tests...")
        adf = run_adf_tests(ic_df)
        adf.to_csv(TABLES_DIR / "adf_results.csv", index=False)
        print(adf.to_string(index=False))

    if args.all or args.describe:
        ic_df = pd.read_parquet(PROCESSED_DIR / "ic_series.parquet")
        print("Computing descriptive statistics...")
        desc = compute_descriptive_stats(ic_df)
        desc.to_csv(TABLES_DIR / "ic_descriptive_stats.csv", index=False)
        print(desc.to_string(index=False))

    if args.all or args.sensitivity:
        ic_df = pd.read_parquet(PROCESSED_DIR / "ic_series.parquet")
        ff_path = PROCESSED_DIR / "ff_factor_scores.parquet"
        ff_scores = pd.read_parquet(ff_path) if ff_path.exists() else None
        print("Running sensitivity analysis...")
        frames = []
        for fname in ic_df["factor_name"].unique():
            sa = sensitivity_analysis(fname, ic_df, ff_scores)
            frames.append(sa)
        sens = pd.concat(frames, ignore_index=True)
        sens.to_csv(TABLES_DIR / "ic_window_sensitivity.csv", index=False)
        print(sens.to_string(index=False))

    if args.all or args.plots:
        ic_df = pd.read_parquet(PROCESSED_DIR / "ic_series.parquet")
        print("Generating IC plots...")
        plot_ic_time_series(ic_df)
        icir_df = pd.read_parquet(PROCESSED_DIR / "icir_series.parquet")
        plot_icir_time_series(icir_df)

    if args.all or args.survivorship_check:
        ic_df = pd.read_parquet(PROCESSED_DIR / "ic_series.parquet")
        print("Running survivorship bias check...")
        sb = survivorship_bias_check(ic_df)
        sb.to_csv(TABLES_DIR / "survivorship_bias_check.csv", index=False)
        print(sb.to_string(index=False))
