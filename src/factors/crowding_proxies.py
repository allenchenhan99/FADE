"""
Phase 4: Crowding Proxy Construction & Leading Indicator Test.

MVP proxies: factor_return_skewness, pairwise_return_correlation.
Statistical tests: Granger causality (H4), cross-correlation, predictive regression.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

ALL_FACTORS = [
    "momentum_12_1", "short_term_rev", "size_lnprice", "low_vol",
    "value_hml", "quality_rmw", "investment_cma",
]
PRICE_FACTORS = ["momentum_12_1", "short_term_rev", "size_lnprice", "low_vol"]
FF_FACTORS = ["value_hml", "quality_rmw", "investment_cma"]
FF_COL_MAP = {"value_hml": "hml", "quality_rmw": "rmw", "investment_cma": "cma"}


# ── Task 2: Factor long-short portfolio returns ─────────────────────────────

def construct_factor_ls_returns() -> pd.DataFrame:
    """Construct monthly long-short portfolio returns for all factors.

    Price-based: top quintile long, bottom quintile short, equal-weighted.
    FF-based: use FF factor returns directly.

    Returns:
        DataFrame with columns [date, factor_name, ls_return].
    """
    frames = []

    # --- Price-based factors ---
    factor_scores = pd.read_parquet(PROCESSED_DIR / "factor_scores.parquet")
    prices = pd.read_parquet(RAW_DIR / "equity_prices.parquet")
    if isinstance(prices.columns, pd.MultiIndex):
        prices.columns = prices.columns.get_level_values(-1)
    monthly_prices = prices.resample("ME").last()
    monthly_ret = monthly_prices.pct_change()

    for fname in PRICE_FACTORS:
        fs = factor_scores[factor_scores["factor_name"] == fname].copy()
        fs["date"] = pd.to_datetime(fs["date"])
        records = []
        for date in sorted(fs["date"].unique()):
            scores = fs[fs["date"] == date].set_index("ticker")["factor_score"]
            q80 = scores.quantile(0.8)
            q20 = scores.quantile(0.2)
            long_tickers = scores[scores >= q80].index
            short_tickers = scores[scores <= q20].index

            # Forward 1-month return
            date_pos = monthly_ret.index.get_indexer([date], method="nearest")[0]
            fwd_pos = date_pos + 1
            if fwd_pos >= len(monthly_ret):
                continue
            fwd_ret = monthly_ret.iloc[fwd_pos]

            long_ret = fwd_ret.reindex(long_tickers).dropna().mean()
            short_ret = fwd_ret.reindex(short_tickers).dropna().mean()
            if np.isnan(long_ret) or np.isnan(short_ret):
                continue
            records.append({
                "date": monthly_ret.index[fwd_pos],
                "factor_name": fname,
                "ls_return": long_ret - short_ret,
            })
        if records:
            frames.append(pd.DataFrame(records))

    # --- FF-based factors: use FF returns directly ---
    ff = pd.read_parquet(PROCESSED_DIR / "ff_factors.parquet")
    for fname, col in FF_COL_MAP.items():
        if col not in ff.columns:
            continue
        s = ff[col].dropna()
        # Normalize dates to month-end for alignment with IC series
        dates_me = s.index + pd.offsets.MonthEnd(0)
        chunk = pd.DataFrame({
            "date": dates_me,
            "factor_name": fname,
            "ls_return": s.values,
        })
        frames.append(chunk)

    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["factor_name", "date"]).reset_index(drop=True)
    return df


# ── Task 1/3: Crowding proxy computation ────────────────────────────────────

def compute_factor_return_skewness(
    ls_returns: pd.Series,
    window: int = 12,
) -> pd.Series:
    """Rolling skewness of factor long-short portfolio returns."""
    return ls_returns.rolling(window, min_periods=window).skew()


def compute_pairwise_correlation(
    factor_scores: pd.DataFrame,
    prices: pd.DataFrame,
    factor_name: str,
    corr_window: int = 60,
    rebalance_freq: int = 3,
) -> pd.Series:
    """Average pairwise rolling correlation among top-quintile factor stocks.

    Args:
        factor_scores: Full factor scores DataFrame.
        prices: Daily price DataFrame.
        factor_name: Factor to compute for.
        corr_window: Rolling window for daily return correlation (trading days).
        rebalance_freq: Rebalance top-quintile membership every N months.

    Returns:
        Monthly time series of average pairwise correlation.
    """
    fs = factor_scores[factor_scores["factor_name"] == factor_name].copy()
    fs["date"] = pd.to_datetime(fs["date"])
    dates = sorted(fs["date"].unique())

    daily_ret = prices.pct_change().dropna(how="all")
    records = []

    # Rebalance top quintile every rebalance_freq months
    top_q_tickers = None
    for i, date in enumerate(dates):
        if i % rebalance_freq == 0 or top_q_tickers is None:
            scores = fs[fs["date"] == date].set_index("ticker")["factor_score"]
            q80 = scores.quantile(0.8)
            top_q_tickers = scores[scores >= q80].index.tolist()
            # Filter to tickers in price data
            top_q_tickers = [t for t in top_q_tickers if t in daily_ret.columns]

        if len(top_q_tickers) < 5:
            continue

        # Get daily returns up to this date for the correlation window
        mask = daily_ret.index <= date
        window_ret = daily_ret.loc[mask, top_q_tickers].tail(corr_window)
        if len(window_ret) < corr_window // 2:
            continue

        # Compute pairwise correlation matrix, take upper triangle mean
        corr_matrix = window_ret.corr()
        n = len(corr_matrix)
        upper_tri = corr_matrix.values[np.triu_indices(n, k=1)]
        avg_corr = np.nanmean(upper_tri)

        records.append({"date": date, "avg_pairwise_corr": avg_corr})

    if not records:
        return pd.Series(dtype=float)
    result = pd.DataFrame(records).set_index("date")["avg_pairwise_corr"]
    return result


def compute_all_crowding_proxies(ls_returns_df: pd.DataFrame) -> pd.DataFrame:
    """Compute all feasible crowding proxies for all factors.

    Returns:
        DataFrame with columns [date, factor_name, proxy_name, proxy_value].
    """
    factor_scores = pd.read_parquet(PROCESSED_DIR / "factor_scores.parquet")
    prices = pd.read_parquet(RAW_DIR / "equity_prices.parquet")
    if isinstance(prices.columns, pd.MultiIndex):
        prices.columns = prices.columns.get_level_values(-1)

    frames = []

    for fname in ALL_FACTORS:
        print(f"  Computing crowding proxies for {fname}...")

        # --- Proxy 1: Factor return skewness ---
        ls = ls_returns_df[ls_returns_df["factor_name"] == fname].copy()
        ls = ls.sort_values("date").set_index("date")["ls_return"]
        skew = compute_factor_return_skewness(ls, window=12)
        skew = skew.dropna()
        if len(skew) > 0:
            chunk = pd.DataFrame({
                "date": skew.index,
                "factor_name": fname,
                "proxy_name": "factor_return_skewness",
                "proxy_value": skew.values,
            })
            frames.append(chunk)

        # --- Proxy 2: Pairwise return correlation ---
        if fname in PRICE_FACTORS:
            avg_corr = compute_pairwise_correlation(
                factor_scores, prices, fname, corr_window=60, rebalance_freq=3
            )
        else:
            # FF-based: use momentum_12_1 top quintile as proxy universe
            # (FF factors don't have cross-sectional scores)
            avg_corr = pd.Series(dtype=float)

        if len(avg_corr) > 0:
            chunk = pd.DataFrame({
                "date": avg_corr.index,
                "factor_name": fname,
                "proxy_name": "pairwise_return_correlation",
                "proxy_value": avg_corr.values,
            })
            frames.append(chunk)

    if not frames:
        return pd.DataFrame(columns=["date", "factor_name", "proxy_name", "proxy_value"])

    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    return df


# ── Task 4: Standardize (expanding window z-score, no lookahead) ─────────

def standardize_proxies(proxies_df: pd.DataFrame) -> pd.DataFrame:
    """Z-score each proxy using expanding window (no lookahead).

    At each date t, z-score uses only data up to and including t.
    """
    result = proxies_df.copy()
    result["proxy_z"] = np.nan

    for (fname, pname), group in result.groupby(["factor_name", "proxy_name"]):
        idx = group.sort_values("date").index
        vals = result.loc[idx, "proxy_value"]
        expanding_mean = vals.expanding(min_periods=12).mean()
        expanding_std = vals.expanding(min_periods=12).std()
        z = (vals - expanding_mean) / expanding_std
        result.loc[idx, "proxy_z"] = z.values

    return result


# ── Task 6: Granger causality tests (H4) ────────────────────────────────────

def run_granger_tests(
    ic_df: pd.DataFrame,
    proxies_df: pd.DataFrame,
    max_lag: int = 6,
) -> pd.DataFrame:
    """Run Granger causality tests for all (factor, proxy) pairs.

    Tests whether the crowding proxy Granger-causes IC changes (ΔIC).
    Applies BHY correction across all tests.

    Returns:
        DataFrame with test results per (factor, proxy, lag).
    """
    from statsmodels.tsa.stattools import grangercausalitytests

    records = []

    for fname in ic_df["factor_name"].unique():
        ic_sub = ic_df[ic_df["factor_name"] == fname].sort_values("date")
        ic_sub = ic_sub.set_index("date")["ic"]

        # Compute ΔIC
        delta_ic = ic_sub.diff().dropna()
        delta_ic.name = "delta_ic"

        proxy_pairs = proxies_df[proxies_df["factor_name"] == fname]
        for pname in proxy_pairs["proxy_name"].unique():
            proxy_sub = proxy_pairs[proxy_pairs["proxy_name"] == pname].copy()
            proxy_sub = proxy_sub.sort_values("date").set_index("date")["proxy_z"]
            proxy_sub.name = "proxy"

            # Align on common dates
            aligned = pd.DataFrame({"delta_ic": delta_ic, "proxy": proxy_sub}).dropna()
            if len(aligned) < max_lag + 15:
                continue

            # statsmodels expects [y, x] column order
            data = aligned[["delta_ic", "proxy"]].values
            try:
                results = grangercausalitytests(data, maxlag=max_lag, verbose=False)
            except Exception:
                continue

            best_bic = np.inf
            for lag in range(1, max_lag + 1):
                if lag not in results:
                    continue
                test_result = results[lag]
                f_stat = test_result[0]["ssr_ftest"][0]
                p_val = test_result[0]["ssr_ftest"][1]

                # BIC from the unrestricted model
                ols_result = test_result[1][1]  # unrestricted OLS
                n_obs = int(ols_result.nobs)
                k = int(ols_result.df_model) + 1
                ssr = ols_result.ssr
                bic = n_obs * np.log(ssr / n_obs) + k * np.log(n_obs)

                records.append({
                    "factor_name": fname,
                    "proxy_name": pname,
                    "lag": lag,
                    "f_statistic": f_stat,
                    "p_value": p_val,
                    "bic": bic,
                    "n_obs": n_obs,
                })

                if bic < best_bic:
                    best_bic = bic

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)

    # Mark BIC-optimal lag per (factor, proxy)
    df["is_bic_optimal"] = False
    for (fname, pname), group in df.groupby(["factor_name", "proxy_name"]):
        best_idx = group["bic"].idxmin()
        df.loc[best_idx, "is_bic_optimal"] = True

    # BHY correction across all p-values
    p_vals = df["p_value"].values
    n_tests = len(p_vals)
    if n_tests > 0:
        sorted_idx = np.argsort(p_vals)
        ranks = np.empty_like(sorted_idx)
        ranks[sorted_idx] = np.arange(1, n_tests + 1)
        # BHY harmonic number correction
        c_m = sum(1.0 / k for k in range(1, n_tests + 1))
        bhy_adjusted = p_vals * n_tests * c_m / ranks
        bhy_adjusted = np.minimum.accumulate(
            bhy_adjusted[np.argsort(-ranks)]
        )[np.argsort(np.argsort(-ranks))]
        bhy_adjusted = np.clip(bhy_adjusted, 0, 1)
        df["p_value_bhy"] = bhy_adjusted

    return df


# ── Task 7: Cross-correlation analysis ──────────────────────────────────────

def cross_correlation_analysis(
    ic_df: pd.DataFrame,
    proxies_df: pd.DataFrame,
    max_lag: int = 12,
) -> pd.DataFrame:
    """Compute cross-correlation between each proxy and IC changes at lags -12 to +12."""
    records = []

    for fname in ic_df["factor_name"].unique():
        ic_sub = ic_df[ic_df["factor_name"] == fname].sort_values("date")
        ic_sub = ic_sub.set_index("date")["ic"]
        delta_ic = ic_sub.diff().dropna()

        proxy_pairs = proxies_df[proxies_df["factor_name"] == fname]
        for pname in proxy_pairs["proxy_name"].unique():
            proxy_sub = proxy_pairs[proxy_pairs["proxy_name"] == pname].copy()
            proxy_sub = proxy_sub.sort_values("date").set_index("date")["proxy_z"]

            aligned = pd.DataFrame({"delta_ic": delta_ic, "proxy": proxy_sub}).dropna()
            if len(aligned) < 24:
                continue

            dic = aligned["delta_ic"].values
            prx = aligned["proxy"].values

            for lag in range(-max_lag, max_lag + 1):
                if lag >= 0:
                    # proxy leads: proxy at t, delta_ic at t+lag
                    x = prx[:len(prx) - lag] if lag > 0 else prx
                    y = dic[lag:] if lag > 0 else dic
                else:
                    # proxy lags: proxy at t+|lag|, delta_ic at t
                    x = prx[-lag:]
                    y = dic[:len(dic) + lag]

                if len(x) < 12:
                    continue
                r, p = stats.pearsonr(x, y)
                records.append({
                    "factor_name": fname,
                    "proxy_name": pname,
                    "lag": lag,
                    "cross_corr": r,
                    "p_value": p,
                    "n_obs": len(x),
                })

    df = pd.DataFrame(records) if records else pd.DataFrame()
    if not df.empty:
        # Identify peak absolute cross-correlation per (factor, proxy)
        df["is_peak"] = False
        for (fname, pname), group in df.groupby(["factor_name", "proxy_name"]):
            peak_idx = group["cross_corr"].abs().idxmax()
            df.loc[peak_idx, "is_peak"] = True
    return df


# ── Task 8: Predictive regression ───────────────────────────────────────────

def predictive_regression(
    ic_df: pd.DataFrame,
    proxies_df: pd.DataFrame,
    horizons: tuple = (1, 3, 6),
) -> pd.DataFrame:
    """Run predictive regression: ΔIC_{t+h} = α + β·Proxy_t + γ·IC_t + ε.

    Uses Newey-West standard errors (lag = h).
    """
    from statsmodels.regression.linear_model import OLS
    from statsmodels.tools import add_constant

    records = []

    for fname in ic_df["factor_name"].unique():
        ic_sub = ic_df[ic_df["factor_name"] == fname].sort_values("date")
        ic_sub = ic_sub.set_index("date")["ic"]

        proxy_pairs = proxies_df[proxies_df["factor_name"] == fname]
        for pname in proxy_pairs["proxy_name"].unique():
            proxy_sub = proxy_pairs[proxy_pairs["proxy_name"] == pname].copy()
            proxy_sub = proxy_sub.sort_values("date").set_index("date")["proxy_z"]

            aligned = pd.DataFrame({"ic": ic_sub, "proxy": proxy_sub}).dropna()
            if len(aligned) < 24:
                continue

            for h in horizons:
                # ΔIC_{t+h} = IC_{t+h} - IC_t
                fwd_ic = aligned["ic"].shift(-h)
                delta_ic_fwd = (fwd_ic - aligned["ic"]).dropna()

                # Align proxy and current IC with forward ΔIC
                valid_idx = delta_ic_fwd.index
                X = aligned.loc[valid_idx, ["proxy", "ic"]]
                y = delta_ic_fwd.loc[valid_idx]

                if len(y) < 15:
                    continue

                X_const = add_constant(X)
                try:
                    model = OLS(y, X_const).fit(
                        cov_type="HAC", cov_kwds={"maxlags": h}
                    )
                except Exception:
                    continue

                records.append({
                    "factor_name": fname,
                    "proxy_name": pname,
                    "horizon": h,
                    "beta_proxy": model.params.get("proxy", np.nan),
                    "t_stat_proxy": model.tvalues.get("proxy", np.nan),
                    "p_value_proxy": model.pvalues.get("proxy", np.nan),
                    "gamma_ic": model.params.get("ic", np.nan),
                    "r_squared": model.rsquared,
                    "n_obs": int(model.nobs),
                })

    return pd.DataFrame(records) if records else pd.DataFrame()


# ── Task 9: Summary table ───────────────────────────────────────────────────

def build_leading_indicator_summary(
    granger_df: pd.DataFrame,
    ccf_df: pd.DataFrame,
    reg_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build summary table of leading indicator evidence per factor."""
    records = []

    # Only include (factor, proxy) pairs that actually exist in the proxies data
    all_proxy_names = set()
    for df in [granger_df, ccf_df, reg_df]:
        if not df.empty and "proxy_name" in df.columns:
            all_proxy_names.update(df["proxy_name"].unique())

    # Determine which proxies are available per factor from the source data
    available_pairs = set()
    for df in [granger_df, ccf_df, reg_df]:
        if not df.empty:
            for _, row in df[["factor_name", "proxy_name"]].drop_duplicates().iterrows():
                available_pairs.add((row["factor_name"], row["proxy_name"]))

    for fname in ALL_FACTORS:
        for pname in sorted(all_proxy_names):
            if (fname, pname) not in available_pairs:
                continue
            row = {"factor_name": fname, "proxy_name": pname}

            # Granger: BIC-optimal lag, significance
            gc = granger_df[
                (granger_df["factor_name"] == fname)
                & (granger_df["proxy_name"] == pname)
                & (granger_df["is_bic_optimal"])
            ]
            if not gc.empty:
                row["granger_optimal_lag"] = int(gc.iloc[0]["lag"])
                row["granger_p_raw"] = gc.iloc[0]["p_value"]
                row["granger_p_bhy"] = gc.iloc[0]["p_value_bhy"]
                row["granger_significant"] = gc.iloc[0]["p_value_bhy"] < 0.05
            else:
                row["granger_optimal_lag"] = np.nan
                row["granger_p_raw"] = np.nan
                row["granger_p_bhy"] = np.nan
                row["granger_significant"] = False

            # CCF: peak lag
            cc = ccf_df[
                (ccf_df["factor_name"] == fname)
                & (ccf_df["proxy_name"] == pname)
                & (ccf_df["is_peak"])
            ] if not ccf_df.empty else pd.DataFrame()
            if not cc.empty:
                row["ccf_peak_lag"] = int(cc.iloc[0]["lag"])
                row["ccf_peak_corr"] = cc.iloc[0]["cross_corr"]
            else:
                row["ccf_peak_lag"] = np.nan
                row["ccf_peak_corr"] = np.nan

            # Predictive regression: h=1 significance
            pr = reg_df[
                (reg_df["factor_name"] == fname)
                & (reg_df["proxy_name"] == pname)
                & (reg_df["horizon"] == 1)
            ] if not reg_df.empty else pd.DataFrame()
            if not pr.empty:
                row["reg_beta_h1"] = pr.iloc[0]["beta_proxy"]
                row["reg_p_h1"] = pr.iloc[0]["p_value_proxy"]
            else:
                row["reg_beta_h1"] = np.nan
                row["reg_p_h1"] = np.nan

            # Overall evidence flag
            g_sig = row.get("granger_significant", False)
            r_sig = row.get("reg_p_h1", 1.0) < 0.05 if not np.isnan(row.get("reg_p_h1", np.nan)) else False
            row["evidence_strength"] = (
                "strong" if g_sig and r_sig else
                "moderate" if g_sig or r_sig else
                "weak"
            )
            records.append(row)

    return pd.DataFrame(records) if records else pd.DataFrame()


# ── Task 5: Visualization ───────────────────────────────────────────────────

def plot_crowding_vs_ic(
    ic_df: pd.DataFrame,
    proxies_df: pd.DataFrame,
):
    """Dual-axis time series plots: IC (left) and crowding proxy (right)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_plots = 0
    for fname in ALL_FACTORS:
        ic_sub = ic_df[ic_df["factor_name"] == fname].sort_values("date")
        proxy_pairs = proxies_df[proxies_df["factor_name"] == fname]

        for pname in proxy_pairs["proxy_name"].unique():
            proxy_sub = proxy_pairs[proxy_pairs["proxy_name"] == pname].sort_values("date")

            fig, ax1 = plt.subplots(figsize=(14, 5))
            ax1.plot(
                pd.to_datetime(ic_sub["date"]),
                ic_sub["ic"],
                color="steelblue", alpha=0.5, linewidth=0.8, label="IC"
            )
            # Rolling mean IC
            ic_s = ic_sub.set_index("date")["ic"]
            ic_roll = ic_s.rolling(12, min_periods=6).mean()
            ax1.plot(ic_roll.index, ic_roll.values, color="navy", linewidth=1.5, label="IC 12m MA")
            ax1.set_ylabel("IC", color="navy")
            ax1.tick_params(axis="y", labelcolor="navy")

            ax2 = ax1.twinx()
            ax2.plot(
                pd.to_datetime(proxy_sub["date"]),
                proxy_sub["proxy_z"],
                color="crimson", linewidth=1.2, label=f"{pname} (z)"
            )
            # Highlight extreme crowding (>2 SD)
            extreme = proxy_sub[proxy_sub["proxy_z"] > 2]
            if not extreme.empty:
                ax2.scatter(
                    pd.to_datetime(extreme["date"]),
                    extreme["proxy_z"],
                    color="red", s=30, zorder=5, label=">2 SD"
                )
            ax2.set_ylabel(f"{pname} (z-score)", color="crimson")
            ax2.tick_params(axis="y", labelcolor="crimson")
            ax2.axhline(2, color="red", linestyle=":", alpha=0.3)
            ax2.axhline(-2, color="red", linestyle=":", alpha=0.3)

            ax1.set_title(f"{fname}: IC vs {pname}")
            lines1, labels1 = ax1.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)
            ax1.grid(True, alpha=0.3)
            fig.tight_layout()

            safe_pname = pname.replace(" ", "_")
            fig.savefig(FIGURES_DIR / f"phase4_crowding_{fname}_{safe_pname}.png", dpi=150)
            plt.close(fig)
            n_plots += 1

    print(f"  Saved {n_plots} crowding vs IC plots")


def plot_granger_summary(granger_df: pd.DataFrame):
    """Heatmap of Granger causality p-values (BIC-optimal lag)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if granger_df.empty:
        print("  No Granger results to plot")
        return

    optimal = granger_df[granger_df["is_bic_optimal"]].copy()
    if optimal.empty:
        return

    pivot = optimal.pivot_table(
        index="factor_name", columns="proxy_name", values="p_value_bhy", aggfunc="first"
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(pivot.values, cmap="RdYlGn_r", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=9)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                color = "white" if val < 0.3 else "black"
                ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                        fontsize=9, color=color, fontweight="bold" if val < 0.05 else "normal")

    plt.colorbar(im, ax=ax, label="BHY-adjusted p-value")
    ax.set_title("Granger Causality: Crowding → ΔIC (BIC-optimal lag)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "phase4_granger_heatmap.png", dpi=150)
    plt.close(fig)
    print("  Saved Granger heatmap")


# ── CLI entry point ──────────────────────────────────────────────────────────

def _run_task(task: str):
    """Run a single Phase 4 task."""
    if task == "task2":
        print("Task 2: Constructing factor long-short portfolio returns...")
        ls = construct_factor_ls_returns()
        ls.to_parquet(PROCESSED_DIR / "factor_ls_returns.parquet", index=False)
        print(f"  Saved factor_ls_returns: {ls.shape}")
        for fname in ls["factor_name"].unique():
            sub = ls[ls["factor_name"] == fname]
            print(f"  {fname}: {len(sub)} months, mean={sub['ls_return'].mean():.4f}")

    elif task == "task3":
        print("Task 3: Computing crowding proxies...")
        ls = pd.read_parquet(PROCESSED_DIR / "factor_ls_returns.parquet")
        proxies = compute_all_crowding_proxies(ls)
        print(f"  Raw proxies: {proxies.shape}")

        print("Task 4: Standardizing proxies (expanding z-score)...")
        proxies = standardize_proxies(proxies)
        proxies.to_parquet(PROCESSED_DIR / "crowding_proxies.parquet", index=False)
        print(f"  Saved crowding_proxies: {proxies.shape}")
        for (fname, pname), g in proxies.groupby(["factor_name", "proxy_name"]):
            valid_z = g["proxy_z"].dropna()
            print(f"  {fname} / {pname}: {len(valid_z)} valid z-scored obs")

    elif task == "task5":
        print("Task 5: Visualizing crowding proxies vs IC...")
        ic = pd.read_parquet(PROCESSED_DIR / "ic_series.parquet")
        proxies = pd.read_parquet(PROCESSED_DIR / "crowding_proxies.parquet")
        plot_crowding_vs_ic(ic, proxies)

    elif task == "task6":
        print("Task 6: Running Granger causality tests (H4)...")
        ic = pd.read_parquet(PROCESSED_DIR / "ic_series.parquet")
        proxies = pd.read_parquet(PROCESSED_DIR / "crowding_proxies.parquet")
        granger = run_granger_tests(ic, proxies, max_lag=6)
        granger.to_csv(TABLES_DIR / "granger_causality_results.csv", index=False)
        print(f"  Saved Granger results: {granger.shape}")

        # Print significant results
        if not granger.empty:
            sig = granger[granger["p_value_bhy"] < 0.05]
            print(f"  Significant (BHY p<0.05): {len(sig)} / {len(granger)} tests")
            if not sig.empty:
                print(sig[["factor_name", "proxy_name", "lag", "f_statistic",
                           "p_value", "p_value_bhy"]].to_string(index=False))

            # Print BIC-optimal results
            opt = granger[granger["is_bic_optimal"]]
            print("\n  BIC-optimal lag results:")
            print(opt[["factor_name", "proxy_name", "lag", "f_statistic",
                        "p_value", "p_value_bhy"]].to_string(index=False))

        plot_granger_summary(granger)

    elif task == "task7":
        print("Task 7: Cross-correlation analysis...")
        ic = pd.read_parquet(PROCESSED_DIR / "ic_series.parquet")
        proxies = pd.read_parquet(PROCESSED_DIR / "crowding_proxies.parquet")
        ccf = cross_correlation_analysis(ic, proxies, max_lag=12)
        ccf.to_csv(TABLES_DIR / "cross_correlation_results.csv", index=False)
        print(f"  Saved CCF results: {ccf.shape}")
        if not ccf.empty:
            peaks = ccf[ccf["is_peak"]]
            print("  Peak cross-correlations:")
            print(peaks[["factor_name", "proxy_name", "lag", "cross_corr",
                          "p_value"]].to_string(index=False))

    elif task == "task8":
        print("Task 8: Predictive regressions...")
        ic = pd.read_parquet(PROCESSED_DIR / "ic_series.parquet")
        proxies = pd.read_parquet(PROCESSED_DIR / "crowding_proxies.parquet")
        reg = predictive_regression(ic, proxies, horizons=(1, 3, 6))
        reg.to_csv(TABLES_DIR / "predictive_regression_results.csv", index=False)
        print(f"  Saved regression results: {reg.shape}")
        if not reg.empty:
            sig = reg[reg["p_value_proxy"] < 0.05]
            print(f"  Significant (p<0.05): {len(sig)} / {len(reg)}")
            if not sig.empty:
                print(sig[["factor_name", "proxy_name", "horizon", "beta_proxy",
                           "t_stat_proxy", "p_value_proxy", "r_squared"]].to_string(index=False))

    elif task == "task9":
        print("Task 9: Building leading indicator summary...")
        granger = pd.read_csv(TABLES_DIR / "granger_causality_results.csv")
        ccf = pd.read_csv(TABLES_DIR / "cross_correlation_results.csv")
        reg = pd.read_csv(TABLES_DIR / "predictive_regression_results.csv")
        summary = build_leading_indicator_summary(granger, ccf, reg)
        summary.to_csv(TABLES_DIR / "leading_indicator_summary.csv", index=False)
        print(f"  Saved summary: {summary.shape}")
        if not summary.empty:
            print(summary.to_string(index=False))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="FADE Phase 4: Crowding Proxies")
    parser.add_argument("--task2", action="store_true", help="Construct LS returns")
    parser.add_argument("--task3", action="store_true", help="Compute & standardize proxies")
    parser.add_argument("--task5", action="store_true", help="Visualize crowding vs IC")
    parser.add_argument("--task6", action="store_true", help="Granger causality tests")
    parser.add_argument("--task7", action="store_true", help="Cross-correlation analysis")
    parser.add_argument("--task8", action="store_true", help="Predictive regressions")
    parser.add_argument("--task9", action="store_true", help="Leading indicator summary")
    parser.add_argument("--all", action="store_true", help="Run all tasks")
    args = parser.parse_args()

    run_all = args.all
    if run_all or args.task2:
        _run_task("task2")
    if run_all or args.task3:
        _run_task("task3")
    if run_all or args.task5:
        _run_task("task5")
    if run_all or args.task6:
        _run_task("task6")
    if run_all or args.task7:
        _run_task("task7")
    if run_all or args.task8:
        _run_task("task8")
    if run_all or args.task9:
        _run_task("task9")
