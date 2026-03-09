"""
Changepoint detection (PELT + BOCPD) for factor IC time series.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import ruptures as rpt
from scipy.special import gammaln

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"


# ── PELT changepoint detection ───────────────────────────────────────────────

def detect_changepoints_pelt(
    series: pd.Series,
    cost: str = "rbf",
    min_size: int = 12,
    penalty_multiplier: float = 1.0,
) -> list[int]:
    """Run PELT algorithm to detect changepoints in a time series.

    Args:
        series: Time series (e.g., IC values).
        cost: Cost function ("rbf", "l2", "normal").
        min_size: Minimum segment length.
        penalty_multiplier: Multiplier for BIC-type penalty.

    Returns:
        List of changepoint indices (0-based, exclusive of last point).
    """
    values = series.dropna().values
    n = len(values)
    if n < 2 * min_size:
        return []

    # BIC-type penalty
    sigma2 = np.var(values)
    pen = penalty_multiplier * np.log(n) * sigma2

    algo = rpt.Pelt(model=cost, min_size=min_size).fit(values)
    changepoints = algo.predict(pen=pen)

    # ruptures returns breakpoints including the last index (n)
    changepoints = [cp for cp in changepoints if cp < n]
    return changepoints


def compute_segment_stats(series: pd.Series, changepoints: list[int]) -> pd.DataFrame:
    """Compute mean and std of IC within each segment defined by changepoints."""
    values = series.dropna()
    dates = values.index if hasattr(values.index, 'date') else range(len(values))

    boundaries = [0] + changepoints + [len(values)]
    records = []

    for i in range(len(boundaries) - 1):
        start, end = boundaries[i], boundaries[i + 1]
        segment = values.iloc[start:end]
        records.append({
            "segment": i + 1,
            "start_idx": start,
            "end_idx": end,
            "start_date": values.index[start] if hasattr(values.index, '__getitem__') else start,
            "end_date": values.index[min(end - 1, len(values) - 1)] if hasattr(values.index, '__getitem__') else end - 1,
            "n_months": end - start,
            "mean_ic": segment.mean(),
            "std_ic": segment.std(),
        })

    return pd.DataFrame(records)


# ── PELT for all factors ─────────────────────────────────────────────────────

def detect_all_changepoints(
    ic_df: pd.DataFrame,
    cost: str = "rbf",
    min_size: int = 12,
    penalty_multiplier: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run PELT on each factor's IC series.

    Returns:
        (changepoints_df, segment_stats_df) tuple.
    """
    records = []
    seg_frames = []
    for fname in ic_df["factor_name"].unique():
        subset = ic_df[ic_df["factor_name"] == fname].sort_values("date")
        ic_series = subset.set_index("date")["ic"].dropna()

        cps = detect_changepoints_pelt(ic_series, cost=cost, min_size=min_size,
                                        penalty_multiplier=penalty_multiplier)

        # Convert indices to dates
        cp_dates = [ic_series.index[i] for i in cps if i < len(ic_series)]

        seg_stats = compute_segment_stats(ic_series, cps)
        seg_stats["factor_name"] = fname
        seg_stats["cost"] = cost
        seg_stats["penalty_multiplier"] = penalty_multiplier
        seg_frames.append(seg_stats)

        records.append({
            "factor_name": fname,
            "n_changepoints": len(cps),
            "changepoint_indices": cps,
            "changepoint_dates": [str(d) for d in cp_dates],
            "cost": cost,
            "penalty_multiplier": penalty_multiplier,
        })

    return pd.DataFrame(records), pd.concat(seg_frames, ignore_index=True)


# ── Sensitivity analysis ─────────────────────────────────────────────────────

def sensitivity_analysis(ic_df: pd.DataFrame) -> pd.DataFrame:
    """Vary penalty multiplier and cost function, report changepoint counts."""
    multipliers = [0.5, 1.0, 1.5, 2.0]
    costs = ["rbf", "l2", "normal"]

    records = []
    for cost in costs:
        for mult in multipliers:
            for fname in ic_df["factor_name"].unique():
                subset = ic_df[ic_df["factor_name"] == fname].sort_values("date")
                ic_series = subset.set_index("date")["ic"].dropna()

                try:
                    cps = detect_changepoints_pelt(ic_series, cost=cost, min_size=12,
                                                    penalty_multiplier=mult)
                    n_cp = len(cps)
                except Exception:
                    n_cp = -1

                records.append({
                    "factor_name": fname,
                    "cost": cost,
                    "penalty_multiplier": mult,
                    "n_changepoints": n_cp,
                })

    return pd.DataFrame(records)


# ── BOCPD (Bayesian Online Changepoint Detection) ────────────────────────────

def detect_changepoints_bocpd(
    series: pd.Series,
    hazard_lambda: float = 1 / 36,
    prior_mu0: Optional[float] = None,
    prior_kappa0: float = 0.1,
    prior_alpha0: float = 2.0,
    prior_beta0: Optional[float] = None,
) -> pd.DataFrame:
    """Bayesian Online Changepoint Detection with Normal-Inverse-Gamma prior.

    Args:
        series: Time series values.
        hazard_lambda: Constant hazard rate (1/expected_run_length).
        prior_mu0: Prior mean (default: data mean).
        prior_beta0: Prior scale (default: calibrated from data variance).

    Returns:
        DataFrame with run-length posterior and most probable changepoints.
    """
    values = series.dropna().values
    T = len(values)

    # Auto-calibrate priors from data if not specified
    mu0 = prior_mu0 if prior_mu0 is not None else np.mean(values)
    alpha0 = prior_alpha0
    kappa0 = prior_kappa0
    beta0 = prior_beta0 if prior_beta0 is not None else np.var(values) * (alpha0 - 1)

    # Run-length posterior: R[t, r] = P(run_length=r at time t)
    # We store only the current column for memory efficiency
    R = np.zeros(T + 1)
    R[0] = 1.0  # initial run length = 0

    # Arrays to track sufficient stats for each possible run length
    muT = np.array([mu0])
    kappaT = np.array([kappa0])
    alphaT = np.array([alpha0])
    betaT = np.array([beta0])

    max_run_lengths = np.zeros(T)
    changepoint_prob = np.zeros(T)

    for t in range(T):
        x = values[t]

        # Predictive probability for each run length (Student-t)
        nu = 2 * alphaT
        pred_mean = muT
        pred_var = betaT * (kappaT + 1) / (alphaT * kappaT)
        pred_var = np.maximum(pred_var, 1e-10)

        # Student-t log probability
        z = (x - pred_mean) ** 2 / pred_var
        log_pred = (
            -0.5 * np.log(np.pi * nu * pred_var)
            + gammaln((nu + 1) / 2) - gammaln(nu / 2)
            - (nu + 1) / 2 * np.log(1 + z / nu)
        )
        pred_prob = np.exp(log_pred)

        # Growth probabilities
        H = hazard_lambda  # constant hazard
        growth = R[:len(pred_prob)] * pred_prob * (1 - H)
        cp = np.sum(R[:len(pred_prob)] * pred_prob * H)

        # New R
        new_R = np.zeros(len(growth) + 1)
        new_R[0] = cp
        new_R[1:] = growth
        new_R /= new_R.sum() + 1e-30
        R = new_R

        # Track results
        max_run_lengths[t] = np.argmax(R)
        changepoint_prob[t] = R[0]

        # Update sufficient statistics
        new_kappaT = np.concatenate([[kappa0], kappaT + 1])
        new_alphaT = np.concatenate([[alpha0], alphaT + 0.5])
        new_muT = np.concatenate([[mu0], (kappaT * muT + x) / (kappaT + 1)])
        new_betaT = np.concatenate([
            [beta0],
            betaT + kappaT * (x - muT) ** 2 / (2 * (kappaT + 1))
        ])

        muT = new_muT
        kappaT = new_kappaT
        alphaT = new_alphaT
        betaT = new_betaT

    dates = series.dropna().index
    result = pd.DataFrame({
        "date": dates,
        "max_run_length": max_run_lengths,
        "changepoint_prob": changepoint_prob,
    })

    return result


# ── Synthetic validation ─────────────────────────────────────────────────────

def validate_on_synthetic() -> dict:
    """Apply PELT and BOCPD to synthetic IC with known regime switches."""
    synthetic = pd.read_parquet(PROCESSED_DIR / "synthetic_ic.parquet")
    ic_series = pd.Series(synthetic["ic"].values, index=pd.to_datetime(synthetic["date"]))
    true_regime = synthetic["regime"].values

    # Find true changepoint locations
    true_cps = []
    for i in range(1, len(true_regime)):
        if true_regime[i] != true_regime[i - 1]:
            true_cps.append(i)

    # PELT detection
    pelt_cps = detect_changepoints_pelt(ic_series, cost="rbf", min_size=12)

    # BOCPD detection
    bocpd_result = detect_changepoints_bocpd(ic_series)
    bocpd_cps = bocpd_result.index[bocpd_result["changepoint_prob"] > 0.3].tolist()

    # Compute matching (within 6 months)
    def match_changepoints(detected, true, tolerance=6):
        matched = 0
        for tcp in true:
            for dcp in detected:
                if abs(tcp - dcp) <= tolerance:
                    matched += 1
                    break
        return matched

    pelt_matched = match_changepoints(pelt_cps, true_cps)
    bocpd_matched = match_changepoints(bocpd_cps, true_cps)

    return {
        "true_changepoints": true_cps,
        "n_true": len(true_cps),
        "pelt_detected": pelt_cps,
        "n_pelt": len(pelt_cps),
        "pelt_matched_within_6mo": pelt_matched,
        "bocpd_high_prob_points": len(bocpd_cps),
        "bocpd_matched_within_6mo": bocpd_matched,
    }


# ── Plotting ─────────────────────────────────────────────────────────────────

def plot_changepoints(ic_df: pd.DataFrame, changepoints_df: pd.DataFrame):
    """Plot each factor's IC series with changepoint markers and segment means."""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    for _, row in changepoints_df.iterrows():
        fname = row["factor_name"]
        cps = row["changepoint_indices"]
        if not isinstance(cps, list):
            continue

        subset = ic_df[ic_df["factor_name"] == fname].sort_values("date")
        dates = pd.to_datetime(subset["date"])
        ic_values = subset["ic"].values
        ic_series = pd.Series(ic_values, index=dates)

        seg_stats = compute_segment_stats(ic_series, cps)

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(dates, ic_values, color="steelblue", linewidth=0.8, alpha=0.7)

        # Segment means
        for _, seg in seg_stats.iterrows():
            start = dates.iloc[seg["start_idx"]] if seg["start_idx"] < len(dates) else dates.iloc[-1]
            end = dates.iloc[min(seg["end_idx"] - 1, len(dates) - 1)]
            ax.hlines(seg["mean_ic"], start, end, colors="red", linewidths=2, linestyles="-")

        # Changepoint lines
        for cp in cps:
            if cp < len(dates):
                ax.axvline(dates.iloc[cp], color="red", linewidth=1, linestyle="--", alpha=0.7)

        ax.axhline(0, color="black", linewidth=0.5, linestyle=":")
        ax.set_title(f"PELT Changepoints: {fname} ({len(cps)} changepoints)")
        ax.set_xlabel("Date")
        ax.set_ylabel("IC")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"phase2_changepoint_{fname}.png", dpi=150)
        plt.close(fig)

    print(f"Saved {len(changepoints_df)} changepoint plots to {FIGURES_DIR}")


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="FADE Changepoint Detection")
    parser.add_argument("--pelt", action="store_true")
    parser.add_argument("--sensitivity", action="store_true")
    parser.add_argument("--bocpd", action="store_true")
    parser.add_argument("--validate-synthetic", action="store_true")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    ic_df = pd.read_parquet(PROCESSED_DIR / "ic_series.parquet")

    if args.all or args.pelt:
        print("Running PELT changepoint detection...")
        cp_df, seg_df = detect_all_changepoints(ic_df)
        cp_df.to_csv(TABLES_DIR / "changepoints_per_factor.csv", index=False)
        seg_df.to_csv(TABLES_DIR / "segment_stats.csv", index=False)
        for _, row in cp_df.iterrows():
            print(f"  {row['factor_name']}: {row['n_changepoints']} changepoints at {row['changepoint_dates']}")

    if args.all or args.sensitivity:
        print("\nRunning sensitivity analysis...")
        sens = sensitivity_analysis(ic_df)
        sens.to_csv(TABLES_DIR / "changepoint_sensitivity.csv", index=False)
        pivot = sens.pivot_table(index=["factor_name", "cost"], columns="penalty_multiplier",
                                  values="n_changepoints", aggfunc="first")
        print(pivot.to_string())

    if args.all or args.bocpd:
        print("\nRunning BOCPD on select factors...")
        factors_to_check = ic_df["factor_name"].unique()[:3]
        for fname in factors_to_check:
            subset = ic_df[ic_df["factor_name"] == fname].sort_values("date")
            ic_series = pd.Series(
                subset["ic"].values,
                index=pd.to_datetime(subset["date"]),
            )
            result = detect_changepoints_bocpd(ic_series)
            high_prob = result[result["changepoint_prob"] > 0.2]
            print(f"  {fname}: {len(high_prob)} high-prob changepoints (p>0.2)")

    if args.all or args.validate_synthetic:
        print("\nValidating on synthetic data...")
        val = validate_on_synthetic()
        for k, v in val.items():
            print(f"  {k}: {v}")

    if args.all or args.plot:
        cp_df = pd.read_csv(TABLES_DIR / "changepoints_per_factor.csv")
        # Parse stringified lists back to Python lists
        import ast
        cp_df["changepoint_indices"] = cp_df["changepoint_indices"].apply(
            lambda x: ast.literal_eval(x) if isinstance(x, str) else x
        )
        plot_changepoints(ic_df, cp_df)
