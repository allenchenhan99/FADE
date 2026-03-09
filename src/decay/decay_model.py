"""
Phase 3: Regime-Conditional Decay Analysis for FADE.

Models:
  Exponential: IC(t) = A * exp(-λ*t) + c
  Linear:      IC(t) = a + β*t
  Constant:    IC(t) = μ
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"


# ── Helper: Gaussian log-likelihood and information criteria ────────────────

def _gaussian_log_lik(residuals: np.ndarray) -> float:
    n = len(residuals)
    sigma2 = np.sum(residuals**2) / n
    if sigma2 <= 0:
        return -np.inf
    return -n / 2 * (np.log(2 * np.pi * sigma2) + 1)


def _aic_bic(log_lik: float, k: int, n: int) -> tuple[float, float]:
    aic = 2 * k - 2 * log_lik
    bic = k * np.log(n) - 2 * log_lik
    return aic, bic


_BOUND_A = 2.0
_BOUND_C = 2.0
_BOUND_THRESHOLD = 0.95  # flag if |param| > threshold * bound


# ── Core model fitting ─────────────────────────────────────────────────────

def fit_exponential_decay(
    ic_values,
    time_index=None,
    initial_guess=None,
) -> dict | None:
    """Fit IC(t) = A * exp(-λ*t) + c via curve_fit.

    Returns dict with A, lambda, c, half_life, r_squared, boundary_hit, etc.
    None if fit fails.
    """
    y = np.asarray(ic_values, dtype=float)
    mask = ~np.isnan(y)
    y = y[mask]
    n = len(y)
    if n < 6:
        return None

    t = np.asarray(time_index, dtype=float)[mask] if time_index is not None else np.arange(n, dtype=float)

    if initial_guess is None:
        q = max(1, n // 4)
        A0 = np.mean(y[:q]) - np.mean(y[-q:])
        c0 = np.mean(y[-q:])
        initial_guess = (A0, 0.02, c0)

    def exp_decay(t, A, lam, c):
        return A * np.exp(-lam * t) + c

    try:
        popt, pcov = optimize.curve_fit(
            exp_decay, t, y,
            p0=initial_guess,
            bounds=([-_BOUND_A, 1e-10, -_BOUND_C], [_BOUND_A, 2.0, _BOUND_C]),
            maxfev=10000,
        )
    except (RuntimeError, ValueError):
        return None

    A, lam, c = popt
    y_pred = exp_decay(t, *popt)
    residuals = y - y_pred

    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((y - y.mean())**2)
    r_sq = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0

    log_lik = _gaussian_log_lik(residuals)
    aic, bic = _aic_bic(log_lik, k=3, n=n)
    half_life = np.log(2) / lam if lam > 1e-10 else np.inf

    # Detect optimizer hitting parameter bounds (convergence failure)
    boundary_hit = (
        abs(A) > _BOUND_THRESHOLD * _BOUND_A
        or abs(c) > _BOUND_THRESHOLD * _BOUND_C
    )

    return {
        "model": "exponential", "A": A, "lambda": lam, "c": c,
        "half_life": half_life, "r_squared": r_sq,
        "aic": aic, "bic": bic, "log_likelihood": log_lik,
        "residuals": residuals, "popt": popt, "pcov": pcov, "n_obs": n,
        "boundary_hit": boundary_hit,
    }


def fit_linear_decay(ic_values, time_index=None) -> dict | None:
    """Fit IC(t) = a + β*t via OLS."""
    y = np.asarray(ic_values, dtype=float)
    mask = ~np.isnan(y)
    y = y[mask]
    n = len(y)
    if n < 4:
        return None

    t = np.asarray(time_index, dtype=float)[mask] if time_index is not None else np.arange(n, dtype=float)

    slope, intercept, r_value, p_value, std_err = stats.linregress(t, y)
    residuals = y - (intercept + slope * t)

    log_lik = _gaussian_log_lik(residuals)
    aic, bic = _aic_bic(log_lik, k=2, n=n)

    return {
        "model": "linear", "a": intercept, "beta": slope,
        "r_squared": r_value**2, "slope_pvalue": p_value, "slope_stderr": std_err,
        "aic": aic, "bic": bic, "log_likelihood": log_lik,
        "residuals": residuals, "n_obs": n,
    }


def fit_constant_model(ic_values) -> dict | None:
    """Fit IC(t) = μ."""
    y = np.asarray(ic_values, dtype=float)
    mask = ~np.isnan(y)
    y = y[mask]
    n = len(y)
    if n < 2:
        return None

    mu = y.mean()
    residuals = y - mu

    log_lik = _gaussian_log_lik(residuals)
    aic, bic = _aic_bic(log_lik, k=1, n=n)

    return {
        "model": "constant", "mu": mu, "r_squared": 0.0,
        "aic": aic, "bic": bic, "log_likelihood": log_lik,
        "residuals": residuals, "n_obs": n,
    }


def compare_models(ic_values, time_index=None) -> pd.DataFrame:
    """Fit all three models, compute AIC/BIC, LR test (exponential vs constant).

    Also runs Durbin-Watson test on exponential residuals to flag autocorrelation
    (invalidates LR test when residuals are not i.i.d.).
    """
    from statsmodels.stats.stattools import durbin_watson

    exp_fit = fit_exponential_decay(ic_values, time_index)
    lin_fit = fit_linear_decay(ic_values, time_index)
    const_fit = fit_constant_model(ic_values)

    rows = []
    for fit in [exp_fit, lin_fit, const_fit]:
        if fit is None:
            continue
        row = {k: fit[k] for k in ("model", "aic", "bic", "r_squared", "log_likelihood", "n_obs")}
        if fit["model"] == "exponential":
            row.update({k: fit[k] for k in ("A", "lambda", "c", "half_life", "boundary_hit")})
        elif fit["model"] == "linear":
            row["beta"] = fit["beta"]
        elif fit["model"] == "constant":
            row["mu"] = fit["mu"]
        rows.append(row)

    df = pd.DataFrame(rows)

    # LR test: exponential vs constant
    if exp_fit is not None and const_fit is not None:
        lr_stat = -2 * (const_fit["log_likelihood"] - exp_fit["log_likelihood"])
        lr_pvalue = 1 - stats.chi2.cdf(max(lr_stat, 0), df=2)
        df.loc[df["model"] == "exponential", "lr_stat_vs_constant"] = lr_stat
        df.loc[df["model"] == "exponential", "lr_pvalue_vs_constant"] = lr_pvalue

        # Durbin-Watson on exponential residuals: DW << 2 means positive autocorrelation
        dw = durbin_watson(exp_fit["residuals"])
        autocorr_flag = dw < 1.0  # strong positive autocorrelation
        df.loc[df["model"] == "exponential", "durbin_watson"] = dw
        df.loc[df["model"] == "exponential", "residual_autocorr_flag"] = autocorr_flag

    return df


def bootstrap_half_life(
    ic_values,
    time_index=None,
    n_bootstrap: int = 1000,
    block_length: int = 6,
    rng_seed: int = 42,
) -> dict | None:
    """Block bootstrap on IC series, refit exponential decay each iteration.

    Resamples (y, t) pairs together to preserve time_index correspondence.
    Returns dict with mean/median half-life, 95% CI, lambda_samples, etc.
    """
    y = np.asarray(ic_values, dtype=float)
    mask = ~np.isnan(y)
    y = y[mask]
    n = len(y)
    if n < 12:
        return None

    t = np.asarray(time_index, dtype=float)[mask] if time_index is not None else np.arange(n, dtype=float)

    rng = np.random.default_rng(rng_seed)
    half_lives, lambdas = [], []
    n_filtered = 0

    for _ in range(n_bootstrap):
        n_blocks = int(np.ceil(n / block_length))
        starts = rng.integers(0, max(1, n - block_length + 1), size=n_blocks)
        indices = np.concatenate([np.arange(s, min(s + block_length, n)) for s in starts])[:n]

        y_boot = y[indices]
        t_boot = t[indices]  # preserve (y, t) pairing
        fit = fit_exponential_decay(y_boot, t_boot)
        if fit is None or fit.get("boundary_hit"):
            n_filtered += 1
            continue
        if fit["lambda"] < 1e-8:
            n_filtered += 1
            continue
        half_lives.append(fit["half_life"])
        lambdas.append(fit["lambda"])

    if len(half_lives) < 10:
        return None

    hl = np.array(half_lives)
    la = np.array(lambdas)
    return {
        "mean_half_life": np.mean(hl), "median_half_life": np.median(hl),
        "ci_lower": np.percentile(hl, 2.5), "ci_upper": np.percentile(hl, 97.5),
        "std_half_life": np.std(hl),
        "mean_lambda": np.mean(la), "std_lambda": np.std(la),
        "n_successful": len(hl), "n_filtered": n_filtered, "n_bootstrap": n_bootstrap,
        "half_life_samples": hl, "lambda_samples": la,
    }


# ── Task 2: Post-peak segment identification ──────────────────────────────

def identify_post_peak_segments(ic_df: pd.DataFrame, rolling_window: int = 12) -> dict:
    """Find peak IC and extract post-peak series for each factor.

    Peak = max rolling mean IC for positive-mean factors,
           min rolling mean IC for negative-mean factors.
    If peak is in first 12 months, use full sample.

    Returns dict: factor_name -> {peak_date, post_peak_series, time_index, decision, ...}
    """
    results = {}
    for fname in ic_df["factor_name"].unique():
        subset = ic_df[ic_df["factor_name"] == fname].sort_values("date")
        dates = pd.to_datetime(subset["date"])
        ic_vals = subset["ic"].values
        ic_series = pd.Series(ic_vals, index=dates)

        rolling_mean = ic_series.rolling(rolling_window, min_periods=rolling_window // 2).mean()
        overall_mean = ic_series.mean()

        if overall_mean >= 0:
            peak_date = rolling_mean.idxmax()
        else:
            peak_date = rolling_mean.idxmin()

        peak_pos = ic_series.index.get_loc(peak_date) if peak_date in ic_series.index else 0

        if peak_pos < 12:
            post_peak = ic_series
            decision = "full_sample (peak in first 12 months)"
            peak_date = dates.iloc[0]
        else:
            post_peak = ic_series.iloc[peak_pos:]
            decision = f"post_peak from {peak_date.strftime('%Y-%m')}"

        results[fname] = {
            "peak_date": peak_date,
            "post_peak_series": post_peak,
            "time_index": np.arange(len(post_peak)),
            "decision": decision,
            "n_obs": len(post_peak),
            "overall_mean_ic": overall_mean,
        }

    return results


# ── Task 3: Unconditional decay fitting ────────────────────────────────────

def fit_unconditional_decay(post_peak_segments: dict) -> pd.DataFrame:
    """Fit exponential, linear, constant models on each factor's post-peak IC."""
    frames = []
    for fname, seg in post_peak_segments.items():
        comp = compare_models(seg["post_peak_series"].values, seg["time_index"])
        comp["factor_name"] = fname
        comp["peak_date"] = seg["peak_date"]
        comp["decision"] = seg["decision"]
        frames.append(comp)

    return pd.concat(frames, ignore_index=True)


# ── Task 4: Regime-conditional decay fitting ───────────────────────────────

def fit_regime_conditional_decay(
    post_peak_segments: dict,
    regime_labels: pd.DataFrame,
    min_months: int = 24,
) -> pd.DataFrame:
    """Fit decay within each regime for each factor.

    Uses calendar time (months since peak) as t.
    Falls back to linear if:
      - regime has < min_months observations, OR
      - exponential fit fails, OR
      - exponential fit hits parameter boundary (convergence failure)
    """
    rl = regime_labels.copy()
    rl["date"] = pd.to_datetime(rl["date"])

    rows = []
    for fname, seg in post_peak_segments.items():
        ic_s = seg["post_peak_series"]
        ic_frame = pd.DataFrame({
            "date": ic_s.index, "ic": ic_s.values, "time_t": seg["time_index"],
        })
        merged = ic_frame.merge(rl[["date", "regime_name"]], on="date", how="inner")

        for rname in sorted(merged["regime_name"].unique()):
            rd = merged[merged["regime_name"] == rname]
            n_m = len(rd)
            ic_v = rd["ic"].values
            t_v = rd["time_t"].values

            if n_m < min_months:
                fit = fit_linear_decay(ic_v, t_v)
                model_used = "linear (< 24 months)"
            else:
                fit = fit_exponential_decay(ic_v, t_v)
                if fit is None:
                    fit = fit_linear_decay(ic_v, t_v)
                    model_used = "linear (exp failed)"
                elif fit["boundary_hit"]:
                    # Boundary hit = convergence failure, demote to linear
                    fit = fit_linear_decay(ic_v, t_v)
                    model_used = "linear (exp boundary hit)"
                else:
                    model_used = "exponential"

            row = {"factor_name": fname, "regime": rname, "model_used": model_used, "n_months": n_m}
            if fit is not None:
                row["r_squared"] = fit["r_squared"]
                row["aic"] = fit["aic"]
                row["bic"] = fit["bic"]
                row["log_likelihood"] = fit["log_likelihood"]
                if "lambda" in fit:
                    row["lambda"] = fit["lambda"]
                    row["half_life"] = fit["half_life"]
                    row["A"] = fit["A"]
                    row["c"] = fit["c"]
                elif "beta" in fit:
                    row["beta"] = fit["beta"]
                    row["a"] = fit["a"]
            rows.append(row)

    return pd.DataFrame(rows)


# ── Task 5: Short-window IC comparison ─────────────────────────────────────

def compute_short_window_ic(ic_df: pd.DataFrame, short_window: int = 12) -> pd.DataFrame:
    """Recompute IC with shorter rolling window — FF-based factors only.

    Price-based IC is a point-in-time cross-sectional statistic with no window
    parameter, so short-window comparison is not applicable for them.
    FF-based IC proxy uses a rolling mean of factor returns; the window IS the
    tunable parameter.
    """
    frames = []
    for fname in ic_df["factor_name"].unique():
        subset = ic_df[ic_df["factor_name"] == fname].sort_values("date").copy()
        is_ff = subset["is_ff_proxy"].iloc[0]

        if is_ff:
            ff_path = PROCESSED_DIR / "ff_factor_scores.parquet"
            if ff_path.exists():
                from src.factors.ic_calculator import compute_ff_factor_ic_proxy
                ff_scores = pd.read_parquet(ff_path)
                new_ic = compute_ff_factor_ic_proxy(ff_scores, fname, window=short_window)
                new_ic["factor_name"] = fname
                new_ic["horizon"] = 1
                new_ic["metric_name"] = "ff_return_signal"
                frames.append(new_ic)
        # Price-based: skip — no window parameter to vary

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def compare_window_half_lives(
    post_peak_36: dict,
    post_peak_12: dict,
    regime_labels: pd.DataFrame,
) -> pd.DataFrame:
    """Compare regime-conditional half-lives between 36-month and 12-month IC windows.

    Only includes FF-based factors (price-based IC has no window to vary).
    """
    # Filter to FF factors present in both
    ff_factors = set(post_peak_12.keys())
    seg_36 = {k: v for k, v in post_peak_36.items() if k in ff_factors}
    seg_12 = {k: v for k, v in post_peak_12.items() if k in ff_factors}

    if not seg_36 or not seg_12:
        return pd.DataFrame()

    fit_36 = fit_regime_conditional_decay(seg_36, regime_labels)
    fit_12 = fit_regime_conditional_decay(seg_12, regime_labels)

    merged = fit_36.merge(
        fit_12, on=["factor_name", "regime"], suffixes=("_w36", "_w12"), how="outer",
    )
    if "half_life_w36" in merged.columns and "half_life_w12" in merged.columns:
        merged["pct_diff"] = (
            (merged["half_life_w12"] - merged["half_life_w36"]).abs()
            / merged["half_life_w36"].clip(lower=0.1) * 100
        )
    return merged


# ── Task 6: Hypothesis H3 test ────────────────────────────────────────────

def test_h3(
    bootstrap_results: dict,
    k_regimes: int = 3,
) -> pd.DataFrame:
    """Test H3: regime-dependent decay rates.

    Primary test (paired): per-factor median λ, then paired test across regimes.
      - K=2: Wilcoxon signed-rank (n=7 factors)
      - K=3: Friedman test + pairwise Wilcoxon
    Secondary test (pooled, for reference only): pools all bootstrap λ across factors.
      - Inflates significance via large N; Cohen's d shows true effect size.
    """
    from statsmodels.stats.multitest import multipletests

    # ── Collect per-factor median λ by regime ──
    factor_regime_lambda: dict[str, dict[str, float]] = {}
    regime_lambdas_pooled: dict[str, list] = {}

    for (fname, regime), bres in bootstrap_results.items():
        if bres is None:
            continue
        factor_regime_lambda.setdefault(fname, {})[regime] = np.median(bres["lambda_samples"])
        regime_lambdas_pooled.setdefault(regime, []).extend(bres["lambda_samples"].tolist())

    regime_names = sorted(regime_lambdas_pooled.keys())
    rows = []

    if len(regime_names) < 2:
        return pd.DataFrame()

    # ── PRIMARY: paired test on per-factor median λ ──
    # Build matrix: rows = factors, columns = regimes
    factors_with_all_regimes = [
        f for f, rd in factor_regime_lambda.items()
        if all(r in rd for r in regime_names)
    ]

    if len(factors_with_all_regimes) >= 3:
        lambda_matrix = np.array([
            [factor_regime_lambda[f][r] for r in regime_names]
            for f in factors_with_all_regimes
        ])

        if k_regimes == 2 and len(regime_names) >= 2:
            # Wilcoxon signed-rank test (paired, non-parametric)
            diff = lambda_matrix[:, 0] - lambda_matrix[:, 1]
            if np.any(diff != 0):
                w_stat, w_pval = stats.wilcoxon(diff)
            else:
                w_stat, w_pval = 0.0, 1.0
            rows.append({
                "test": "paired_wilcoxon",
                "comparison": f"{regime_names[0]} vs {regime_names[1]}",
                "statistic": w_stat, "p_value": w_pval,
                "n_factors": len(factors_with_all_regimes),
                "mean_diff": np.mean(diff),
                "median_diff": np.median(diff),
            })

        elif k_regimes == 3 and len(regime_names) >= 3:
            # Friedman test (non-parametric repeated measures)
            f_stat, f_pval = stats.friedmanchisquare(*[lambda_matrix[:, i] for i in range(len(regime_names))])
            rows.append({
                "test": "paired_friedman",
                "comparison": " vs ".join(regime_names),
                "statistic": f_stat, "p_value": f_pval,
                "n_factors": len(factors_with_all_regimes),
            })

            # Pairwise Wilcoxon post-hoc
            pairwise_pvals, pairwise_rows = [], []
            for i in range(len(regime_names)):
                for j in range(i + 1, len(regime_names)):
                    diff = lambda_matrix[:, i] - lambda_matrix[:, j]
                    if np.any(diff != 0):
                        w_s, w_p = stats.wilcoxon(diff)
                    else:
                        w_s, w_p = 0.0, 1.0
                    pr = {
                        "test": "paired_wilcoxon_posthoc",
                        "comparison": f"{regime_names[i]} vs {regime_names[j]}",
                        "statistic": w_s, "p_value_raw": w_p,
                        "n_factors": len(factors_with_all_regimes),
                        "mean_diff": np.mean(diff),
                    }
                    pairwise_pvals.append(w_p)
                    pairwise_rows.append(pr)

            if pairwise_pvals:
                _, pvals_adj, _, _ = multipletests(pairwise_pvals, method="fdr_by")
                for row, pa in zip(pairwise_rows, pvals_adj):
                    row["p_value_bhy"] = pa
            rows.extend(pairwise_rows)

    # Per-factor median λ table (for transparency)
    for f in factors_with_all_regimes:
        row = {"test": "per_factor_median_lambda", "comparison": f}
        for r in regime_names:
            row[f"lambda_{r}"] = factor_regime_lambda[f][r]
        rows.append(row)

    # ── SECONDARY: pooled test (for reference, large-N inflated) ──
    if k_regimes == 3 and len(regime_names) >= 3:
        groups = [np.array(regime_lambdas_pooled[r]) for r in regime_names]
        f_stat, p_anova = stats.f_oneway(*groups)
        rows.append({
            "test": "pooled_anova (reference only)",
            "comparison": " vs ".join(regime_names),
            "statistic": f_stat, "p_value": p_anova,
            "note": "inflated by large N from cross-factor pooling",
        })

        for i in range(len(regime_names)):
            for j in range(i + 1, len(regime_names)):
                ga, gb = groups[i], groups[j]
                t_s, p_v = stats.ttest_ind(ga, gb, equal_var=False)
                ps = np.sqrt((np.var(ga) + np.var(gb)) / 2)
                rows.append({
                    "test": "pooled_welch_t (reference only)",
                    "comparison": f"{regime_names[i]} vs {regime_names[j]}",
                    "statistic": t_s, "p_value": p_v,
                    "cohens_d": (np.mean(ga) - np.mean(gb)) / ps if ps > 0 else 0,
                    "n_a": len(ga), "n_b": len(gb),
                })

    # Per-regime summary
    for r in regime_names:
        la = np.array(regime_lambdas_pooled[r])
        rows.append({
            "test": "regime_summary", "comparison": r,
            "mean_lambda": np.mean(la), "std_lambda": np.std(la),
            "median_lambda": np.median(la),
            "mean_half_life": np.mean(np.log(2) / np.clip(la, 1e-10, None)),
            "n_bootstrap_total": len(la),
        })

    return pd.DataFrame(rows)


# ── Task 7: Bootstrap CIs for all (factor, regime) pairs ──────────────────

def compute_all_bootstrap_cis(
    post_peak_segments: dict,
    regime_labels: pd.DataFrame,
    n_bootstrap: int = 1000,
    block_length: int = 6,
) -> tuple[pd.DataFrame, dict]:
    """Run block bootstrap for each (factor, regime) pair.

    Returns (summary_df, raw_results_dict).
    """
    rl = regime_labels.copy()
    rl["date"] = pd.to_datetime(rl["date"])

    rows = []
    raw = {}

    for fname, seg in post_peak_segments.items():
        ic_s = seg["post_peak_series"]
        ic_frame = pd.DataFrame({
            "date": ic_s.index, "ic": ic_s.values, "time_t": seg["time_index"],
        })
        merged = ic_frame.merge(rl[["date", "regime_name"]], on="date", how="inner")

        for rname in sorted(merged["regime_name"].unique()):
            rd = merged[merged["regime_name"] == rname]
            bres = bootstrap_half_life(
                rd["ic"].values, rd["time_t"].values,
                n_bootstrap=n_bootstrap, block_length=block_length,
            )
            raw[(fname, rname)] = bres

            row = {"factor_name": fname, "regime": rname, "n_months": len(rd)}
            if bres is not None:
                row.update({
                    "median_half_life": bres["median_half_life"],
                    "ci_lower": bres["ci_lower"],
                    "ci_upper": bres["ci_upper"],
                    "mean_lambda": bres["mean_lambda"],
                    "std_lambda": bres["std_lambda"],
                    "n_successful": bres["n_successful"],
                    "n_filtered": bres["n_filtered"],
                })
            rows.append(row)

    return pd.DataFrame(rows), raw


# ── Task 8: Visualization ─────────────────────────────────────────────────

def plot_unconditional_decay(post_peak_segments: dict, uncond_fits: pd.DataFrame):
    """Per factor: IC scatter + fitted exponential decay curve."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for fname, seg in post_peak_segments.items():
        ic_s = seg["post_peak_series"]
        t = seg["time_index"]

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.scatter(ic_s.index, ic_s.values, alpha=0.4, s=12, color="steelblue", label="Monthly IC")

        # Overlay fitted exponential
        exp_row = uncond_fits[
            (uncond_fits["factor_name"] == fname) & (uncond_fits["model"] == "exponential")
        ]
        if not exp_row.empty:
            A = exp_row["A"].values[0]
            lam = exp_row["lambda"].values[0]
            c = exp_row["c"].values[0]
            r2 = exp_row["r_squared"].values[0]
            hl = exp_row["half_life"].values[0]
            boundary = exp_row["boundary_hit"].values[0] if "boundary_hit" in exp_row.columns else False

            y_fit = A * np.exp(-lam * t) + c
            label = f"Exp decay (λ={lam:.4f}, t½={hl:.1f}m, R²={r2:.3f})"
            if boundary:
                label += " [BOUNDARY HIT]"

            # Add DW info if available
            dw_col = "durbin_watson"
            if dw_col in exp_row.columns and pd.notna(exp_row[dw_col].values[0]):
                dw = exp_row[dw_col].values[0]
                if dw < 1.0:
                    label += f" [DW={dw:.2f}, autocorr!]"

            ax.plot(ic_s.index, y_fit, color="red", linewidth=2, label=label)

        ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
        ax.set_title(f"Unconditional Decay: {fname}")
        ax.set_xlabel("Date")
        ax.set_ylabel("IC")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"phase3_decay_unconditional_{fname}.png", dpi=150)
        plt.close(fig)

    print(f"Saved {len(post_peak_segments)} unconditional decay plots")


def plot_regime_conditional_decay(
    post_peak_segments: dict,
    regime_labels: pd.DataFrame,
    regime_fits: pd.DataFrame,
):
    """Per factor: regime-colored scatter + separate decay curves."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rl = regime_labels.copy()
    rl["date"] = pd.to_datetime(rl["date"])
    regime_colors = {"bull": "green", "neutral": "gold", "crisis": "red",
                     "risk-on": "green", "risk-off": "red"}

    for fname, seg in post_peak_segments.items():
        ic_s = seg["post_peak_series"]
        ic_frame = pd.DataFrame({"date": ic_s.index, "ic": ic_s.values, "time_t": seg["time_index"]})
        merged = ic_frame.merge(rl[["date", "regime_name"]], on="date", how="inner")

        fig, ax = plt.subplots(figsize=(12, 5))

        for rname in sorted(merged["regime_name"].unique()):
            rd = merged[merged["regime_name"] == rname]
            color = regime_colors.get(rname, "gray")
            ax.scatter(rd["date"], rd["ic"], alpha=0.4, s=12, color=color, label=f"{rname} IC")

            # Overlay fitted curve (only for exponential fits, not fallback linear)
            fit_row = regime_fits[
                (regime_fits["factor_name"] == fname) & (regime_fits["regime"] == rname)
            ]
            if (not fit_row.empty and "lambda" in fit_row.columns
                    and pd.notna(fit_row["lambda"].values[0])
                    and fit_row["model_used"].values[0] == "exponential"):
                A = fit_row["A"].values[0]
                lam = fit_row["lambda"].values[0]
                c_val = fit_row["c"].values[0]
                t_sorted = np.sort(rd["time_t"].values)
                y_fit = A * np.exp(-lam * t_sorted) + c_val
                dates_sorted = rd.sort_values("time_t")["date"].values
                ax.plot(dates_sorted, y_fit, color=color, linewidth=2, linestyle="--",
                        label=f"{rname} fit (λ={lam:.4f})")

        ax.axhline(0, color="black", linewidth=0.5, linestyle="--")
        ax.set_title(f"Regime-Conditional Decay: {fname}")
        ax.set_xlabel("Date")
        ax.set_ylabel("IC")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"phase3_decay_regime_{fname}.png", dpi=150)
        plt.close(fig)

    print(f"Saved {len(post_peak_segments)} regime-conditional decay plots")


def plot_half_life_summary(bootstrap_df: pd.DataFrame):
    """Bar chart: half-life by factor and regime with bootstrap CI error bars.

    Uses log scale to handle wide CI ranges.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = bootstrap_df.dropna(subset=["median_half_life"]).copy()
    if df.empty:
        print("No bootstrap results to plot")
        return

    regimes = sorted(df["regime"].unique())
    factors = sorted(df["factor_name"].unique())
    regime_colors = {"bull": "green", "neutral": "gold", "crisis": "red",
                     "risk-on": "green", "risk-off": "red"}

    n_regimes = len(regimes)
    n_factors = len(factors)
    x = np.arange(n_factors)
    width = 0.8 / n_regimes

    fig, ax = plt.subplots(figsize=(14, 6))
    for i, rname in enumerate(regimes):
        rd = df[df["regime"] == rname].set_index("factor_name")
        vals = [rd.loc[f, "median_half_life"] if f in rd.index else 0 for f in factors]
        # Cap error bars at 200 months for readability
        lo = [min(rd.loc[f, "median_half_life"] - rd.loc[f, "ci_lower"], 200)
              if f in rd.index else 0 for f in factors]
        hi = [min(rd.loc[f, "ci_upper"] - rd.loc[f, "median_half_life"], 200)
              if f in rd.index else 0 for f in factors]
        color = regime_colors.get(rname, "gray")
        ax.bar(x + i * width, vals, width, yerr=[lo, hi], capsize=3,
               color=color, alpha=0.7, label=rname)

    ax.set_yscale("log")
    ax.set_xticks(x + width * (n_regimes - 1) / 2)
    ax.set_xticklabels(factors, rotation=30, ha="right")
    ax.set_ylabel("Half-Life (months, log scale)")
    ax.set_title("Factor Half-Life by Regime (with 95% Bootstrap CI, capped at ±200m)")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "phase3_half_life_summary.png", dpi=150)
    plt.close(fig)
    print("Saved half-life summary bar chart (log scale)")


# ── Task 9: Synthetic validation ───────────────────────────────────────────

def validate_on_synthetic() -> dict:
    """Apply decay pipeline to synthetic IC with known λ per regime.

    True parameters: λ_0 = 0.01, λ_1 = 0.05, A = 0.05, c = 0.01.
    """
    syn = pd.read_parquet(PROCESSED_DIR / "synthetic_ic.parquet")
    syn["date"] = pd.to_datetime(syn["date"])

    results = {"true_lambda_0": 0.01, "true_lambda_1": 0.05}

    for regime_val in [0, 1]:
        rd = syn[syn["regime"] == regime_val].copy()
        # Compute local time within each contiguous segment
        rd = rd.sort_values("date").reset_index(drop=True)
        local_t = np.zeros(len(rd))
        for i in range(1, len(rd)):
            # Check if consecutive months (same regime segment)
            prev_idx = syn.index[syn["date"] == rd["date"].iloc[i - 1]][0]
            curr_idx = syn.index[syn["date"] == rd["date"].iloc[i]][0]
            if curr_idx == prev_idx + 1:
                local_t[i] = local_t[i - 1] + 1
            # else: new segment, local_t stays 0

        fit = fit_exponential_decay(rd["ic"].values, local_t)
        boot = bootstrap_half_life(rd["ic"].values, local_t, n_bootstrap=1000, block_length=6)

        results[f"regime_{regime_val}_n"] = len(rd)
        if fit:
            results[f"regime_{regime_val}_lambda_point"] = fit["lambda"]
            results[f"regime_{regime_val}_r_squared"] = fit["r_squared"]
            results[f"regime_{regime_val}_boundary_hit"] = fit["boundary_hit"]
        if boot:
            results[f"regime_{regime_val}_lambda_boot_mean"] = boot["mean_lambda"]
            results[f"regime_{regime_val}_lambda_boot_ci"] = (
                np.percentile(boot["lambda_samples"], 2.5),
                np.percentile(boot["lambda_samples"], 97.5),
            )
            true_lam = 0.01 if regime_val == 0 else 0.05
            ci = results[f"regime_{regime_val}_lambda_boot_ci"]
            results[f"regime_{regime_val}_true_within_ci"] = ci[0] <= true_lam <= ci[1]

    return results


# ── CLI entry point ────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="FADE Phase 3: Decay Analysis")
    parser.add_argument("--task", type=int, help="Run specific task (2-9)")
    parser.add_argument("--all", action="store_true", help="Run all tasks")
    args = parser.parse_args()

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    ic_df = pd.read_parquet(PROCESSED_DIR / "ic_series.parquet")
    regime_labels = pd.read_parquet(PROCESSED_DIR / "regime_labels.parquet")

    # ── Task 2: Identify post-peak segments ──
    if args.all or args.task == 2:
        print("\n=== Task 2: Identifying post-peak IC segments ===")
        segments = identify_post_peak_segments(ic_df)
        for fname, seg in segments.items():
            print(f"  {fname}: {seg['decision']} ({seg['n_obs']} obs, mean IC = {seg['overall_mean_ic']:.4f})")

    # ── Task 3: Unconditional decay fits ──
    if args.all or args.task == 3:
        print("\n=== Task 3: Fitting unconditional decay models ===")
        segments = identify_post_peak_segments(ic_df)
        uncond = fit_unconditional_decay(segments)
        uncond.to_csv(TABLES_DIR / "unconditional_decay_fits.csv", index=False)

        exp = uncond[uncond["model"] == "exponential"]
        print(exp[["factor_name", "r_squared", "half_life",
                    "lr_pvalue_vs_constant", "durbin_watson", "residual_autocorr_flag",
                    "boundary_hit"]].to_string(index=False))

    # ── Task 4: Regime-conditional decay fits ──
    if args.all or args.task == 4:
        print("\n=== Task 4: Fitting regime-conditional decay models ===")
        segments = identify_post_peak_segments(ic_df)
        regime_fits = fit_regime_conditional_decay(segments, regime_labels)
        regime_fits.to_csv(TABLES_DIR / "regime_conditional_decay_fits.csv", index=False)
        print(regime_fits[["factor_name", "regime", "model_used", "n_months",
                           "lambda", "half_life", "r_squared"]].to_string(index=False))

    # ── Task 5: Short-window IC comparison (FF-based only) ──
    if args.all or args.task == 5:
        print("\n=== Task 5: Short-window IC comparison (FF-based factors only) ===")
        print("  Note: Price-based IC is window-independent (cross-sectional), skipped.")
        segments_36 = identify_post_peak_segments(ic_df)
        ic_12 = compute_short_window_ic(ic_df, short_window=12)
        if not ic_12.empty:
            segments_12 = identify_post_peak_segments(ic_12)
            comparison = compare_window_half_lives(segments_36, segments_12, regime_labels)
            comparison.to_csv(TABLES_DIR / "regime_ic_window_comparison.csv", index=False)
            cols = [c for c in ["factor_name", "regime", "half_life_w36", "half_life_w12", "pct_diff"]
                    if c in comparison.columns]
            if cols:
                print(comparison[cols].to_string(index=False))
        else:
            print("  No FF-based factors found.")

    # ── Task 6: Hypothesis H3 test ──
    if args.all or args.task == 6:
        print("\n=== Task 6: Testing Hypothesis H3 ===")
        segments = identify_post_peak_segments(ic_df)
        print("  Running bootstrap for K=3...")
        _, boot_raw_k3 = compute_all_bootstrap_cis(segments, regime_labels)
        h3_k3 = test_h3(boot_raw_k3, k_regimes=3)
        h3_k3.to_csv(TABLES_DIR / "regime_decay_test_results.csv", index=False)
        print(h3_k3.to_string(index=False))

        # K=2 robustness
        rl_k2_path = PROCESSED_DIR / "regime_labels_k2.parquet"
        if rl_k2_path.exists():
            print("\n  K=2 robustness check...")
            rl_k2 = pd.read_parquet(rl_k2_path)
            _, boot_raw_k2 = compute_all_bootstrap_cis(segments, rl_k2)
            h3_k2 = test_h3(boot_raw_k2, k_regimes=2)
            print(h3_k2.to_string(index=False))

    # ── Task 7: Bootstrap CIs ──
    if args.all or args.task == 7:
        print("\n=== Task 7: Bootstrap confidence intervals ===")
        segments = identify_post_peak_segments(ic_df)
        boot_df, _ = compute_all_bootstrap_cis(segments, regime_labels)
        boot_df.to_csv(TABLES_DIR / "half_life_bootstrap_ci.csv", index=False)
        print(boot_df.to_string(index=False))

    # ── Task 8: Visualizations ──
    if args.all or args.task == 8:
        print("\n=== Task 8: Generating visualizations ===")
        segments = identify_post_peak_segments(ic_df)
        uncond = fit_unconditional_decay(segments)
        plot_unconditional_decay(segments, uncond)

        regime_fits = fit_regime_conditional_decay(segments, regime_labels)
        plot_regime_conditional_decay(segments, regime_labels, regime_fits)

        boot_df, _ = compute_all_bootstrap_cis(segments, regime_labels)
        plot_half_life_summary(boot_df)

    # ── Task 9: Synthetic validation ──
    if args.all or args.task == 9:
        print("\n=== Task 9: Synthetic data validation ===")
        syn_results = validate_on_synthetic()
        for k, v in syn_results.items():
            print(f"  {k}: {v}")

    print("\nPhase 3 complete.")
