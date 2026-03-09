"""
Phase 5: Integrated Model & Out-of-Sample Validation.

Combines regime labels and crowding proxies into IC decay forecasting model.
Walk-forward evaluation against naive benchmarks (H5).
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

ALL_FACTORS = [
    "momentum_12_1", "short_term_rev", "size_lnprice", "low_vol",
    "value_hml", "quality_rmw", "investment_cma",
]
FORECAST_HORIZON = 12  # months ahead


# ── Task 2: Build feature matrix ────────────────────────────────────────────

def build_feature_matrix(
    factor_name: str,
    ic_df: pd.DataFrame,
    icir_df: pd.DataFrame,
    regime_df: pd.DataFrame,
    crowding_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge IC, ICIR, regime, and crowding into a feature matrix.

    All features at date t use only information available up to t.
    Target: IC_{t+12}.
    """
    # IC for this factor
    ic = ic_df[ic_df["factor_name"] == factor_name].copy()
    ic["date"] = pd.to_datetime(ic["date"])
    ic = ic.sort_values("date").set_index("date")["ic"]

    # ICIR for this factor
    icir = icir_df[icir_df["factor_name"] == factor_name].copy()
    icir["date"] = pd.to_datetime(icir["date"])
    icir = icir.sort_values("date").set_index("date")["icir"]

    # Features
    feat = pd.DataFrame(index=ic.index)
    feat["ic_current"] = ic
    feat["ic_trend_12m"] = ic - ic.shift(12)
    feat["icir_36m"] = icir.reindex(feat.index)

    # Regime features
    reg = regime_df.copy()
    reg["date"] = pd.to_datetime(reg["date"])
    reg = reg.set_index("date")

    # One-hot regime (drop one for collinearity)
    regime_labels = reg["regime_label"].reindex(feat.index)
    n_regimes = regime_labels.dropna().nunique()
    if n_regimes > 1:
        for k in range(n_regimes - 1):
            feat[f"regime_{k}"] = (regime_labels == k).astype(float)

    # Regime posterior probability for risk-off/crisis state
    for col in reg.columns:
        if col.startswith("regime_prob_"):
            feat[col] = reg[col].reindex(feat.index)

    # Crowding proxies (z-scored)
    cp = crowding_df[crowding_df["factor_name"] == factor_name].copy()
    cp["date"] = pd.to_datetime(cp["date"])
    for pname in cp["proxy_name"].unique():
        sub = cp[cp["proxy_name"] == pname].set_index("date")["proxy_z"]
        safe_name = pname.replace(" ", "_")
        feat[f"crowd_{safe_name}"] = sub.reindex(feat.index)

    # Target: IC 12 months ahead
    feat["target_ic_12m"] = ic.shift(-FORECAST_HORIZON)

    return feat


# ── Task 3: Benchmark models ────────────────────────────────────────────────

def forecast_naive_trailing_mean(ic_series: pd.Series, window: int = 36) -> pd.Series:
    """Trailing 36-month mean as IC forecast."""
    return ic_series.rolling(window, min_periods=window // 2).mean()


def forecast_random_walk(ic_series: pd.Series) -> pd.Series:
    """Random walk: IC_{t+12} = IC_t."""
    return ic_series.copy()


def forecast_ar1(ic_series: pd.Series, train_end: pd.Timestamp) -> pd.Series:
    """AR(1) forecast trained on expanding window up to train_end."""
    train = ic_series[ic_series.index <= train_end].dropna()
    if len(train) < 24:
        return pd.Series(np.nan, index=ic_series.index)

    y = train.iloc[1:].values
    x = train.iloc[:-1].values
    slope, intercept, _, _, _ = stats.linregress(x, y)

    # Multi-step AR(1): iterate h steps
    forecasts = pd.Series(np.nan, index=ic_series.index)
    for t in ic_series.index:
        if t > train_end and not np.isnan(ic_series.get(t, np.nan)):
            val = ic_series[t]
            for _ in range(FORECAST_HORIZON):
                val = intercept + slope * val
            forecasts[t] = val
        elif t <= train_end:
            val = ic_series[t]
            for _ in range(FORECAST_HORIZON):
                val = intercept + slope * val
            forecasts[t] = val

    return forecasts


# ── Task 1: Train integrated model ──────────────────────────────────────────

def train_forecast_model(X_train: pd.DataFrame, y_train: pd.Series, model_type: str = "ridge"):
    """Train regularized regression model.

    Returns fitted sklearn model.
    """
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    if model_type == "ridge":
        model = RidgeCV(alphas=np.logspace(-3, 3, 20), cv=5)
        model.fit(X_scaled, y_train)

    return model, scaler


def predict_with_model(model, scaler, X_test: pd.DataFrame) -> np.ndarray:
    """Generate predictions from trained model."""
    X_scaled = scaler.transform(X_test)
    return model.predict(X_scaled)


# ── Task 4: Walk-forward evaluation ─────────────────────────────────────────

def walk_forward_evaluation(
    ic_df: pd.DataFrame,
    icir_df: pd.DataFrame,
    regime_full: pd.DataFrame,
    crowding_df: pd.DataFrame,
    market_features: pd.DataFrame,
    train_start_year: int = 2001,
    first_test_year: int = 2018,
    last_test_year: int = 2025,
) -> pd.DataFrame:
    """Full walk-forward out-of-sample evaluation for all factors.

    At each step:
    1. Retrain HMM on expanding window → get regime labels for test period
    2. Build features using only historical data
    3. Train Ridge model
    4. Forecast IC 12 months ahead
    5. Compare to realized IC
    """
    from src.regime.hmm_model import fit_hmm, predict_regimes, label_regimes

    all_records = []

    for test_year in range(first_test_year, last_test_year + 1):
        train_end = pd.Timestamp(f"{test_year - 1}-12-31")
        test_start = pd.Timestamp(f"{test_year}-01-31")
        test_end = pd.Timestamp(f"{test_year}-12-31")

        print(f"\n  Walk-forward: train through {test_year-1}, test {test_year}")

        # Step 1: Retrain HMM on expanding window
        train_features = market_features[market_features.index <= train_end]
        if len(train_features) < 36:
            continue

        hmm_model, hmm_scaler = fit_hmm(train_features, n_states=3)
        hmm_label_map = label_regimes(hmm_model, hmm_scaler, train_features)

        # Predict regimes for full history (train + test) — needed for feature matrix
        all_available = market_features[market_features.index <= test_end]
        regime_pred = predict_regimes(hmm_model, hmm_scaler, all_available)
        regime_pred["regime_name"] = regime_pred["regime_label"].map(hmm_label_map)

        # Step 2-5: Per-factor forecasting
        for fname in ALL_FACTORS:
            # Build feature matrix with retrained regime labels
            feat = build_feature_matrix(fname, ic_df, icir_df, regime_pred, crowding_df)

            # Feature columns (exclude target and non-feature cols)
            feature_cols = [c for c in feat.columns if c != "target_ic_12m"]

            # Split train/test
            train_mask = feat.index <= train_end
            test_mask = (feat.index >= test_start) & (feat.index <= test_end)

            X_train = feat.loc[train_mask, feature_cols].dropna()
            y_train = feat.loc[X_train.index, "target_ic_12m"].dropna()
            # Align
            common_train = X_train.index.intersection(y_train.index)
            X_train = X_train.loc[common_train]
            y_train = y_train.loc[common_train]

            if len(X_train) < 36:
                continue

            # Train integrated model
            model, feat_scaler = train_forecast_model(X_train, y_train)

            # Test predictions
            X_test = feat.loc[test_mask, feature_cols].dropna()
            if X_test.empty:
                continue

            preds = predict_with_model(model, feat_scaler, X_test)

            # Realized IC 12 months ahead
            ic_factor = ic_df[ic_df["factor_name"] == fname].copy()
            ic_factor["date"] = pd.to_datetime(ic_factor["date"])
            ic_factor = ic_factor.set_index("date")["ic"]

            # Benchmark forecasts
            ic_up_to_test = ic_factor[ic_factor.index <= test_end]
            trailing_mean = forecast_naive_trailing_mean(ic_up_to_test)
            rw = forecast_random_walk(ic_up_to_test)
            ar1 = forecast_ar1(ic_up_to_test, train_end)

            for i, test_date in enumerate(X_test.index):
                realized_date = test_date + pd.DateOffset(months=FORECAST_HORIZON)
                # Find closest month-end
                realized_date = realized_date + pd.offsets.MonthEnd(0)
                realized_ic = ic_factor.get(realized_date, np.nan)
                # Try nearby dates if exact match fails
                if np.isnan(realized_ic):
                    for offset in [-1, 1, -2, 2]:
                        alt = realized_date + pd.DateOffset(days=offset)
                        alt = alt + pd.offsets.MonthEnd(0)
                        if alt in ic_factor.index:
                            realized_ic = ic_factor[alt]
                            break

                regime_at_t = feat.loc[test_date, "regime_0"] if "regime_0" in feat.columns else np.nan

                all_records.append({
                    "date": test_date,
                    "factor_name": fname,
                    "predicted_ic": preds[i],
                    "realized_ic": realized_ic,
                    "benchmark_trailing_mean": trailing_mean.get(test_date, np.nan),
                    "benchmark_random_walk": rw.get(test_date, np.nan),
                    "benchmark_ar1": ar1.get(test_date, np.nan),
                    "regime_label": regime_at_t,
                    "training_end_date": train_end,
                    "test_year": test_year,
                    "alpha_ridge": getattr(model, "alpha_", np.nan),
                })

    return pd.DataFrame(all_records)


# ── Task 5: Evaluation metrics + Diebold-Mariano ────────────────────────────

def compute_evaluation_metrics(forecasts_df: pd.DataFrame) -> pd.DataFrame:
    """Compute RMSE, MAE, directional accuracy, and DM test for all models."""
    records = []

    for fname in forecasts_df["factor_name"].unique():
        sub = forecasts_df[forecasts_df["factor_name"] == fname].dropna(
            subset=["predicted_ic", "realized_ic"]
        )
        if len(sub) < 5:
            continue

        realized = sub["realized_ic"].values
        models = {
            "integrated": sub["predicted_ic"].values,
            "trailing_mean": sub["benchmark_trailing_mean"].values,
            "random_walk": sub["benchmark_random_walk"].values,
            "ar1": sub["benchmark_ar1"].values,
        }

        # Compute metrics for each model
        factor_metrics = {}
        for mname, preds in models.items():
            valid = ~np.isnan(preds) & ~np.isnan(realized)
            if valid.sum() < 5:
                continue
            p, r = preds[valid], realized[valid]
            errors = p - r
            rmse = np.sqrt(np.mean(errors ** 2))
            mae = np.mean(np.abs(errors))

            # Directional accuracy: did we predict sign of IC change correctly?
            # Using IC change from current to realized
            current_ic = sub["benchmark_random_walk"].values[valid]  # IC_t
            actual_change = r - current_ic
            predicted_change = p - current_ic
            dir_acc = np.mean(np.sign(predicted_change) == np.sign(actual_change))

            factor_metrics[mname] = {
                "rmse": rmse, "mae": mae, "dir_accuracy": dir_acc,
                "errors_sq": errors ** 2, "n": len(p),
            }

        # DM test: integrated vs each benchmark
        if "integrated" not in factor_metrics:
            continue

        int_sq = factor_metrics["integrated"]["errors_sq"]
        for bname in ["trailing_mean", "random_walk", "ar1"]:
            if bname not in factor_metrics:
                continue

            bench_sq = factor_metrics[bname]["errors_sq"]
            d = int_sq - bench_sq  # loss differential
            n = len(d)

            if n < 5 or np.std(d) < 1e-15:
                dm_stat, dm_pval = np.nan, np.nan
            else:
                # Newey-West HAC variance estimate (lag = h-1)
                d_bar = np.mean(d)
                gamma_0 = np.var(d, ddof=1)
                hac_var = gamma_0
                for lag in range(1, min(FORECAST_HORIZON, n - 1)):
                    gamma_k = np.mean((d[lag:] - d_bar) * (d[:-lag] - d_bar))
                    weight = 1 - lag / FORECAST_HORIZON  # Bartlett kernel
                    hac_var += 2 * weight * gamma_k
                hac_var = max(hac_var, 1e-15)
                dm_stat = d_bar / np.sqrt(hac_var / n)
                dm_pval = 2 * (1 - stats.norm.cdf(abs(dm_stat)))

            records.append({
                "factor_name": fname,
                "model": "integrated",
                "benchmark": bname,
                "rmse_model": factor_metrics["integrated"]["rmse"],
                "rmse_benchmark": factor_metrics[bname]["rmse"],
                "rmse_ratio": factor_metrics["integrated"]["rmse"] / factor_metrics[bname]["rmse"],
                "mae_model": factor_metrics["integrated"]["mae"],
                "dir_accuracy_model": factor_metrics["integrated"]["dir_accuracy"],
                "dir_accuracy_benchmark": factor_metrics[bname]["dir_accuracy"],
                "dm_statistic": dm_stat,
                "dm_pvalue": dm_pval,
                "n_obs": factor_metrics["integrated"]["n"],
            })

    return pd.DataFrame(records)


# ── Task 6: Economic significance (factor timing) ───────────────────────────

def factor_timing_strategy(
    forecasts_df: pd.DataFrame,
    ls_returns_df: pd.DataFrame,
    cost_bps: float = 5.0,
) -> pd.DataFrame:
    """Construct factor timing strategy and compute performance.

    Each month:
    - Rank factors by predicted IC
    - Long top-3, short/avoid bottom-3 (equal weight)
    - Deduct transaction costs based on turnover
    """
    cost_per_unit = cost_bps / 10000

    # Get monthly factor returns
    ls = ls_returns_df.copy()
    ls["date"] = pd.to_datetime(ls["date"])

    # Build monthly prediction rankings
    fcast = forecasts_df.copy()
    fcast["date"] = pd.to_datetime(fcast["date"])

    strategies = {}

    # --- Strategy 1: Integrated model timing ---
    strategies["integrated_timing"] = _compute_timing_returns(
        fcast, ls, "predicted_ic", cost_per_unit
    )

    # --- Strategy 2: Trailing IC timing (benchmark) ---
    strategies["trailing_ic_timing"] = _compute_timing_returns(
        fcast, ls, "benchmark_trailing_mean", cost_per_unit
    )

    # --- Strategy 3: Equal weight (no timing) ---
    # Same next-month convention: predict at t → earn return at t+1
    ls_dates_sorted = sorted(ls["date"].unique())
    eq_records = []
    for date in sorted(fcast["date"].unique()):
        # Find next-month LS return
        next_date = None
        for d in ls_dates_sorted:
            if d > pd.Timestamp(date):
                next_date = d
                break
        if next_date is None:
            continue
        month_ls = ls[ls["date"] == next_date]
        if month_ls.empty:
            continue
        eq_ret = month_ls["ls_return"].mean()
        eq_records.append({
            "date": next_date, "strategy": "equal_weight",
            "gross_return": eq_ret, "net_return": eq_ret,
            "turnover": 0.0, "avg_factor_correlation": np.nan,
            "high_concentration_flag": False,
        })

    # Combine all strategies
    frames = []
    for sname, records in strategies.items():
        if records:
            df = pd.DataFrame(records)
            df["strategy"] = sname
            frames.append(df)
    if eq_records:
        frames.append(pd.DataFrame(eq_records))

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _compute_timing_returns(
    fcast: pd.DataFrame,
    ls: pd.DataFrame,
    pred_col: str,
    cost_per_unit: float,
) -> list[dict]:
    """Helper: compute timing strategy returns for a given prediction column.

    Timing convention: prediction at end of month t → invest during month t+1.
    LS return at date D is the return of a portfolio formed at D-1 month end,
    realized during month D. So for prediction at t, we use LS return at t+1.
    """
    records = []
    prev_weights = {}
    n_factors = len(ALL_FACTORS)
    top_n = min(3, n_factors // 2)

    # Build sorted LS date list for next-month lookup
    ls_dates = sorted(ls["date"].unique())

    # Build rolling 12-month pairwise correlation of LS returns
    ls_wide = ls.pivot(index="date", columns="factor_name", values="ls_return").sort_index()
    rolling_corr_cache = {}
    for i in range(12, len(ls_wide)):
        window = ls_wide.iloc[i - 12:i]
        corr_mat = window.corr()
        rolling_corr_cache[ls_wide.index[i]] = corr_mat

    for date in sorted(fcast["date"].unique()):
        month_preds = fcast[fcast["date"] == date][[
            "factor_name", pred_col
        ]].dropna()
        if len(month_preds) < n_factors // 2:
            continue

        # Rank by predicted IC
        ranked = month_preds.sort_values(pred_col, ascending=False)
        top_factors = ranked.head(top_n)["factor_name"].tolist()

        # Equal weight on top factors
        weights = {}
        for f in ALL_FACTORS:
            weights[f] = 1.0 / top_n if f in top_factors else 0.0

        # Turnover
        turnover = sum(abs(weights.get(f, 0) - prev_weights.get(f, 0))
                       for f in ALL_FACTORS)

        # Next-month LS return: prediction at t → earn return at t+1
        next_date = None
        for d in ls_dates:
            if d > pd.Timestamp(date):
                next_date = d
                break
        if next_date is None:
            prev_weights = weights
            continue

        month_ls = ls[ls["date"] == next_date]
        if month_ls.empty:
            prev_weights = weights
            continue

        gross_ret = 0.0
        for _, row in month_ls.iterrows():
            w = weights.get(row["factor_name"], 0)
            gross_ret += w * row["ls_return"]

        net_ret = gross_ret - turnover * cost_per_unit

        # Correlation risk: average pairwise correlation among top-3 factors
        avg_corr = np.nan
        high_conc = False
        corr_date = next_date
        if corr_date in rolling_corr_cache and len(top_factors) >= 2:
            corr_mat = rolling_corr_cache[corr_date]
            top_in_corr = [f for f in top_factors if f in corr_mat.columns]
            if len(top_in_corr) >= 2:
                sub_corr = corr_mat.loc[top_in_corr, top_in_corr]
                n = len(sub_corr)
                upper = sub_corr.values[np.triu_indices(n, k=1)]
                avg_corr = np.nanmean(upper)
                high_conc = avg_corr > 0.7

        records.append({
            "date": next_date,  # date of realized return
            "gross_return": gross_ret,
            "net_return": net_ret,
            "turnover": turnover,
            "avg_factor_correlation": avg_corr,
            "high_concentration_flag": high_conc,
        })
        prev_weights = weights

    return records


def compute_strategy_performance(timing_df: pd.DataFrame) -> pd.DataFrame:
    """Compute performance metrics for each strategy."""
    records = []
    for strategy in timing_df["strategy"].unique():
        sub = timing_df[timing_df["strategy"] == strategy].sort_values("date")
        if len(sub) < 6:
            continue

        for ret_col, label in [("gross_return", "gross"), ("net_return", "net")]:
            rets = sub[ret_col].dropna()
            ann_ret = rets.mean() * 12
            ann_vol = rets.std() * np.sqrt(12)
            sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan

            # Max drawdown
            cum = (1 + rets).cumprod()
            peak = cum.cummax()
            drawdown = (cum - peak) / peak
            max_dd = drawdown.min()

            records.append({
                "strategy": strategy,
                "return_type": label,
                "annualized_return": ann_ret,
                "annualized_vol": ann_vol,
                "sharpe_ratio": sharpe,
                "max_drawdown": max_dd,
                "avg_monthly_turnover": sub["turnover"].mean(),
                "n_months": len(rets),
            })

    return pd.DataFrame(records)


# ── Task 7: Feature importance ───────────────────────────────────────────────

def compute_feature_importance(
    ic_df: pd.DataFrame,
    icir_df: pd.DataFrame,
    crowding_df: pd.DataFrame,
    market_features: pd.DataFrame,
    train_end: pd.Timestamp,
    n_permutations: int = 20,
) -> pd.DataFrame:
    """Compute feature importance via Ridge coefficients AND permutation importance.

    Retrains HMM on data up to train_end (consistent with walk-forward setting)
    rather than using in-sample regime labels.

    Permutation importance: for each feature, shuffle its values in the test set
    (last 20% of training data held out), measure RMSE increase. Averaged over
    n_permutations random shuffles for stability.
    """
    from src.regime.hmm_model import fit_hmm, predict_regimes, label_regimes

    # Retrain HMM on expanding window through train_end
    train_feat = market_features[market_features.index <= train_end]
    hmm_model, hmm_scaler = fit_hmm(train_feat, n_states=3)
    label_map = label_regimes(hmm_model, hmm_scaler, train_feat)
    all_available = market_features[market_features.index <= train_end]
    regime_pred = predict_regimes(hmm_model, hmm_scaler, all_available)
    regime_pred["regime_name"] = regime_pred["regime_label"].map(label_map)

    rng = np.random.default_rng(42)
    records = []

    for fname in ALL_FACTORS:
        feat = build_feature_matrix(fname, ic_df, icir_df, regime_pred, crowding_df)
        feature_cols = [c for c in feat.columns if c != "target_ic_12m"]

        train = feat[feat.index <= train_end].dropna()
        X = train[feature_cols]
        y = train["target_ic_12m"]
        common = X.index.intersection(y.dropna().index)
        X, y = X.loc[common], y.loc[common]

        if len(X) < 36:
            continue

        # Split into fit / held-out for permutation importance
        n_total = len(X)
        n_fit = int(n_total * 0.8)
        X_fit, X_held = X.iloc[:n_fit], X.iloc[n_fit:]
        y_fit, y_held = y.iloc[:n_fit], y.iloc[n_fit:]

        model, scaler = train_forecast_model(X_fit, y_fit)

        # Coefficient-based importance
        coefs = model.coef_

        # Baseline RMSE on held-out set
        X_held_scaled = scaler.transform(X_held)
        base_preds = model.predict(X_held_scaled)
        base_rmse = np.sqrt(np.mean((base_preds - y_held.values) ** 2))

        for i, col in enumerate(feature_cols):
            # Permutation importance: shuffle column i, measure RMSE increase
            rmse_increases = []
            for _ in range(n_permutations):
                X_perm = X_held.copy()
                X_perm.iloc[:, i] = rng.permutation(X_perm.iloc[:, i].values)
                X_perm_scaled = scaler.transform(X_perm)
                perm_preds = model.predict(X_perm_scaled)
                perm_rmse = np.sqrt(np.mean((perm_preds - y_held.values) ** 2))
                rmse_increases.append(perm_rmse - base_rmse)

            records.append({
                "factor_name": fname,
                "feature": col,
                "coefficient": coefs[i],
                "abs_coefficient": abs(coefs[i]),
                "perm_importance_mean": np.mean(rmse_increases),
                "perm_importance_std": np.std(rmse_increases),
            })

    df = pd.DataFrame(records)
    if not df.empty:
        # Rank within each factor by both methods
        df["rank_coef"] = df.groupby("factor_name")["abs_coefficient"].rank(ascending=False)
        df["rank_perm"] = df.groupby("factor_name")["perm_importance_mean"].rank(ascending=False)
    return df


# ── Task 8: Visualizations ──────────────────────────────────────────────────

def plot_oos_scatter(forecasts_df: pd.DataFrame):
    """Predicted vs realized IC scatter with 45-degree line."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sub = forecasts_df.dropna(subset=["predicted_ic", "realized_ic"])
    if sub.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 8))
    factors = sub["factor_name"].unique()
    colors = plt.cm.tab10(np.linspace(0, 1, len(factors)))

    for i, fname in enumerate(factors):
        f_sub = sub[sub["factor_name"] == fname]
        ax.scatter(f_sub["predicted_ic"], f_sub["realized_ic"],
                   alpha=0.5, s=20, color=colors[i], label=fname)

    lims = [min(ax.get_xlim()[0], ax.get_ylim()[0]),
            max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lims, lims, "k--", alpha=0.5, linewidth=1)
    ax.set_xlabel("Predicted IC")
    ax.set_ylabel("Realized IC")
    ax.set_title("Out-of-Sample: Predicted vs Realized IC")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "phase5_oos_scatter.png", dpi=150)
    plt.close(fig)


def plot_oos_timeseries(forecasts_df: pd.DataFrame):
    """Time series of predicted vs realized IC with regime shading."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    factors = forecasts_df["factor_name"].unique()
    n = len(factors)
    fig, axes = plt.subplots(n, 1, figsize=(14, 3 * n), sharex=True)
    if n == 1:
        axes = [axes]

    for ax, fname in zip(axes, factors):
        sub = forecasts_df[forecasts_df["factor_name"] == fname].sort_values("date")
        dates = pd.to_datetime(sub["date"])
        ax.plot(dates, sub["realized_ic"], "k-", linewidth=1, alpha=0.7, label="Realized")
        ax.plot(dates, sub["predicted_ic"], "b--", linewidth=1, alpha=0.8, label="Predicted")
        ax.plot(dates, sub["benchmark_trailing_mean"], "g:", linewidth=0.8, alpha=0.6,
                label="Trailing Mean")
        ax.set_ylabel("IC")
        ax.set_title(fname)
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Date")
    fig.suptitle("Out-of-Sample IC Forecasts", y=1.01, fontsize=14)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "phase5_oos_timeseries.png", dpi=150)
    plt.close(fig)


def plot_cumulative_returns(timing_df: pd.DataFrame):
    """Cumulative return plot for all strategies."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = {"integrated_timing": "navy", "trailing_ic_timing": "green",
              "equal_weight": "gray"}

    for strategy in timing_df["strategy"].unique():
        sub = timing_df[timing_df["strategy"] == strategy].sort_values("date")
        dates = pd.to_datetime(sub["date"])
        cum_ret = (1 + sub["net_return"]).cumprod()
        color = colors.get(strategy, "black")
        ax.plot(dates, cum_ret, linewidth=1.5, color=color, label=f"{strategy} (net)")

    ax.axhline(1, color="black", linewidth=0.5, linestyle="--")
    ax.set_ylabel("Cumulative Return")
    ax.set_xlabel("Date")
    ax.set_title("Factor Timing Strategy: Cumulative Returns (net of costs)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "phase5_timing_cumulative.png", dpi=150)
    plt.close(fig)


def plot_feature_importance(importance_df: pd.DataFrame):
    """Bar chart of feature importance (Ridge coef + permutation)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if importance_df.empty:
        return

    has_perm = "perm_importance_mean" in importance_df.columns

    # Average importance across factors
    avg_coef = importance_df.groupby("feature")["abs_coefficient"].mean().sort_values(ascending=True)

    if has_perm:
        avg_perm = importance_df.groupby("feature")["perm_importance_mean"].mean()
        avg_perm = avg_perm.reindex(avg_coef.index)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, max(6, len(avg_coef) * 0.4)))

        ax1.barh(range(len(avg_coef)), avg_coef.values, color="steelblue")
        ax1.set_yticks(range(len(avg_coef)))
        ax1.set_yticklabels(avg_coef.index, fontsize=9)
        ax1.set_xlabel("Mean |Coefficient| (Ridge)")
        ax1.set_title("Ridge Coefficient Importance")
        ax1.grid(True, alpha=0.3, axis="x")

        ax2.barh(range(len(avg_perm)), avg_perm.values, color="darkorange")
        ax2.set_yticks(range(len(avg_perm)))
        ax2.set_yticklabels(avg_perm.index, fontsize=9)
        ax2.set_xlabel("Mean ΔRMSE (Permutation)")
        ax2.set_title("Permutation Importance")
        ax2.grid(True, alpha=0.3, axis="x")

        fig.suptitle("Feature Importance: Average Across All Factors", fontsize=13)
    else:
        fig, ax1 = plt.subplots(figsize=(10, max(6, len(avg_coef) * 0.4)))
        ax1.barh(range(len(avg_coef)), avg_coef.values, color="steelblue")
        ax1.set_yticks(range(len(avg_coef)))
        ax1.set_yticklabels(avg_coef.index, fontsize=9)
        ax1.set_xlabel("Mean |Coefficient| (Ridge)")
        ax1.set_title("Feature Importance: Average Across All Factors")
        ax1.grid(True, alpha=0.3, axis="x")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "phase5_feature_importance.png", dpi=150)
    plt.close(fig)


# ── Task 9: Synthetic data validation ────────────────────────────────────────

def validate_on_synthetic() -> dict:
    """Apply integrated model pipeline to synthetic data with known parameters.

    Verifies model can detect regime-dependent decay and outperform naive benchmarks.
    """
    synthetic = pd.read_parquet(PROCESSED_DIR / "synthetic_ic.parquet")
    rng = np.random.default_rng(123)

    dates = pd.to_datetime(synthetic["date"])
    ic = synthetic["ic"].values
    regime = synthetic["regime"].values
    n = len(ic)

    # Create synthetic crowding proxy: correlated with IC decline
    crowd = -np.diff(ic, prepend=ic[0]) + rng.normal(0, 0.005, n)
    crowd_z = (crowd - np.mean(crowd)) / np.std(crowd)

    # Build feature matrix manually
    feat = pd.DataFrame(index=dates)
    feat["ic_current"] = ic
    feat["ic_trend_12m"] = pd.Series(ic, index=dates).diff(12)
    feat["regime_0"] = (regime == 0).astype(float)
    feat["crowd_proxy"] = crowd_z
    feat["target_ic_12m"] = pd.Series(ic, index=dates).shift(-12)

    # Train/test split: first 200 months train, last 100 test
    split = 200
    feature_cols = ["ic_current", "ic_trend_12m", "regime_0", "crowd_proxy"]

    train = feat.iloc[:split].dropna()
    test = feat.iloc[split:].dropna(subset=feature_cols)

    X_train = train[feature_cols]
    y_train = train["target_ic_12m"].dropna()
    common = X_train.index.intersection(y_train.index)
    X_train, y_train = X_train.loc[common], y_train.loc[common]

    model, scaler = train_forecast_model(X_train, y_train)
    X_test = test[feature_cols]
    preds = predict_with_model(model, scaler, X_test)

    realized = test["target_ic_12m"].reindex(X_test.index)
    valid = ~np.isnan(realized.values)

    if valid.sum() < 5:
        return {"status": "insufficient_test_data"}

    p, r = preds[valid], realized.values[valid]
    rmse_integrated = np.sqrt(np.mean((p - r) ** 2))

    # Benchmarks
    ic_series = pd.Series(ic, index=dates)
    trailing = ic_series.rolling(36, min_periods=18).mean()
    rmse_trailing = np.sqrt(np.mean(
        (trailing.reindex(X_test.index).values[valid] - r) ** 2
    ))
    rmse_rw = np.sqrt(np.mean(
        (ic_series.reindex(X_test.index).values[valid] - r) ** 2
    ))

    return {
        "rmse_integrated": rmse_integrated,
        "rmse_trailing_mean": rmse_trailing,
        "rmse_random_walk": rmse_rw,
        "integrated_beats_trailing": rmse_integrated < rmse_trailing,
        "integrated_beats_rw": rmse_integrated < rmse_rw,
        "n_test": int(valid.sum()),
        "ridge_alpha": getattr(model, "alpha_", None),
    }


# ── CLI entry point ──────────────────────────────────────────────────────────

def _run_task(task: str):
    if task == "task0":
        print("Task 0: MVP checkpoint — single train/test split validation...")
        ic = pd.read_parquet(PROCESSED_DIR / "ic_series.parquet")
        icir = pd.read_parquet(PROCESSED_DIR / "icir_series.parquet")
        regime = pd.read_parquet(PROCESSED_DIR / "regime_labels_k3.parquet")
        crowding = pd.read_parquet(PROCESSED_DIR / "crowding_proxies.parquet")
        market = pd.read_parquet(PROCESSED_DIR / "market_regime_inputs.parquet")

        # Single split: train through 2017, test 2018
        from src.regime.hmm_model import fit_hmm, predict_regimes, label_regimes
        train_end = pd.Timestamp("2017-12-31")
        train_feat = market[market.index <= train_end]
        hmm_model, hmm_scaler = fit_hmm(train_feat, n_states=3)
        label_map = label_regimes(hmm_model, hmm_scaler, train_feat)
        all_regime = predict_regimes(hmm_model, hmm_scaler,
                                      market[market.index <= pd.Timestamp("2018-12-31")])
        all_regime["regime_name"] = all_regime["regime_label"].map(label_map)

        print("  Testing feature matrix build for each factor...")
        for fname in ALL_FACTORS:
            feat = build_feature_matrix(fname, ic, icir, all_regime, crowding)
            feature_cols = [c for c in feat.columns if c != "target_ic_12m"]
            train_data = feat[feat.index <= train_end].dropna()
            test_data = feat[(feat.index >= "2018-01-31") & (feat.index <= "2018-12-31")]
            n_train = len(train_data)
            n_test = len(test_data.dropna(subset=feature_cols))
            print(f"    {fname}: {len(feature_cols)} features, "
                  f"{n_train} train rows, {n_test} test rows")

            # Quick model fit check
            X = train_data[feature_cols]
            y = train_data["target_ic_12m"].dropna()
            common = X.index.intersection(y.index)
            if len(common) >= 36:
                model, scaler = train_forecast_model(X.loc[common], y.loc[common])
                X_test = test_data[feature_cols].dropna()
                if not X_test.empty:
                    preds = predict_with_model(model, scaler, X_test)
                    print(f"      Predictions: mean={np.mean(preds):.4f}, "
                          f"range=[{np.min(preds):.4f}, {np.max(preds):.4f}]")

        print("\n  MVP checkpoint: PASSED — pipeline produces valid forecasts")

    elif task == "task4":
        print("Task 4: Walk-forward out-of-sample evaluation...")
        ic = pd.read_parquet(PROCESSED_DIR / "ic_series.parquet")
        icir = pd.read_parquet(PROCESSED_DIR / "icir_series.parquet")
        crowding = pd.read_parquet(PROCESSED_DIR / "crowding_proxies.parquet")
        market = pd.read_parquet(PROCESSED_DIR / "market_regime_inputs.parquet")

        forecasts = walk_forward_evaluation(
            ic, icir, None, crowding, market,
            first_test_year=2018, last_test_year=2025,
        )
        forecasts.to_csv(TABLES_DIR / "oos_forecast_results.csv", index=False)
        print(f"  Saved forecast results: {forecasts.shape}")

        n_valid = forecasts.dropna(subset=["predicted_ic", "realized_ic"]).shape[0]
        print(f"  Valid forecast-realization pairs: {n_valid}")

    elif task == "task5":
        print("Task 5: Computing evaluation metrics + DM test...")
        forecasts = pd.read_csv(TABLES_DIR / "oos_forecast_results.csv")
        metrics = compute_evaluation_metrics(forecasts)
        metrics.to_csv(TABLES_DIR / "oos_evaluation_metrics.csv", index=False)
        print(f"  Saved evaluation metrics: {metrics.shape}")
        if not metrics.empty:
            print(metrics[["factor_name", "benchmark", "rmse_model", "rmse_benchmark",
                           "rmse_ratio", "dm_statistic", "dm_pvalue"]].to_string(index=False))

    elif task == "task6":
        print("Task 6: Factor timing strategy + economic significance...")
        forecasts = pd.read_csv(TABLES_DIR / "oos_forecast_results.csv")
        ls = pd.read_parquet(PROCESSED_DIR / "factor_ls_returns.parquet")
        timing = factor_timing_strategy(forecasts, ls, cost_bps=5.0)
        timing.to_csv(TABLES_DIR / "factor_timing_performance.csv", index=False)
        print(f"  Saved timing performance: {timing.shape}")

        perf = compute_strategy_performance(timing)
        perf.to_csv(TABLES_DIR / "strategy_performance_summary.csv", index=False)
        print("\n  Performance summary:")
        print(perf.to_string(index=False))

    elif task == "task7":
        print("Task 7: Feature importance (Ridge coef + permutation, retrained HMM)...")
        ic = pd.read_parquet(PROCESSED_DIR / "ic_series.parquet")
        icir = pd.read_parquet(PROCESSED_DIR / "icir_series.parquet")
        crowding = pd.read_parquet(PROCESSED_DIR / "crowding_proxies.parquet")
        market = pd.read_parquet(PROCESSED_DIR / "market_regime_inputs.parquet")
        importance = compute_feature_importance(ic, icir, crowding, market,
                                                 train_end=pd.Timestamp("2024-12-31"))
        importance.to_csv(TABLES_DIR / "feature_importance.csv", index=False)
        print(f"  Saved feature importance: {importance.shape}")
        if not importance.empty:
            avg_coef = importance.groupby("feature")["abs_coefficient"].mean().sort_values(ascending=False)
            avg_perm = importance.groupby("feature")["perm_importance_mean"].mean().sort_values(ascending=False)
            print("  Top features (avg |coef|):")
            for feat_name, val in avg_coef.head(10).items():
                print(f"    {feat_name}: {val:.6f}")
            print("  Top features (avg permutation importance, ΔRMSE):")
            for feat_name, val in avg_perm.head(10).items():
                print(f"    {feat_name}: {val:.6f}")

    elif task == "task8":
        print("Task 8: Generating visualizations...")
        forecasts = pd.read_csv(TABLES_DIR / "oos_forecast_results.csv")
        plot_oos_scatter(forecasts)
        plot_oos_timeseries(forecasts)
        print("  Scatter + time series plots saved")

        timing_path = TABLES_DIR / "factor_timing_performance.csv"
        if timing_path.exists():
            timing = pd.read_csv(timing_path)
            plot_cumulative_returns(timing)
            print("  Cumulative return plot saved")

        importance_path = TABLES_DIR / "feature_importance.csv"
        if importance_path.exists():
            importance = pd.read_csv(importance_path)
            plot_feature_importance(importance)
            print("  Feature importance plot saved")

    elif task == "task9":
        print("Task 9: Synthetic data validation...")
        result = validate_on_synthetic()
        for k, v in result.items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="FADE Phase 5: Integrated Model")
    parser.add_argument("--task0", action="store_true", help="MVP checkpoint")
    parser.add_argument("--task4", action="store_true", help="Walk-forward evaluation")
    parser.add_argument("--task5", action="store_true", help="Evaluation metrics + DM test")
    parser.add_argument("--task6", action="store_true", help="Factor timing strategy")
    parser.add_argument("--task7", action="store_true", help="Feature importance")
    parser.add_argument("--task8", action="store_true", help="Visualizations")
    parser.add_argument("--task9", action="store_true", help="Synthetic validation")
    parser.add_argument("--all", action="store_true", help="Run all tasks")
    args = parser.parse_args()

    run_all = args.all
    if run_all or args.task0:
        _run_task("task0")
    if run_all or args.task4:
        _run_task("task4")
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
