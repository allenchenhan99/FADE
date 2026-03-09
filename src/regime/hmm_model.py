"""
Hidden Markov Model for market regime identification.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PHASE2_DIR = PROJECT_ROOT / "Phase" / "Phase2"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"


# ── Core HMM functions ───────────────────────────────────────────────────────

def fit_hmm(
    features: pd.DataFrame,
    n_states: int = 2,
    n_restarts: int = 20,
    max_iter: int = 200,
    random_seed: int = 42,
) -> tuple[GaussianHMM, StandardScaler]:
    """Fit Gaussian HMM with full covariance, multiple random restarts.

    Args:
        features: DataFrame of observable features (rows=dates, cols=features).
        n_states: Number of hidden states.
        n_restarts: Number of random restarts to find best model.
        max_iter: Max EM iterations per restart.
        random_seed: Base seed for reproducibility.

    Returns:
        (best_model, scaler) tuple.
    """
    scaler = StandardScaler()
    X = scaler.fit_transform(features.values)

    best_model = None
    best_score = -np.inf

    for i in range(n_restarts):
        model = GaussianHMM(
            n_components=n_states,
            covariance_type="full",
            n_iter=max_iter,
            tol=1e-4,
            random_state=random_seed + i,
            init_params="stmc",
        )
        try:
            model.fit(X)
            score = model.score(X)
            if score > best_score:
                best_score = score
                best_model = model
        except Exception:
            continue

    if best_model is None:
        raise RuntimeError("All HMM restarts failed")

    print(f"  Best log-likelihood ({n_states} states, {n_restarts} restarts): {best_score:.2f}")
    return best_model, scaler


def predict_regimes(
    model: GaussianHMM,
    scaler: StandardScaler,
    features: pd.DataFrame,
) -> pd.DataFrame:
    """Predict regime labels and posterior probabilities.

    Returns:
        DataFrame with columns: date, regime_label, regime_prob_0, regime_prob_1, ...
    """
    X = scaler.transform(features.values)
    labels = model.predict(X)
    posteriors = model.predict_proba(X)

    result = pd.DataFrame({"date": features.index, "regime_label": labels})
    for k in range(model.n_components):
        result[f"regime_prob_{k}"] = posteriors[:, k]

    return result


def label_regimes(
    model: GaussianHMM,
    scaler: StandardScaler,
    features: pd.DataFrame,
) -> dict:
    """Map state indices to interpretable labels based on mean market return.

    Returns:
        Dict mapping state_index -> label string.
    """
    X = scaler.transform(features.values)
    labels = model.predict(X)

    # Use realized_vol (or VIX) to label states — more robust than mean return
    # which can be near-zero and unreliable for labeling
    vol_col = None
    for candidate in ["realized_vol", "vix_close"]:
        if candidate in features.columns:
            vol_col = candidate
            break

    state_vol = {}
    for k in range(model.n_components):
        mask = labels == k
        if mask.sum() > 0:
            if vol_col is not None:
                state_vol[k] = features[vol_col].values[mask].mean()
            else:
                # Fallback: use model covariance trace as proxy for volatility
                state_vol[k] = np.trace(model.covars_[k])
        else:
            state_vol[k] = 0.0

    # Sort: lowest vol = risk-on, highest vol = risk-off
    sorted_states = sorted(state_vol.items(), key=lambda x: x[1])

    if model.n_components == 2:
        return {sorted_states[0][0]: "risk-on", sorted_states[1][0]: "risk-off"}
    elif model.n_components == 3:
        return {
            sorted_states[0][0]: "bull",
            sorted_states[1][0]: "neutral",
            sorted_states[2][0]: "crisis",
        }
    else:
        return {s[0]: f"state_{i}" for i, s in enumerate(sorted_states)}


def compute_model_bic(model: GaussianHMM, X: np.ndarray) -> float:
    """Compute BIC for an HMM model."""
    n_samples = X.shape[0]
    n_features = X.shape[1]
    k = model.n_components

    # Number of free parameters
    n_params = (k - 1)  # initial state probs
    n_params += k * (k - 1)  # transition matrix
    n_params += k * n_features  # means
    n_params += k * n_features * (n_features + 1) // 2  # full covariance

    log_likelihood = model.score(X) * n_samples
    bic = -2 * log_likelihood + n_params * np.log(n_samples)
    return bic


# ── Model selection ──────────────────────────────────────────────────────────

def select_best_k(features: pd.DataFrame, k_range=(2, 3, 4)) -> pd.DataFrame:
    """Compare K=2,3,4 by BIC. Returns comparison table."""
    scaler = StandardScaler()
    X = scaler.fit_transform(features.values)

    records = []
    for k in k_range:
        model, _ = fit_hmm(features, n_states=k)
        bic = compute_model_bic(model, scaler.transform(features.values))

        # Check state occupancy
        labels = model.predict(scaler.transform(features.values))
        occupancy = {i: (labels == i).mean() for i in range(k)}
        min_occupancy = min(occupancy.values())

        records.append({
            "n_states": k,
            "log_likelihood": model.score(scaler.transform(features.values)) * len(X),
            "bic": bic,
            "min_state_occupancy": min_occupancy,
            "all_states_above_5pct": min_occupancy >= 0.05,
        })

    return pd.DataFrame(records)


# ── Reporting ────────────────────────────────────────────────────────────────

def report_hmm_details(
    model: GaussianHMM,
    scaler: StandardScaler,
    features: pd.DataFrame,
    label_map: dict,
) -> dict:
    """Generate detailed HMM report."""
    X = scaler.transform(features.values)
    labels = model.predict(X)

    report = {
        "n_states": model.n_components,
        "transition_matrix": model.transmat_.tolist(),
        "label_map": label_map,
    }

    for k in range(model.n_components):
        mask = labels == k
        state_name = label_map.get(k, f"state_{k}")
        report[f"state_{state_name}"] = {
            "occupancy_pct": mask.mean() * 100,
            "mean_features": dict(zip(features.columns, model.means_[k] * scaler.scale_ + scaler.mean_)),
            "n_months": int(mask.sum()),
        }

        # Average state duration
        durations = []
        count = 0
        for lab in labels:
            if lab == k:
                count += 1
            elif count > 0:
                durations.append(count)
                count = 0
        if count > 0:
            durations.append(count)
        report[f"state_{state_name}"]["avg_duration_months"] = np.mean(durations) if durations else 0

    return report


# ── Validation ───────────────────────────────────────────────────────────────

def validate_against_nber(regime_df: pd.DataFrame, label_map: dict) -> dict:
    """Validate HMM regimes against known crisis periods."""
    # Known crisis/recession periods
    crises = {
        "dot-com bust": ("2001-03-01", "2001-11-01"),
        "GFC": ("2007-12-01", "2009-06-01"),
        "COVID crash": ("2020-02-01", "2020-04-01"),
        "2022 drawdown": ("2022-01-01", "2022-10-01"),
    }

    # Find which state index is not "risk-on" or "bull" (i.e., stressed states)
    risk_off_states = [k for k, v in label_map.items() if v not in ("risk-on", "bull")]

    regime_df = regime_df.copy()
    regime_df["date"] = pd.to_datetime(regime_df["date"])
    regime_df = regime_df.set_index("date")

    results = {}
    total_crisis_months = 0
    matched_months = 0

    for name, (start, end) in crises.items():
        crisis_mask = (regime_df.index >= start) & (regime_df.index <= end)
        crisis_months = crisis_mask.sum()
        if crisis_months == 0:
            results[name] = {"crisis_months": 0, "matched": 0, "overlap_pct": 0}
            continue

        in_risk_off = regime_df.loc[crisis_mask, "regime_label"].isin(risk_off_states).sum()
        results[name] = {
            "crisis_months": int(crisis_months),
            "matched": int(in_risk_off),
            "overlap_pct": in_risk_off / crisis_months * 100,
        }
        total_crisis_months += crisis_months
        matched_months += in_risk_off

    results["overall"] = {
        "total_crisis_months": int(total_crisis_months),
        "total_matched": int(matched_months),
        "overall_overlap_pct": matched_months / total_crisis_months * 100 if total_crisis_months > 0 else 0,
    }

    return results


# ── Walk-forward ─────────────────────────────────────────────────────────────

def walk_forward_hmm(
    features: pd.DataFrame,
    train_end_year: int = 2017,
    retrain_every: int = 12,
    n_states: int = 2,
) -> pd.DataFrame:
    """Walk-forward HMM: retrain every N months on expanding window."""
    all_labels = []
    dates = features.index

    # Initial training period
    train_mask = dates.year <= train_end_year
    train_features = features.loc[train_mask]
    test_dates = dates[~train_mask]

    model, scaler = fit_hmm(train_features, n_states=n_states)
    label_map = label_regimes(model, scaler, train_features)

    # Process test period in chunks
    for i in range(0, len(test_dates), retrain_every):
        chunk_dates = test_dates[i:i + retrain_every]
        chunk_features = features.loc[chunk_dates]

        # Predict with current model
        pred = predict_regimes(model, scaler, chunk_features)
        # Map to interpretable labels
        pred["regime_name"] = pred["regime_label"].map(label_map)
        all_labels.append(pred)

        # Retrain on expanded window
        expanded_end = chunk_dates[-1]
        expanded_features = features.loc[features.index <= expanded_end]
        model, scaler = fit_hmm(expanded_features, n_states=n_states)
        label_map = label_regimes(model, scaler, expanded_features)

    return pd.concat(all_labels, ignore_index=True)


# ── Plotting ─────────────────────────────────────────────────────────────────

def plot_regimes(features: pd.DataFrame, regime_df: pd.DataFrame, label_map: dict):
    """Plot market features with HMM regime shading."""
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    regime_df = regime_df.copy()
    regime_df["date"] = pd.to_datetime(regime_df["date"])
    regime_df = regime_df.set_index("date")

    name_colors = {"bull": "green", "risk-on": "green", "neutral": "gold",
                   "crisis": "red", "risk-off": "red"}
    regime_colors = {k: name_colors.get(name, "gray") for k, name in label_map.items()}

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    # Market return
    ax = axes[0]
    ax.plot(features.index, features["mkt_return"], color="black", linewidth=0.8)
    ax.set_ylabel("Market Return")
    ax.set_title("Market Features with HMM Regime Shading")

    # VIX
    ax = axes[1]
    if "vix_close" in features.columns:
        ax.plot(features.index, features["vix_close"], color="black", linewidth=0.8)
        ax.set_ylabel("VIX")

    # Regime posterior
    ax = axes[2]
    for k, name in label_map.items():
        prob_col = f"regime_prob_{k}"
        if prob_col in regime_df.columns:
            ax.fill_between(regime_df.index, 0, regime_df[prob_col],
                           alpha=0.4, color=regime_colors[k], label=name)
    ax.set_ylabel("Regime Probability")
    ax.legend(loc="upper right", fontsize=8)

    # Add regime shading to all panels
    for ax in axes[:2]:
        for k, name in label_map.items():
            mask = regime_df["regime_label"] == k
            if mask.any():
                dates = regime_df.index[mask]
                for d in dates:
                    ax.axvspan(d - pd.Timedelta(days=15), d + pd.Timedelta(days=15),
                              alpha=0.1, color=regime_colors[k])

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "phase2_regime_hmm.png", dpi=150)
    plt.close(fig)
    print(f"Saved regime plot to {FIGURES_DIR}")


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="FADE HMM Regime Model")
    parser.add_argument("--fit", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--walk-forward", action="store_true")
    parser.add_argument("--select-k", action="store_true")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    from src.utils.data_loader import load_market_inputs

    features = load_market_inputs()

    if args.all or args.select_k:
        print("Selecting best K by BIC...")
        comparison = select_best_k(features)
        comparison.to_csv(TABLES_DIR / "hmm_model_selection.csv", index=False)
        print(comparison.to_string(index=False))

    if args.all or args.fit:
        # In-sample: 2000-2017
        train_features = features[features.index.year <= 2017]
        print(f"Fitting HMM on in-sample data ({len(train_features)} months)...")

        for k in [2, 3]:
            model, scaler = fit_hmm(train_features, n_states=k)
            label_map = label_regimes(model, scaler, train_features)

            # Save model
            with open(PHASE2_DIR / f"hmm_model_k{k}.pkl", "wb") as f:
                pickle.dump({"model": model, "scaler": scaler, "label_map": label_map}, f)

            # Predict on full sample
            regime_df = predict_regimes(model, scaler, features)
            regime_df["regime_name"] = regime_df["regime_label"].map(label_map)

            regime_df["is_oos"] = pd.to_datetime(regime_df["date"]).dt.year > 2017
            regime_df.to_parquet(PROCESSED_DIR / f"regime_labels_k{k}.parquet", index=False)
            if k == 3:
                # K=3 is primary (lowest BIC with all states >5% occupancy)
                regime_df.to_parquet(PROCESSED_DIR / "regime_labels.parquet", index=False)

            # Report details
            report = report_hmm_details(model, scaler, train_features, label_map)
            print(f"\n  K={k} label map: {label_map}")
            print(f"  Transition matrix:\n{np.array2string(model.transmat_, precision=3)}")
            for key, val in report.items():
                if key.startswith("state_"):
                    print(f"  {key}: {val}")

        print(f"\nSaved regime_labels.parquet and model pickles")

    if args.all or args.validate:
        # Validate both K=2 and K=3
        for k in [2, 3]:
            with open(PHASE2_DIR / f"hmm_model_k{k}.pkl", "rb") as f:
                saved = pickle.load(f)
            model, scaler, label_map = saved["model"], saved["scaler"], saved["label_map"]

            regime_df = predict_regimes(model, scaler, features)
            results = validate_against_nber(regime_df, label_map)

            # Compute precision: of all risk-off/crisis months, how many are known crises?
            risk_off_states = [s for s, name in label_map.items() if name in ("risk-off", "crisis")]
            total_risk_off = (regime_df["regime_label"].isin(risk_off_states)).sum()
            ov = results["overall"]
            precision = ov["total_matched"] / total_risk_off * 100 if total_risk_off > 0 else 0

            print(f"\nNBER Validation (K={k}):")
            for name, vals in results.items():
                print(f"  {name}: {vals}")
            print(f"  precision: {ov['total_matched']}/{total_risk_off} = {precision:.1f}%")
            print(f"  (recall={ov['overall_overlap_pct']:.1f}%, precision={precision:.1f}%)")

        # Save validation for primary model (K=3)
        with open(PHASE2_DIR / "hmm_model_k3.pkl", "rb") as f:
            saved = pickle.load(f)
        regime_df = predict_regimes(saved["model"], saved["scaler"], features)
        results = validate_against_nber(regime_df, saved["label_map"])
        label_map = saved["label_map"]
        risk_off_states = [s for s, name in label_map.items() if name in ("risk-off", "crisis")]
        total_risk_off = (regime_df["regime_label"].isin(risk_off_states)).sum()
        ov = results["overall"]
        precision = ov["total_matched"] / total_risk_off * 100 if total_risk_off > 0 else 0

        with open(PHASE2_DIR / "hmm_validation.md", "w") as f:
            f.write("# HMM Validation Against Known Events\n\n")
            f.write(f"Primary model: K=3, Label map: {label_map}\n\n")
            f.write("| Event | Crisis Months | Matched (Crisis) | Recall % |\n")
            f.write("|-------|--------------|------------------|----------|\n")
            for name, vals in results.items():
                if name != "overall":
                    f.write(f"| {name} | {vals['crisis_months']} | {vals['matched']} | {vals['overlap_pct']:.1f}% |\n")
            f.write(f"\n**Overall recall:** {ov['total_matched']}/{ov['total_crisis_months']} "
                    f"({ov['overall_overlap_pct']:.1f}%)\n")
            f.write(f"**Precision:** {ov['total_matched']}/{total_risk_off} ({precision:.1f}%)\n")

    if args.all or args.walk_forward:
        print("\nWalk-forward HMM K=3 (retrain every 12 months)...")
        wf_labels = walk_forward_hmm(features, train_end_year=2017, n_states=3)

        # Save walk-forward labels for Phase 5 OOS (avoids lookahead bias)
        wf_labels["date"] = pd.to_datetime(wf_labels["date"])
        wf_labels.to_parquet(PROCESSED_DIR / "regime_labels_wf.parquet", index=False)
        print(f"  Saved walk-forward labels to regime_labels_wf.parquet")

        # Compare with static model using interpretable names
        with open(PHASE2_DIR / "hmm_model_k3.pkl", "rb") as f:
            saved = pickle.load(f)
        static_labels = predict_regimes(saved["model"], saved["scaler"], features)
        static_label_map = saved["label_map"]
        static_labels["regime_name"] = static_labels["regime_label"].map(static_label_map)
        static_labels["date"] = pd.to_datetime(static_labels["date"])

        merged = wf_labels[["date", "regime_name"]].merge(
            static_labels[["date", "regime_name"]],
            on="date", suffixes=("_wf", "_static"),
        )
        agreement = (merged["regime_name_wf"] == merged["regime_name_static"]).mean()

        # Cohen's Kappa: (agreement - chance_agreement) / (1 - chance_agreement)
        n = len(merged)
        labels_all = list(set(merged["regime_name_wf"]) | set(merged["regime_name_static"]))
        chance = sum(
            (merged["regime_name_wf"] == lab).mean() * (merged["regime_name_static"] == lab).mean()
            for lab in labels_all
        )
        kappa = (agreement - chance) / (1 - chance) if chance < 1 else 0

        print(f"  Walk-forward vs static label agreement: {agreement:.1%}")
        print(f"  Cohen's Kappa: {kappa:.3f}")
        print(f"  Walk-forward test months: {len(wf_labels)}")

    if args.all or args.plot:
        with open(PHASE2_DIR / "hmm_model_k3.pkl", "rb") as f:
            saved = pickle.load(f)
        regime_df = predict_regimes(saved["model"], saved["scaler"], features)
        plot_regimes(features, regime_df, saved["label_map"])
