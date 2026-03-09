# FADE Productionization Roadmap: Real-Time Factor Decay Monitoring System

## 1. System Overview

The FADE research framework can be operationalized as a **monthly factor decay monitoring pipeline** that provides portfolio managers with actionable intelligence on factor lifecycle dynamics.

**Core question served:** *"Which of my current factor allocations are at risk of decaying in the next quarter?"*

### Architecture

```
[Data Ingestion] → [IC Computation] → [Regime Detection] → [Crowding Proxies] → [Forecast Engine] → [Dashboard]
     ↓                    ↓                   ↓                    ↓                    ↓
  Equity prices      Spearman IC          HMM update        Return skewness      Ridge predict
  FF factors         ICIR update          PELT update        Pairwise corr       IC_{t+12}
  Macro data         Changepoint flag     Regime label       Z-score update      Confidence level
```

## 2. Monthly Pipeline

### Step 1: Data Ingestion (Day 1 of month)
- **Equity prices:** Pull adjusted close for universe stocks via Tiingo/Bloomberg API
- **FF factor returns:** Download latest month from Kenneth French's data library
- **Macro indicators:** Pull VIX, Treasury yields, credit spreads from FRED/Bloomberg
- **Estimated runtime:** <5 minutes

### Step 2: IC Computation (Day 1)
- Compute cross-sectional Spearman IC for price-based factors
- Update rolling 36-month mean for FF-based factor IC proxy
- Update ICIR (rolling 36-month IC mean / IC std dev)
- Append to IC time series database
- **Estimated runtime:** <2 minutes

### Step 3: Changepoint Detection (Day 1)
- Run PELT (RBF, penalty=1.0) on each updated IC series
- Flag factors where a new changepoint is detected in trailing 3 months
- Severity: *High* if changepoint coincides with IC sign reversal; *Medium* otherwise
- **Estimated runtime:** <1 minute

### Step 4: Regime Classification (Day 1)
- Update HMM with latest macro observation
- Classify current month: Bull / Neutral / Crisis
- Report posterior probabilities for each state
- **Retraining schedule:** Full HMM refit annually (January) or when monthly log-likelihood drops below threshold; online updates (forward-backward filter) monthly
- **Estimated runtime:** <30 seconds

### Step 5: Crowding Proxy Update (Day 1)
- Compute rolling 12-month factor return skewness (all factors)
- Compute rolling 60-day pairwise correlation among top-quintile stocks (price-based factors)
- Update expanding-window z-scores (no lookahead by construction)
- **Estimated runtime:** <5 minutes

### Step 6: IC Forecast (Day 1)
- Load current Ridge model (retrained annually)
- Generate predictions: IC_{t+12} for each factor (single-horizon; see Extension 3 below for multi-horizon)
- Report Ridge α for each forecast as confidence indicator:
  - α < 100: High confidence (model uses features)
  - α ∈ [100, 500): Medium confidence
  - α ≥ 500: Low confidence (model degenerates to mean prediction)
- **Estimated runtime:** <30 seconds

### Step 7: Factor Timing Signal (Day 1)
- Rank factors by predicted IC_{t+12}
- Recommend top-3 allocation with equal weight
- Flag if top-3 pairwise correlation > 0.7 (concentration risk)
- **Estimated runtime:** <10 seconds

## 3. Dashboard Design

### Factor Status Panel (per factor)

| Field | Description | Update Frequency |
|-------|-------------|-----------------|
| Current IC | Latest month Spearman IC or FF proxy | Monthly |
| IC 12m Trend | Current IC minus IC 12 months ago | Monthly |
| ICIR (36m) | Risk-adjusted IC effectiveness | Monthly |
| Regime | Bull / Neutral / Crisis | Monthly |
| Regime Posterior | P(Bull), P(Neutral), P(Crisis) | Monthly |
| Crowding Z-Score | Skewness and/or pairwise correlation z-score | Monthly |
| Predicted IC (12m) | Ridge model forecast | Monthly |
| Changepoint Flag | New structural break detected? | Monthly |
| Forecast Confidence | Based on Ridge α | Monthly |
| Lifecycle Position | Expanding / Stable / Decaying / Bottoming | Monthly |

### Lifecycle Position Logic
- **Expanding:** IC > 0 and IC_trend_12m > 0
- **Stable:** IC > 0 and |IC_trend_12m| < threshold
- **Decaying:** IC_trend_12m < 0 and changepoint detected
- **Bottoming:** IC < 0 and IC_trend_12m > 0

### Alert System
| Alert Level | Trigger | Action |
|-------------|---------|--------|
| 🔴 Critical | Changepoint + IC sign reversal + regime shift | Review factor allocation immediately |
| 🟡 Warning | Changepoint detected OR IC_trend_12m < -1σ | Monitor closely; consider reducing exposure |
| 🟢 Normal | No flags | Maintain current allocation |

## 4. Research Extensions for Production

### Near-Term (3–6 months)
1. **WRDS integration:** Add valuation-spread and short-interest crowding proxies — these were the two strongest-theorized crowding channels that could not be tested in the research phase.
2. **Online BOCPD:** Implement incremental Bayesian changepoint detection for real-time monitoring. While BOCPD showed poor sensitivity in the research phase (monthly IC too noisy), combining BOCPD with PELT (offline → flag, online → confirm) may improve timeliness.
3. **Multi-horizon forecasting:** Train separate Ridge models for h = 3, 6, 12 months rather than using a single h = 12 model.

### Medium-Term (6–12 months)
4. **Universe expansion:** Extend to Russell 2000 (small-cap), MSCI EAFE (international), and sector-specific factor universes. The null results on H3/H4 may not generalize — small-cap factors may show stronger regime-dependence and crowding effects.
5. **Non-linear models:** Test gradient boosting (XGBoost/LightGBM) with regime × IC interaction features. Linear Ridge may miss non-linear regime effects that exist but are not captured by the current feature set.
6. **Factor valuation integration:** Incorporate factor valuation spreads (Arnott et al., 2019) as additional predictive features.

### Long-Term (12+ months)
7. **Continuous weight optimization:** Replace the top-3/bottom-3 discrete timing rule with continuous portfolio optimization (predicted IC → target weights), accounting for transaction costs and correlation constraints.
8. **Backtest infrastructure:** Build full historical simulation with realistic transaction costs, borrowing costs, and capacity constraints.
9. **Client-facing API:** Expose factor monitoring signals via REST API for integration into PM workflow tools.

## 5. Infrastructure Requirements

| Component | Specification |
|-----------|--------------|
| **Compute** | Single-core adequate for monthly run (<15 min total) |
| **Storage** | <1 GB (time series + model artifacts) |
| **Data feeds** | Equity prices (Tiingo/Bloomberg), FF factors (free), FRED macro (free) |
| **Scheduling** | Monthly cron job (1st business day) |
| **Language** | Python 3.11+ (numpy, pandas, scikit-learn, hmmlearn, ruptures) |
| **Monitoring** | Alert on pipeline failure; validate IC computation against known values |

## 6. Risk Considerations

- **Model drift:** Ridge coefficients may degrade over time as market dynamics evolve. Annual refit with expanding window mitigates this.
- **Regime label instability:** HMM regime labels can shift when retrained on a longer window. Use posterior probabilities (continuous) rather than hard labels (discrete) for downstream decisions.
- **False positive changepoints:** PELT may flag noise as structural breaks. Require confirmation from multiple signals (changepoint + IC trend + regime shift) before triggering alerts.
- **Overfitting to S&P 500:** Research results are specific to large-cap US equities. Validate separately before deploying on other universes.
