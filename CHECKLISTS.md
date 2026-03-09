# FADE — Task-Level Checklists

> Companion to `plan.md`. Mark `[x]` as each task is completed.
> A phase is complete only when all its tasks are checked and its success criteria (defined in `plan.md`) are met.

---

## Phase 0: Environment Setup & Data Acquisition

- [x] Task 1: Create project directory structure
- [x] Task 2: Create `requirements.txt`
- [x] Task 3: Create and activate virtual environment
- [x] Task 4: Download Fama-French factor data
- [x] Task 5: Download equity price data (Sharadar → Tiingo → yfinance fallback)
- [x] Task 6: Download VIX and macro data
- [x] Task 7: Construct factor scores from raw data
- [x] Task 8: Build `market_regime_inputs.parquet`
- [x] Task 9: Generate synthetic validation dataset
- [x] **Task 10: Data availability gate (BLOCKING)** — `data_availability_gate.md` complete, ≥5 factors confirmed
- [x] Task 11: Write `src/utils/data_loader.py`
- [x] Task 12: Run data quality report
- [x] Phase 0 README.md written

---

## Phase 1: Factor IC Time Series Construction

- [x] Task 1: Write `src/factors/ic_calculator.py`
- [x] Task 2: Validate IC calculation on synthetic data
- [x] Task 3: Compute IC time series for all factors
- [x] Task 4: Compute ICIR time series
- [x] Task 5: Run ADF stationarity tests (H1)
- [x] Task 6: Generate IC time series plots
- [x] Task 7: Compute descriptive statistics table
- [x] Task 8: Sensitivity analysis on rolling window
- [x] Task 9: Survivorship bias robustness check
- [x] Phase 1 README.md written

---

## Phase 2: Regime Identification (HMM / Changepoint)

- [x] Task 1: Write `src/regime/hmm_model.py`
- [x] Task 2: Write `src/regime/changepoint.py`
- [x] Task 3: Fit HMM on market regime inputs (in-sample)
- [x] Task 4: Validate HMM labels against known events
- [x] Task 5: Out-of-sample regime prediction (2018-2025)
- [x] Task 6: Run PELT changepoint detection on each factor's IC series
- [x] Task 7: Sensitivity analysis on changepoint detection
- [x] Task 8: Run BOCPD as robustness check (optional)
- [x] Task 9: Generate regime and changepoint visualizations
- [x] Task 10: Validate on synthetic data
- [x] Phase 2 README.md written

---

## Phase 3: Regime-Conditional Decay Analysis

- [x] Task 1: Write `src/decay/decay_model.py`
- [x] Task 2: Identify post-peak IC segments for each factor
- [x] Task 3: Fit unconditional (full-sample) decay models
- [x] Task 4: Fit regime-conditional decay models
- [x] Task 5: Short-window IC for regime-conditional analysis
- [x] Task 6: Test Hypothesis H3 (regime-dependent decay rates)
- [x] Task 7: Compute bootstrap confidence intervals on half-lives
- [x] Task 8: Generate decay analysis visualizations
- [x] Task 9: Validate on synthetic data
- [x] Phase 3 README.md written

---

## Phase 4: Crowding Proxy Construction & Leading Indicator Test

- [x] **Task 0: MVP checkpoint** — `factor_return_skewness` + `pairwise_return_correlation` pipeline validated end-to-end
- [x] Task 1: Write `src/factors/crowding_proxies.py`
- [x] Task 2: Construct factor long-short portfolio returns
- [x] Task 3: Compute all feasible crowding proxies
- [x] Task 4: Standardize crowding proxies (expanding window, no lookahead)
- [x] Task 5: Visualize crowding proxies vs. IC
- [x] Task 6: Run Granger causality tests (H4)
- [x] Task 7: Cross-correlation analysis
- [x] Task 8: Predictive regression (robustness)
- [x] Task 9: Summary table of leading indicator evidence
- [x] Phase 4 README.md written

---

## Phase 5: Integrated Model & Out-of-Sample Validation

- [x] **Task 0: MVP checkpoint** — single train/test split validated, no lookahead confirmed
- [x] Task 1: Write `src/decay/integrated_model.py`
- [x] Task 2: Define feature set for the integrated model
- [x] Task 3: Implement benchmark models
- [x] Task 4: Run walk-forward out-of-sample evaluation
- [x] Task 5: Compute evaluation metrics + Diebold-Mariano test
- [x] Task 6: Economic significance evaluation (with transaction costs)
- [x] Task 7: Feature importance analysis
- [x] Task 8: Generate out-of-sample visualizations
- [x] Task 9: Validate on synthetic data
- [x] Phase 5 README.md written

---

## Phase 6: Write-up & Proposal Finalization

- [x] Task 1: Write executive summary
- [x] Task 2: Write Introduction section
- [x] Task 3: Write Data & Methodology section
- [x] Task 4: Write Results section
- [x] Task 5: Write Discussion section
- [x] Task 6: Write Conclusion section (with productionization path)
- [x] Task 7: Compile all figures and tables
- [x] Task 8: Create appendix
- [x] Task 9: Compile final document (`research_report.md`)
- [x] Task 10: Create presentation slides outline
- [x] Task 11: Write `productionization_roadmap.md`
- [x] Phase 6 README.md written

---

## Phase 7: Testing & Quality Assurance

- [x] Task 1: Set up testing infrastructure (pytest + pytest-cov, pytest.ini, conftest.py)
- [x] Task 2: Write `test_data_loader.py` (8 tests)
- [x] Task 3: Write `test_ic_calculator.py` (14 tests)
- [x] Task 4: Write `test_hmm_model.py` (15 tests)
- [x] Task 5: Write `test_changepoint.py` (14 tests)
- [x] Task 6: Write `test_decay_model.py` (18 tests)
- [x] Task 7: Write `test_crowding_proxies.py` (8 tests)
- [x] Task 8: Write `test_integrated_model.py` (13 tests)
- [x] Task 9: Write `test_regression.py` (11 regression tests pinning CSV golden values)
- [x] Task 10: Git repo cleanup (.gitignore updated)
- [x] Phase 7 README.md written
