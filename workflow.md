# FADE — Workflow Graph & Data Flow

> 完整描述每個 Phase 的資料輸入、計算方法、產出，以及 Phase 之間的依賴關係。

---

## 關鍵概念：分析的單位與頻率

在閱讀後續各 Phase 之前，先理解這個專案「在分析什麼」。

### 分析單位是「因子」，不是「個股」

```
常見誤解：                              實際流程：

AAPL → 算 IC → 預測衰退                 199 檔股票一起
MSFT → 算 IC → 預測衰退          →      算出「momentum 這個因子」的 IC
GOOGL → 算 IC → 預測衰退                → 一個因子一條 IC 時間序列
...×199 次                               → 7 個因子 = 7 條 IC 序列
```

**個股是計算 IC 的「原料」，不是分析對象：**

```
每月 IC 計算（以 momentum 為例）：

  股票      因子分數(排名)     下月報酬
  AAPL        0.85             +3.2%
  MSFT        0.72             +2.1%
  GOOGL       0.45             -0.5%
  JPM         0.12             +1.8%
  ...         ...              ...
  (全部 199 檔一起)

  IC = Spearman_corr(因子分數, 下月報酬) = 0.041
       ↑
       一個數字 = 這個月 momentum 的預測力

  199 檔股票 → 1 個 IC 數字（每因子每月）
```

整個專案問的是**「momentum 這個策略還有沒有效」**，不是「AAPL 明天漲不漲」。

### 所有維度的數量

```
個股數量：    199 檔      → 只是 IC 計算的輸入
因子數量：    7 個        → 分析主體，每個因子各有一條 IC 時間序列
月數：        ~270 個月   → IC 序列的長度
Regime：      1 條序列    → 全市場共用（不分因子、不分個股）
Walk-forward：7 次       → 每個因子各跑一次（不是 199 次）
```

### 整條 pipeline 都是月頻，不是日頻

```
日頻原始資料              月頻化                  月頻分析
───────────            ──────────             ──────────
股價日線 (6,538天) ──→  月報酬 ──→  因子分數 ──→  IC（月頻）
VIX 日線           ──→  月底收盤 ─┐
國債利率           ──→  月頻對齊  ├→  regime inputs ──→ HMM（月頻）
公司債利率         ──→  月頻對齊  ┘
日線報酬           ──→  21日 realized vol（取月底值）──→ ↑
```

**為什麼不用日頻？**

因子分數是月底算一次的。如果用日頻 IC，同一個月內的 21 個交易日都拿「同一組因子排名」跟不同天的報酬做 rank correlation——你得到的不是 21 倍資訊，而是 1 份訊號 + 21 份日頻噪音：

```
月頻 IC（momentum）：     ~0.03 - 0.05     ← 訊號清晰
日頻 IC（同樣的因子）：    ~0.003 - 0.008   ← 淹沒在噪音中

IC 降一個數量級，要偵測的「衰退」本身就看不到了
```

日頻 HMM 也有問題：regime 每隔幾天就切換，沒有經濟意義，也無法據此做因子輪動（交易成本會吃掉所有 alpha）。

---

## 總覽：端到端資料流

```
                        【外部資料來源】
        ┌─────────────────┼─────────────────┐
        v                 v                 v
  Ken French 網站      yfinance          FRED
  FF5 + Momentum     S&P 500 股價       GS10, GS2
  (月頻報酬)          (199檔日線)        BAA, AAA
        │                 │                 │
        v                 v                 v
  ┌──────────────────────────────────────────────┐
  │              Phase 0: 資料取得 & 建構          │
  │                                              │
  │  ff_factors ──→ 3 個 FF 代理因子分數           │
  │  equity_prices ──→ 4 個價格因子分數            │
  │  VIX + 總經 ──→ market_regime_inputs          │
  │  合成資料 ──→ synthetic_ic (驗證用)            │
  └──────────────┬───────────────┬───────────────┘
                 │               │
                 v               v
  ┌──────────────────┐  ┌────────────────────┐
  │  Phase 1          │  │  (供 Phase 2 使用)  │
  │  Rolling IC 計算   │  │  market_regime     │
  │                   │  │  _inputs.parquet   │
  └────────┬──────────┘  └────────┬───────────┘
           │                      │
           v                      v
  ┌────────────────┐    ┌─────────────────────┐
  │ ic_series      │    │  Phase 2             │
  │ .parquet       │    │  HMM Regime 辨識     │
  │ (每因子每月 IC) │    │  + PELT 變點偵測     │
  └───┬────┬───┬───┘    └──────────┬──────────┘
      │    │   │                   │
      │    │   │         regime_labels.parquet
      │    │   │                   │
      │    │   └───────┬───────────┘
      │    │           v
      │    │  ┌─────────────────────┐
      │    │  │  Phase 3             │
      │    │  │  Regime-Conditional  │
      │    │  │  衰退曲線擬合        │
      │    │  └────────┬────────────┘
      │    │           │
      │    v           │
      │  ┌──────────────────────┐
      │  │  Phase 4              │
      │  │  Crowding Proxy 建構  │
      │  │  + Granger 因果檢定   │
      │  └────────┬─────────────┘
      │           │
      v           v
  ┌──────────────────────────────┐
  │  Phase 5                      │
  │  整合模型 + Walk-forward OOS  │
  └──────────────┬───────────────┘
                 │
                 v
  ┌──────────────────────────────┐
  │  Phase 6                      │
  │  研究報告撰寫                  │
  └──────────────────────────────┘
```

---

## Phase 0：環境設置 & 資料取得

```
【抓什麼資料】                    【建構什麼】                     【產出檔案】

Ken French 網站                   FF5 月報酬 + Momentum           data/raw/ff5_monthly.csv
  ├─ FF5 因子報酬                  → 合併清洗                      data/raw/ff_momentum_monthly.csv
  └─ Momentum 因子報酬                                            data/processed/ff_factors.parquet

yfinance                          199 檔 S&P 500 日線              data/raw/equity_prices.parquet
  └─ 個股調整後收盤價               → 月報酬計算
                                  → 4 個價格因子分數               data/processed/factor_scores.parquet
                                    - momentum_12_1 (12個月動量-1個月)
                                    - short_term_rev (短期反轉)
                                    - size_lnmcap (log價格反向)
                                    - low_vol (60日波動率反向)

                                  → 3 個 FF 代理因子分數            data/processed/ff_factor_scores.parquet
                                    - value_hml (FF HML 滾動12月報酬)
                                    - quality_rmw (FF RMW 滾動12月報酬)
                                    - investment_cma (FF CMA 滾動12月報酬)

yfinance + FRED                   VIX 日線 + 利率數據              data/raw/vix_daily.csv
  ├─ ^VIX 日線                     → 月頻化 + 組合                  data/raw/macro_daily.csv
  ├─ GS10, GS2 (國債利率)          → 5 個 regime 特徵：             data/processed/market_regime_inputs.parquet
  └─ BAA, AAA (公司債利率)            mkt_return, vix_close,
                                     term_spread (10Y-2Y),
                                     credit_spread (BAA-AAA),
                                     realized_vol

程式生成                           合成 IC 序列                    data/processed/synthetic_ic.parquet
  └─ 已知衰退參數                   300 個月, 2 regimes
     λ₀=0.01, λ₁=0.05             (用於驗證後續演算法正確性)
```

**阻塞檢查點：** Data Availability Gate — 至少 5 個因子可建構才繼續 → **通過 (7 個)**

---

## Phase 1：Rolling IC 時間序列建構

```
【輸入】                          【計算方法】                      【產出】

factor_scores.parquet             每個月，對所有股票：               data/processed/ic_series.parquet
(4 個價格因子 × 199 檔)             Spearman Rank Correlation       (7 因子 × ~250 個月的 IC)
  +                                 因子分數 vs 下月實際報酬
ff_factor_scores.parquet                                          outputs/tables/ic_descriptive_stats.csv
(3 個 FF 代理因子)                  滾動窗口：36 個月                 (均值IC, ICIR, hit rate)
  +                                 → IC(t) = corr(score, fwd_ret)
equity_prices.parquet                                             outputs/figures/ic_time_series_*.png
(用於計算前瞻報酬)                  ICIR = mean(IC) / std(IC)
                                   也用 36 月滾動窗口

                                  ADF 單根檢定 (H1 假說)            outputs/tables/adf_test_results.csv
                                   → 檢驗 IC 序列是否非定態

                                  敏感度分析：                      outputs/tables/ic_window_sensitivity.csv
                                   窗口 = 12, 24, 36, 48, 60 個月

synthetic_ic.parquet              驗證 IC 計算邏輯                  Phase/Phase1/synthetic_validation_log.md
                                   → 確認能回復已知參數

                                  存活偏差檢查                      outputs/tables/survivorship_bias_check.csv
                                   → FF 25 size/value 組合交叉驗證
```

---

## Phase 2：Regime 辨識 (HMM + PELT 變點偵測)

> **Q1 回答：Regime 是在這個專案裡自己實作 HMM 算出來的，不是拿外部現成資料。**

```
【輸入】                          【計算方法】                       【產出】

market_regime_inputs.parquet      2-State Gaussian HMM               data/processed/regime_labels.parquet
(5 個月頻特徵：                     (hmmlearn.GaussianHMM)            (每月一個 regime label)
 mkt_return, vix_close,            - full covariance
 term_spread, credit_spread,       - 20 次隨機初始化取最佳           Phase/Phase2/hmm_model_k2.pkl
 realized_vol)                     - BIC 選擇最佳 K (測試 2,3,4)     (序列化模型物件)

                                  In-sample 訓練：2000-2017          outputs/tables/hmm_model_selection.csv
                                  OOS 預測：2018-2025                (BIC 比較 K=2,3,4)

                                  Regime 標籤解讀：                  outputs/figures/regime_timeline.png
                                   State 0 → risk-on (低波動)        (regime 著色的時間軸)
                                   State 1 → risk-off (高波動)
                                   依各 state 的 mkt_return 均值判定

                                  驗證：對比 NBER 衰退期、            Phase/Phase2/hmm_validation.md
                                   2008 GFC、2020 COVID
                                   確認 regime 標籤合理

ic_series.parquet                 PELT 變點偵測 (ruptures 套件)      data/processed/changepoints.parquet
(Phase 1 產出)                      - rbf kernel                    outputs/figures/changepoint_*.png
                                   - BIC penalty
                                   - 最小段長 12 個月
                                   → 找出每個因子 IC 的結構斷點

synthetic_ic.parquet              合成資料驗證                       Phase/Phase2/synthetic_validation_log.md
                                   → 確認能回復已知 regime 切換點
```

**HMM 實作細節：**
- 你會寫 `src/regime/hmm_model.py`，包含 `fit_hmm()`, `predict_regimes()`, `label_regimes()` 三個函數
- 模型用 `market_regime_inputs.parquet` 的 5 個特徵訓練
- 輸出的 `regime_labels.parquet` 給 Phase 3 和 Phase 5 使用
- Walk-forward 時每 12 個月用 expanding window 重新訓練 HMM

---

## Phase 3：Regime-Conditional 衰退分析

```
【輸入】                          【計算方法】                       【產出】

ic_series.parquet                 1. 找出每個因子的「peak IC」後段     outputs/tables/decay_fits_unconditional.csv
(Phase 1 產出)                       (衰退期的 IC 子序列)
  +                                                                outputs/tables/regime_conditional_decay_fits.csv
regime_labels.parquet             2. 擬合無條件衰退模型：
(Phase 2 產出)                       IC(t) = A * e^(-λt) + c        outputs/tables/h3_test_results.csv
                                    比較：指數 / 線性 / 常數          (Welch's t-test 結果)
                                    → Likelihood Ratio Test (H2)
                                                                   outputs/figures/decay_curves_*.png
                                  3. 依 regime 分組擬合衰退模型：
                                    risk-on 期間 → λ₀
                                    risk-off 期間 → λ₁
                                    → 半衰期 t½ = ln(2)/λ

                                  4. 檢驗 H3：λ₀ ≠ λ₁
                                    Welch's t-test (2 regimes)
                                    Cohen's d 效果量
                                    BHY 多重比較校正

                                  5. Bootstrap CI (1000 次)          outputs/tables/bootstrap_half_lives.csv
                                    半衰期的 95% 信賴區間

synthetic_ic.parquet              驗證：已知 λ₀=0.01, λ₁=0.05       Phase/Phase3/synthetic_validation_log.md
                                   → 確認能回復已知參數
```

---

## Phase 4：Crowding Proxy 建構 & 前導指標檢定

```
【輸入】                           【計算方法】                       【產出】

ff_factors.parquet                 1. 建構因子 long-short 投組報酬     data/processed/crowding_proxies.parquet
equity_prices.parquet                → 每月因子多空報酬序列
factor_scores.parquet                                               outputs/tables/granger_causality_results.csv
                                   2. 計算擁擠指標：
                                    - factor_return_skewness          outputs/tables/cross_correlation_analysis.csv
                                      (因子報酬偏態，滾動窗口)
                                    - pairwise_return_correlation     outputs/figures/crowding_vs_ic_*.png
                                      (因子重倉股之間的相關性)
                                    - valuation_spread (如可行)
                                    - short_interest (如有資料)
                                    - etf_flow (如有資料)

                                   3. 標準化：expanding window z-score
                                      (只用到 t 時點的歷史資料)

ic_series.parquet                  4. Granger Causality 檢定 (H4)     outputs/tables/leading_indicator_summary.csv
(Phase 1 產出)                        crowding_{t-k} → ΔIC_t
                                      lag k = 1, 2, ..., 6 個月
                                      BHY 校正 FDR=0.05

                                   5. Cross-correlation 分析
                                      → 找最佳前導期數

                                   6. 預測迴歸 (穩健性)
                                      ΔIC_{t+h} = α + β·crowding_t + ε
```

**MVP Checkpoint：** 先跑 `factor_return_skewness` + `pairwise_return_correlation` 兩個最可靠 proxy，確認管線正確後再擴展。

---

## Phase 5：整合模型 + Walk-Forward OOS 驗證

> **Q2 回答：OOS 時間劃分如下。**

```
【輸入】                           【計算方法】                       【產出】

ic_series.parquet                  整合模型：                        outputs/tables/oos_forecast_results.csv
regime_labels.parquet                Ridge Regression
crowding_proxies.parquet             特徵 ≤ 10 個                   outputs/tables/oos_evaluation_metrics.csv
                                     (regime label + crowding proxies)
                                     → 預測未來 12 個月 IC            outputs/tables/dm_test_results.csv

                                   Benchmark 模型：                  outputs/tables/factor_timing_performance.csv
                                     1. Naive: trailing mean IC
                                     2. AR(1): IC_{t+12} = α + φ·IC_t
                                                                    outputs/figures/oos_forecast_*.png
                                   ┌──────────────────────────────────────────────┐
                                   │        Walk-Forward OOS 時間線               │
                                   │                                              │
                                   │  Step 1: Train [2000─────2017] Test [2018]   │
                                   │  Step 2: Train [2000──────2018] Test [2019]  │
                                   │  Step 3: Train [2000───────2019] Test [2020] │
                                   │  Step 4: Train [2000────────2020] Test [2021]│
                                   │  Step 5: Train [2000─────────2021] Test [2022]│
                                   │  Step 6: Train [2000──────────2022] Test [2023]│
                                   │  Step 7: Train [2000───────────2023] Test [2024]│
                                   │  Step 8: Train [2000────────────2024] Test [2025]│
                                   │                                              │
                                   │  每一步：                                     │
                                   │    - 重新訓練 HMM (expanding window)          │
                                   │    - 重新計算 crowding z-score                │
                                   │    - 重新擬合 Ridge                           │
                                   │    - 預測下 12 個月 IC                        │
                                   └──────────────────────────────────────────────┘

                                   Diebold-Mariano 檢定 (H5)
                                     → 整合模型 RMSE < Naive RMSE ?

                                   經濟顯著性：
                                     因子擇時策略 vs buy-and-hold
                                     含交易成本 (單邊 10bps)
```

**MVP Checkpoint：** 先做單次 train/test split (train: 2000-2017, test: 2018-2025) 確認無 lookahead，再跑完整 walk-forward。

**Walk-Forward 關鍵設計：**
- **Expanding window** — 訓練集只會越來越大，永遠不會用到未來資料
- 每一步都重新訓練 HMM、重新標準化 crowding proxy、重新擬合預測模型
- 測試期預測的是未來 12 個月的 IC，不是單月

---

## OOS 驗證方法論：為什麼用 Walk-Forward，以及它的限制

### 三種 OOS 策略比較

| 方案 | 做法 | 優點 | 缺點 |
|------|------|------|------|
| **Single Split** | Train 2000-2017, Test 2018-2025 一刀切 | 最簡單透明 | 模型凍結 8 年不更新（不現實）；切割點任意；HMM 沒見過 COVID |
| **Walk-Forward Expanding** (目前) | 訓練窗口每年擴大，重新訓練一切 | 最接近實務；測試多種市場環境 | 只有 8 個測試年度，統計檢驗力低；早期資料可能稀釋近期訊號 |
| **Walk-Forward Rolling** | 固定 N 年窗口往前滾 | 避免舊資料稀釋；捕捉結構變化 | 訓練樣本更少；HMM 估計不穩定；窗口長度又是超參數 |

### 統計檢驗力的問題

Walk-forward 只有 8 個測試年度。Diebold-Mariano test 在 N=8 下幾乎不可能拒絕 H0：

```
真實 effect size d = 0.5（中等），N = 8 → Power ~ 12%
真實 effect size d = 1.0（很大），N = 8 → Power ~ 40%
```

而且月度預測高度自相關（同一模型、特徵慢速變化），有效獨立樣本遠小於 96。

### 解決方案：多層驗證策略

```
第一層（主要）：Walk-Forward Expanding Window
  - DM test 用月頻資料 + Newey-West HAC 標準誤（lag=12）
  - 不是把 8 年當 8 個觀察值，而是用 96 個月的 forecast error
  - 有效利用所有月度預測，同時校正自相關

第二層（穩健性）：多預測期間增加樣本量
  - h=3 個月  → 32 個非重疊測試區間
  - h=6 個月  → 16 個非重疊測試區間
  - h=12 個月 → 8 個非重疊測試區間
  → 三種 horizon 都報告，檢驗力大幅提升

第三層（穩健性）：Single Split 敏感度
  - 切割點分別測試 2015/2016, 2016/2017, 2017/2018, 2018/2019
  - 四組結果一致 = 穩健；不一致 = 誠實報告

第四層（穩健性）：Rolling Window 補充
  - 用 12 年 rolling window 重跑 walk-forward
  - 若 expanding 和 rolling 結論一致 = 強證據
  - 若 rolling 更好 = 支持「近期資料更重要」
```

### DM Test 正確做法

```python
# 不要這樣做：每年一個觀察值
dm_stat = mean(d_yearly) / (std(d_yearly) / sqrt(8))   # N=8, 無法顯著

# 應該這樣做：月頻 + HAC 標準誤
d_t = e_naive_t^2 - e_model_t^2    # 每月的 loss differential
dm_stat = mean(d_t) / HAC_stderr(d_t, lag=12)   # N=96, Newey-West 校正
```

---

## Phase 6：研究報告撰寫

```
【輸入】                           【產出】

所有 Phase 的圖表、統計表           research_report.md (25-35 頁)
假說檢定結果                        - Introduction + Motivation
                                   - Data & Methodology
                                   - Results (H1-H5)
                                   - Discussion
                                   - Conclusion + Productionization Path

                                   presentation_outline.md (簡報大綱)
                                   productionization_roadmap.md (產品化路線圖)
```

---

## Phase 依賴圖 (哪個要先做)

```
Phase 0 ──→ Phase 1 ──→ Phase 2 ──→ Phase 3
  (資料)      (IC)     (Regime)    (衰退分析)
                │                      │
                │                      v
                └─────→ Phase 4 ──→ Phase 5 ──→ Phase 6
                       (Crowding)   (整合OOS)    (報告)

可平行：Phase 2 和 Phase 4 可同時進行（都只需要 Phase 1 的 IC series）
瓶頸：Phase 3 必須等 Phase 1 + Phase 2 都完成
```

---

## FAQ：設計決策說明

### Q1: Regime 是自己實作還是拿別人的？

**完全自己實作。** Phase 2 寫 `src/regime/hmm_model.py`，用 `hmmlearn.GaussianHMM` 對 `market_regime_inputs.parquet`（VIX、利差、波動率等 5 個特徵）訓練 2-state HMM。模型自動學出 risk-on / risk-off 兩個隱藏狀態，再用已知事件（2008 GFC、2020 COVID）驗證合理性。沒有外部預計算的 regime 標籤。

### Q2: OOS 驗證的時間線劃分

主要採用 **Walk-Forward Expanding Window**，輔以多層穩健性檢查（詳見上方「OOS 驗證方法論」段落）：

| 步驟 | 訓練期 | 測試期 | 訓練長度 |
|------|--------|--------|----------|
| 1 | 2000-01 ~ 2017-12 | 2018-01 ~ 2018-12 | 18 年 |
| 2 | 2000-01 ~ 2018-12 | 2019-01 ~ 2019-12 | 19 年 |
| 3 | 2000-01 ~ 2019-12 | 2020-01 ~ 2020-12 | 20 年 |
| 4 | 2000-01 ~ 2020-12 | 2021-01 ~ 2021-12 | 21 年 |
| 5 | 2000-01 ~ 2021-12 | 2022-01 ~ 2022-12 | 22 年 |
| 6 | 2000-01 ~ 2022-12 | 2023-01 ~ 2023-12 | 23 年 |
| 7 | 2000-01 ~ 2023-12 | 2024-01 ~ 2024-12 | 24 年 |
| 8 | 2000-01 ~ 2024-12 | 2025-01 ~ 2025-12 | 25 年 |

- 每一步重新訓練所有模型（HMM、Ridge、z-score），確保零 lookahead
- 統計檢驗力不足的問題，透過多預測 horizon（h=3/6/12）和 HAC 標準誤緩解

### Q3: Walk-forward 是每檔股票各跑一次嗎？

**不是。是每個因子跑一次（7 次），不是每檔股票跑一次（不是 199 次）。**

```
Walk-forward 跑 7 次：
  momentum_12_1  → walk-forward 8 步 → OOS 預測
  short_term_rev → walk-forward 8 步 → OOS 預測
  size_lnmcap    → walk-forward 8 步 → OOS 預測
  low_vol        → walk-forward 8 步 → OOS 預測
  value_hml      → walk-forward 8 步 → OOS 預測
  quality_rmw    → walk-forward 8 步 → OOS 預測
  investment_cma → walk-forward 8 步 → OOS 預測
```

199 檔股票在 Phase 1 就已經被「壓縮」成每因子每月一個 IC 數字。Phase 2 以後的所有分析都在因子層級操作，不再碰個股。

### Q4: 為什麼不用日頻 IC 來增加樣本量？

因子分數是月底算一次的。日頻 IC = 同一組月底排名反覆跟不同天的噪音做 rank correlation：

- 月頻 IC ~ 0.03-0.05（訊號清晰）
- 日頻 IC ~ 0.003-0.008（噪音主導，衰退訊號淹沒）

同理，日頻 HMM 會產生每隔幾天就切換的 micro regime，沒有經濟意義也無法據此做因子輪動（交易成本會吃掉 alpha）。

真正提升統計檢驗力的方法是：縮短預測 horizon（h=3/6/12 個月）、用 HAC 標準誤、和多切割點敏感度分析。詳見上方「OOS 驗證方法論」段落。
