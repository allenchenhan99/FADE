# FADE 計畫完整分析

## 一、計畫總覽

**FADE (Factor Lifecycle & Regime-Conditional Decay)** 是一個量化研究計畫，核心目標是回答三個問題：

1. Alpha 因子是否有可預測的「生命週期」（誕生 → 成熟 → 衰退）？
2. 市場環境（regime）是否會影響因子衰退的速度？
3. 擁擠指標（crowding proxies）能否提前預警因子即將衰退？

**專案狀態：全部完成（2026-03-07 至 2026-03-10）**

---

## 二、研究動機

傳統量化投資把因子當作靜態信號，但實際上：
- 回測漂亮的 Sharpe Ratio 在樣本外常常失效
- 資金持續流入已衰退的因子，不再提供超額報酬
- 缺乏因子輪動的時機判斷框架

這個計畫建立了一個**實證框架**來偵測、建模、預測因子衰退。

---

## 三、五大假說（H1-H5）與實證結果

| 假說 | 內容 | 統計檢驗 | 結果 |
|------|------|----------|------|
| **H1** | 因子 IC 時間序列有結構性斷點 | ADF 單根檢定 + PELT 變點偵測 | **支持** — 每個因子 14–17 個斷點 |
| **H2** | IC 衰退符合指數衰減模型 | Likelihood Ratio Test | **部分支持** — 2/4 price-based 顯著，R² < 0.07 |
| **H3** | 衰退速度因市場 regime 而異 | Friedman 檢定（非參數） | **不支持** — χ²=0.86, p=0.651 |
| **H4** | 擁擠指標能 Granger-cause IC 惡化 | Granger 因果檢定 + BHY 校正 | **不支持** — 0/66 檢定通過 BHY |
| **H5** | 整合模型 OOS 預測優於 naive 基準 | Diebold-Mariano 檢定（HAC） | **部分支持** — Net Sharpe 0.85 vs 0.83 |

**核心結論：** 簡單的 trailing IC 已能捕捉大部分可預測的變異。Regime 和 crowding 特徵在 S&P 500 大型股宇宙中增加的價值非常有限。誠實的空結果（H3、H4）本身就是有價值的研究貢獻。

---

## 四、方法論架構

**資料來源：** Fama-French 因子庫、yfinance 股價（~200 檔 S&P 500）、VIX、FRED 總經資料，時間範圍 2001–2025。

**7 個因子：**

| 因子 | 類型 | 建構方式 |
|------|------|----------|
| momentum_12_1 | Price-based | 12 個月報酬減 1 個月報酬 |
| short_term_rev | Price-based | 負 1 個月報酬 |
| size_lnprice | Price-based | −log(調整後股價) |
| low_vol | Price-based | 60 日實現波動率的倒數 |
| value_hml | FF proxy | HML 36 個月滾動平均 |
| quality_rmw | FF proxy | RMW 36 個月滾動平均 |
| investment_cma | FF proxy | CMA 36 個月滾動平均 |

**核心方法鏈：**

```
Rolling IC 計算 → HMM Regime 辨識 → Regime-Conditional 衰退曲線擬合
                                    ↗
           Crowding Proxy 建構 → Granger Causality
                                    ↘
                              整合預測模型 → Walk-forward OOS 驗證
```

**關鍵技術細節：**

- **IC 計算：** Spearman rank correlation（因子分數 vs 1 個月前瞻報酬），最少 30 檔股票
- **衰退模型：** IC(t) = A·e^(-λt) + c，半衰期 t½ = ln(2)/λ，含 boundary 偵測
- **HMM：** K=3 Gaussian HMM（bull/neutral/crisis），BIC 選模，20 次隨機初始化
- **變點偵測：** PELT（RBF kernel），BIC penalty，最小段長 12 個月
- **擁擠指標：** 因子報酬偏態 + 成對相關性（expanding window z-score，無 lookahead）
- **整合模型：** Ridge 迴歸，≤10 特徵，8 個 expanding window walk-forward
- **多重檢定校正：** BHY（Benjamini-Hochberg-Yekutieli），FDR = 0.05

---

## 五、八個 Phase 拆解

| Phase | 目標 | 完成日期 | 關鍵產出 |
|-------|------|----------|----------|
| **Phase 0** | 環境 + 資料取得 | 2026-03-07 | 5 個原始資料檔 (16.9 MB) + 13 個 parquet (8.5 MB) |
| **Phase 1** | Rolling IC/ICIR + 定態檢定 | 2026-03-07 | ic_series, ADF 結果, 9 張圖, descriptive stats |
| **Phase 2** | HMM Regime + PELT 變點 | 2026-03-08 | regime_labels (K=3), 14–17 changepoints/factor, 8 張圖 |
| **Phase 3** | Regime-Conditional 衰退分析 | 2026-03-08 | 衰退擬合 + bootstrap CI, Friedman 檢定, 15 張圖 |
| **Phase 4** | Crowding Proxy + Granger 因果 | 2026-03-08 | 2 個 crowding proxies, 66 個 Granger 檢定, 12 張圖 |
| **Phase 5** | 整合模型 + OOS 驗證 | 2026-03-09 | walk-forward 預測, DM 檢定, 因子擇時策略, 4 張圖 |
| **Phase 6** | 論文撰寫 | 2026-03-09 | ~30 頁研究報告 + 簡報大綱 + 產品化路線圖 + 13 張 final figures |
| **Phase 7** | 測試與品質保證 | 2026-03-10 | 115 個 pytest 測試（8 個測試檔 + conftest.py） |

**程式碼：** 7 個模組，4,734 行 | **測試：** 115 個，全部通過，~10 秒 | **資料：** 7 因子，~200 檔股票，300 個月

---

## 六、主要實證結果

### H1：結構性斷點（支持）
- 每個因子 IC 序列偵測到 14–17 個 PELT 斷點
- 斷點集中在 GFC (2008)、COVID (2020)、升息 (2022) 期間
- 所有 7 個因子 ADF 拒絕單根（定態），但定態不排除結構性斷點

### H2：指數衰退（部分支持）
- 2/4 price-based 因子顯著（short_term_rev p=0.033, size_lnprice p<0.001）
- 但 R² < 0.07 — 衰退真實存在但幾乎無法解釋變異
- FF-based 因子因 36 個月滾動平均導致 DW ≈ 0.01（殘差嚴重自相關），LR 檢定無效

### H3：Regime 依賴的衰退速度（不支持）
- Friedman 檢定：χ²=0.86, p=0.651
- 反直覺發現：λ_crisis < λ_bull（5/5 有效擬合）— 因子在危機中衰退更慢
- Bootstrap CI 極寬，regime 間大量重疊

### H4：擁擠指標領先 IC 下降（不支持）
- 66 個 Granger 檢定（11 pairs × 6 lags），BHY 校正後 0 個顯著
- 最接近的：low_vol × pairwise_corr（raw p=0.003, BHY p=0.509）
- CCF 顯示 FF 因子在 lag 12 有 peak — 是 12 個月滾動 IC 的結構性偽像

### H5：整合模型 OOS 表現（部分支持）
- 對 random walk 顯著（4/7），對 trailing mean 僅 1/7（momentum）
- Ridge alpha=1000 比例 42.7% — 模型自動退化為只有截距
- Feature importance：ic_current 遠超其他特徵 3 倍以上

### 因子擇時策略
| 策略 | Net Sharpe | 年化報酬 | 最大回撤 |
|------|-----------|----------|----------|
| Integrated timing | 0.853 | 5.9% | −11.7% |
| Trailing IC timing | 0.825 | 5.3% | −10.9% |
| Equal weight（無擇時） | 0.052 | 0.3% | −16.6% |

---

## 七、計畫設計亮點

### 1. 阻塞性檢查點（Blocking Gates）
- **Phase 0 的 data availability gate：** 至少 5 個因子可建構才能繼續 ✓
- **Phase 4 的 MVP checkpoint：** 先驗證 2 個最可靠的 proxy ✓
- **Phase 5 的 MVP checkpoint：** 先做 single split 驗證無 lookahead ✓

### 2. 防止 Lookahead Bias 的多重保護
- 擴展窗口標準化（不使用未來分布）✓
- Walk-forward 再訓練 HMM ✓
- 測試驗證 expanding z-score 和 12 個月 target shift ✓

### 3. 測試覆蓋完整
- 115 個 pytest 測試，涵蓋所有 7 個模組
- Synthetic-first：單元測試不依賴磁碟資料
- Property-based：驗證數學不變量（IC ∈ [-1,1], posteriors ∑=1）
- Regression tests：釘住 CSV 產出的關鍵統計量

### 4. 穩健性檢查
- 滾動窗口敏感度分析
- 多種衰退模型比較（指數/線性/常數，AIC/BIC）
- BOCPD 作為 PELT 的替代驗證
- Durbin-Watson 偵測殘差自相關
- Bootstrap block=6, n=1000 估計半衰期信賴區間

---

## 八、已知限制

| 限制 | 影響 |
|------|------|
| 存活偏差：使用現有 S&P 500 成分股 | IC 可能高估 |
| Size proxy：log(price) 而非 log(market cap) | 因子精確度降低 |
| 擁擠指標有限：僅 2 個（缺 WRDS 基金流量資料） | H4 檢驗力不足 |
| FF proxy 自相關：36 個月滾動平均 → DW ≈ 0.01 | H2 對 FF 因子的 LR 檢定無效 |
| 199/200 tickers：FI 下載失敗（可能已下市） | 影響極小 |

---

## 九、專案文件結構

```
FADE/
├── src/                               # 4,734 行程式碼
│   ├── utils/data_loader.py           # 資料取得與因子建構
│   ├── factors/ic_calculator.py       # IC, ICIR, ADF 檢定
│   ├── factors/crowding_proxies.py    # LS 報酬, Granger, CCF
│   ├── regime/hmm_model.py            # HMM 擬合/預測/標籤
│   ├── regime/changepoint.py          # PELT & BOCPD
│   ├── decay/decay_model.py           # 衰退模型, bootstrap, H3
│   └── decay/integrated_model.py      # Ridge walk-forward, DM, 擇時
├── tests/                             # 115 個測試
├── data/{raw,processed}/              # 原始與處理後資料
├── outputs/{tables,figures}/          # 23 個 CSV, 47 張圖
├── Phase/Phase0–Phase7/               # 各 Phase 執行紀錄
├── REPORT.md                          # 完整專案報告（含圖表描述）
├── README.md                          # 精簡專案首頁
├── plan.md                            # 詳細執行計畫
├── CHECKLISTS.md                      # Task-level 完成追蹤
└── requirements.txt                   # 16 個套件依賴
```

---

## 十、總結

FADE 是一份完整、嚴謹的量化研究專案，從假說設定到統計檢驗、防 lookahead 機制、穩健性檢查、到單元測試，皆有系統性的規劃與執行。

**核心發現：** 因子 IC 確實存在結構性斷點（H1），指數衰退模式可偵測但解釋力極低（H2），而 regime、crowding 特徵在 S&P 500 大型股宇宙中無法提供額外預測力（H3、H4）。一個簡單的 trailing IC 擇時規則就能捕捉到整合模型的絕大部分效益（H5）。

**學術貢獻：** 框架本身的價值在於（1）系統性的因子生命週期診斷管線，（2）對「什麼不管用」的誠實量化，以及（3）可擴展至更豐富信號集（WRDS 資料、國際市場）的基礎架構。

**全部 8 個 Phase 已完成，115 個測試全部通過。**
