"""
Data loading and downloading utilities for FADE project.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

DATA_START = "2000-01-01"
DATA_END = "2025-12-31"


# ── Download helpers ──────────────────────────────────────────────────────────

def download_ff_factors():
    """Download Fama-French 5 factors + Momentum (monthly) from Ken French's site."""
    import io
    import zipfile
    import urllib.request

    def _read_ff_csv_from_zip(url: str) -> pd.DataFrame:
        """Download and parse a Fama-French CSV from a zip file."""
        resp = urllib.request.urlopen(url)
        z = zipfile.ZipFile(io.BytesIO(resp.read()))
        csv_name = z.namelist()[0]
        raw = z.open(csv_name).read().decode("utf-8")

        # Find the start of monthly data (first line with a date-like integer)
        lines = raw.strip().split("\n")
        start_idx = None
        for i, line in enumerate(lines):
            first_field = line.split(",")[0].strip()
            if first_field.isdigit() and len(first_field) == 6:
                start_idx = i
                break
        if start_idx is None:
            raise ValueError("Could not find data start in FF CSV")

        # Find end of monthly data (blank line or annual section)
        end_idx = len(lines)
        for i in range(start_idx + 1, len(lines)):
            first_field = lines[i].split(",")[0].strip()
            if not first_field or (not first_field.replace("-", "").replace(".", "").isdigit()):
                end_idx = i
                break

        header_line = None
        for i in range(start_idx - 1, -1, -1):
            if lines[i].strip() and "," in lines[i]:
                header_line = i
                break

        data_lines = [lines[header_line]] + lines[start_idx:end_idx] if header_line else lines[start_idx:end_idx]
        df = pd.read_csv(io.StringIO("\n".join(data_lines)))
        first_col = df.columns[0]
        df = df.rename(columns={first_col: "date"})
        df["date"] = pd.to_datetime(df["date"].astype(str).str.strip(), format="%Y%m")
        df = df.set_index("date")
        df = df.apply(pd.to_numeric, errors="coerce")
        # Filter from start date onward
        df = df[df.index >= DATA_START]
        return df

    # FF5 monthly
    ff5_url = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_CSV.zip"
    ff5 = _read_ff_csv_from_zip(ff5_url)
    ff5 = ff5 / 100  # convert from percentage
    ff5.to_csv(RAW_DIR / "ff5_monthly.csv")

    # Momentum monthly
    mom_url = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_CSV.zip"
    mom = _read_ff_csv_from_zip(mom_url)
    mom = mom / 100
    mom.to_csv(RAW_DIR / "ff_momentum_monthly.csv")

    # Merge into processed ff_factors.parquet
    ff = ff5.join(mom, how="outer")
    ff.columns = [c.strip().lower().replace("-", "_") for c in ff.columns]
    ff.index.name = "date"
    ff.to_parquet(PROCESSED_DIR / "ff_factors.parquet")

    print(f"FF5: {ff5.shape}, Momentum: {mom.shape}")
    print(f"Saved to {RAW_DIR} and {PROCESSED_DIR / 'ff_factors.parquet'}")
    return ff


def download_equity_prices(tickers: Optional[list] = None):
    """Download daily equity prices via yfinance for S&P 500 constituents."""
    import yfinance as yf

    if tickers is None:
        # Fallback: current S&P 500 from Wikipedia
        tickers = _get_sp500_tickers()

    print(f"Downloading prices for {len(tickers)} tickers...")
    data = yf.download(tickers, start=DATA_START, end=DATA_END,
                       auto_adjust=True, threads=True)

    adj_close = data["Close"] if isinstance(data.columns, pd.MultiIndex) else data[["Close"]]
    adj_close = adj_close.dropna(axis=1, how="all")
    adj_close.to_parquet(RAW_DIR / "equity_prices.parquet")

    print(f"Saved equity prices: {adj_close.shape}")
    return adj_close


def _get_sp500_tickers() -> list:
    """Get current S&P 500 tickers from Wikipedia.
    Falls back to a hardcoded representative subset of ~200 large-cap tickers."""
    try:
        import urllib.request
        headers = {"User-Agent": "Mozilla/5.0"}
        req = urllib.request.Request(
            "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
            headers=headers,
        )
        resp = urllib.request.urlopen(req)
        tables = pd.read_html(resp.read().decode())
        tickers = tables[0]["Symbol"].str.replace(".", "-", regex=False).tolist()
        return tickers
    except Exception:
        pass

    # Fallback: large representative set of S&P 500 tickers
    return [
        "AAPL", "MSFT", "AMZN", "NVDA", "GOOGL", "GOOG", "META", "BRK-B", "UNH", "XOM",
        "LLY", "JPM", "JNJ", "V", "PG", "MA", "AVGO", "HD", "MRK", "COST",
        "ABBV", "CVX", "PEP", "KO", "ADBE", "WMT", "MCD", "CRM", "CSCO", "TMO",
        "BAC", "PFE", "ACN", "NFLX", "ABT", "LIN", "AMD", "DHR", "DIS", "ORCL",
        "CMCSA", "WFC", "PM", "INTC", "TXN", "VZ", "COP", "INTU", "NKE", "AMGN",
        "NEE", "UNP", "UPS", "RTX", "IBM", "QCOM", "NOW", "HON", "LOW", "SPGI",
        "BA", "ELV", "CAT", "GE", "DE", "AMAT", "SBUX", "GS", "BLK", "SYK",
        "T", "MDT", "ISRG", "LMT", "ADP", "BKNG", "MMC", "GILD", "PLD", "MDLZ",
        "TJX", "AXP", "LRCX", "CB", "SLB", "VRTX", "CI", "AMT", "TMUS", "ADI",
        "MO", "ZTS", "PANW", "REGN", "SO", "BDX", "DUK", "CME", "PGR", "ETN",
        "FI", "BSX", "KLAC", "NOC", "SNPS", "CL", "SHW", "MU", "ITW", "HUM",
        "CDNS", "ICE", "EOG", "WM", "MCO", "GD", "EMR", "FDX", "EW", "APD",
        "PH", "NSC", "TGT", "MMM", "MSI", "PYPL", "ORLY", "ROP", "CTAS", "USB",
        "DXCM", "AJG", "GM", "PSA", "HCA", "SRE", "OXY", "CCI", "NXPI", "PCAR",
        "TFC", "AFL", "CTSH", "KMB", "TDG", "MPC", "PSX", "AZO", "CARR", "AEP",
        "D", "MCHP", "AIG", "WELL", "F", "MSCI", "ECL", "PRU", "GIS", "MNST",
        "NUE", "SPG", "KDP", "VLO", "HLT", "WMB", "O", "CMG", "IDXX", "DOW",
        "A", "DHI", "ALL", "HSY", "ED", "BK", "YUM", "ROK", "WEC", "MTD",
        "PCG", "FAST", "OTIS", "PPG", "STZ", "LHX", "VRSK", "TEL", "DD", "XEL",
        "OKE", "IQV", "AWK", "EA", "CBRE", "KEYS", "HAL", "APTV", "GEHC", "EXC",
    ]


def download_vix_and_macro():
    """Download VIX and macro data (term spread, credit spread)."""
    import yfinance as yf
    import urllib.request
    import io

    # VIX
    vix = yf.download("^VIX", start=DATA_START, end=DATA_END, auto_adjust=True)
    vix_close = vix["Close"]
    if isinstance(vix_close, pd.DataFrame):
        vix_close = vix_close.iloc[:, 0]
    vix_close.name = "vix_close"
    vix_close.to_csv(RAW_DIR / "vix_daily.csv")
    print(f"VIX: {len(vix_close)} rows")

    # FRED macro data via direct CSV download
    def _download_fred(series_id: str) -> pd.Series:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={DATA_START}"
        resp = urllib.request.urlopen(url)
        df = pd.read_csv(io.BytesIO(resp.read()))
        date_col = [c for c in df.columns if "date" in c.lower()][0]
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.set_index(date_col)
        s = df.iloc[:, 0]
        s = pd.to_numeric(s, errors="coerce")
        s.name = series_id
        return s

    gs10 = _download_fred("GS10")
    gs2 = _download_fred("GS2")
    baa = _download_fred("BAA")
    aaa = _download_fred("AAA")

    macro = pd.DataFrame({"GS10": gs10, "GS2": gs2, "BAA": baa, "AAA": aaa})
    macro["term_spread"] = macro["GS10"] - macro["GS2"]
    macro["credit_spread"] = macro["BAA"] - macro["AAA"]
    macro.to_csv(RAW_DIR / "macro_daily.csv")
    print(f"Macro: {macro.shape}")

    return vix_close, macro


# ── Factor score construction ─────────────────────────────────────────────────

def build_factor_scores():
    """Construct factor scores from equity price data."""
    prices = load_equity_returns()

    # Monthly prices (calendar month end, aligned with regime labels)
    monthly = prices.resample("ME").last()
    monthly_ret = monthly.pct_change()

    # Precompute daily returns once for low_vol calculation
    daily_ret = prices.pct_change()
    # Build a mapping from monthly date -> position in daily index for fast slicing
    daily_idx_positions = {d: daily_ret.index.get_indexer([d], method="ffill")[0]
                           for d in monthly_ret.index[12:]}

    frames = []

    for date in monthly_ret.index[12:]:  # need 12 months history
        idx = monthly_ret.index.get_loc(date)
        valid = monthly_ret.iloc[idx].dropna()
        if len(valid) < 100:
            continue

        # ── momentum_12_1: 12-month return minus last 1 month ──
        ret_12 = monthly.iloc[idx] / monthly.iloc[idx - 12] - 1
        ret_1 = monthly.iloc[idx] / monthly.iloc[idx - 1] - 1
        mom = (ret_12 - ret_1).dropna()

        # ── short_term_rev: negative of 1-month return ──
        str_rev = -ret_1.dropna()

        # ── size_lnprice: -log(adjusted_price) as size proxy (inverted: small = high score) ──
        size = -np.log(monthly.iloc[idx]).dropna()

        # ── low_vol: inverse of trailing ~60-day realized vol ──
        daily_pos = daily_idx_positions.get(date, -1)
        if daily_pos >= 60:
            window = daily_ret.iloc[daily_pos - 60:daily_pos]
            vol = window.std() * np.sqrt(252)
            low_vol = (-vol).replace([np.inf, -np.inf], np.nan).dropna()
        else:
            low_vol = pd.Series(dtype=float)

        factors = {
            "momentum_12_1": mom,
            "short_term_rev": str_rev,
            "size_lnprice": size,
            "low_vol": low_vol,
        }

        common_tickers = set.intersection(*[set(f.index) for f in factors.values() if len(f) > 0])
        if len(common_tickers) < 100:
            continue
        common_list = list(common_tickers)

        for factor_name, scores in factors.items():
            s = scores.reindex(common_list).dropna()
            if len(s) < 100:
                continue
            # Winsorize at +/-3 SD then z-score
            mu, sigma = s.mean(), s.std()
            s = s.clip(mu - 3 * sigma, mu + 3 * sigma)
            z = (s - s.mean()) / s.std()

            chunk = pd.DataFrame({
                "ticker": z.index,
                "date": date,
                "factor_name": factor_name,
                "factor_score": z.values,
                "raw_value": scores.reindex(z.index).values,
            })
            frames.append(chunk)

    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df.to_parquet(PROCESSED_DIR / "factor_scores.parquet", index=False)
    print(f"Factor scores: {df.shape}, factors: {df['factor_name'].unique()}")
    return df


def build_ff_based_factor_scores():
    """Build additional factor scores from FF factor returns (value, quality)
    using factor-mimicking portfolio rolling 12-month returns as proxies."""
    ff = pd.read_parquet(PROCESSED_DIR / "ff_factors.parquet")

    factor_map = {
        "value_hml": "hml",
        "quality_rmw": "rmw",
        "investment_cma": "cma",
    }

    frames = []
    for factor_name, col in factor_map.items():
        if col not in ff.columns:
            continue
        cum_ret = (1 + ff[col]).cumprod()
        rolling_ret = (cum_ret / cum_ret.shift(12) - 1).dropna()
        chunk = rolling_ret.reset_index()
        chunk.columns = ["date", "ff_factor_return"]
        chunk["factor_name"] = factor_name
        frames.append(chunk)

    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df.to_parquet(PROCESSED_DIR / "ff_factor_scores.parquet", index=False)
    print(f"FF-based factor scores: {df.shape}")
    return df


# ── Market regime inputs ──────────────────────────────────────────────────────

def build_market_regime_inputs():
    """Merge market data into regime input features."""
    import yfinance as yf

    # Daily S&P 500 prices (needed for realized vol only)
    spy = yf.download("^GSPC", start=DATA_START, end=DATA_END, auto_adjust=True)
    spy_ret = spy["Close"].pct_change()
    if isinstance(spy_ret, pd.DataFrame):
        spy_ret = spy_ret.iloc[:, 0]

    # VIX (daily → monthly last)
    vix = pd.read_csv(RAW_DIR / "vix_daily.csv", index_col=0, parse_dates=True)
    if isinstance(vix, pd.DataFrame):
        vix_col = vix.iloc[:, 0] if "vix_close" not in vix.columns else vix["vix_close"]
    else:
        vix_col = vix
    vix_col.name = "vix_close"

    # Macro (daily → monthly last)
    macro = pd.read_csv(RAW_DIR / "macro_daily.csv", index_col=0, parse_dates=True)

    # Realized vol (21-day rolling std, annualized)
    realized_vol = spy_ret.rolling(21).std() * np.sqrt(252)
    realized_vol.name = "realized_vol"

    # Merge daily level/vol features and resample to monthly (last value)
    daily_levels = pd.DataFrame(vix_col).join([
        macro[["term_spread", "credit_spread"]],
        pd.DataFrame(realized_vol),
    ], how="outer")
    monthly = daily_levels.resample("ME").last().dropna()

    # Monthly market return from FF factors (already correct monthly frequency)
    ff = pd.read_parquet(PROCESSED_DIR / "ff_factors.parquet")
    ff_mkt = (ff["mkt_rf"] + ff["rf"]).rename("mkt_return")
    ff_mkt.index = ff_mkt.index + pd.offsets.MonthEnd(0)  # align to month-end

    # Join FF monthly return with monthly level features
    monthly = monthly.join(ff_mkt, how="inner")
    # Reorder: mkt_return first
    monthly = monthly[["mkt_return", "vix_close", "term_spread", "credit_spread", "realized_vol"]]
    monthly.index.name = "date"

    monthly.to_parquet(PROCESSED_DIR / "market_regime_inputs.parquet")
    print(f"Market regime inputs: {monthly.shape}")
    return monthly


# ── Synthetic data ────────────────────────────────────────────────────────────

def generate_synthetic_data():
    """Generate synthetic IC series with known decay parameters and regime-modulated decay."""
    rng = np.random.default_rng(42)
    n_months = 300  # 25 years

    # Regime sequence: alternate every ~36 months
    regime = np.zeros(n_months, dtype=int)
    t = 0
    current = 0
    while t < n_months:
        duration = rng.poisson(36) + 12
        regime[t:t + duration] = current
        t += duration
        current = 1 - current

    # Known parameters
    A = 0.05
    c = 0.01
    # Compute local time within each regime segment (resets at regime boundaries)
    local_t = np.zeros(n_months)
    for i in range(1, n_months):
        if regime[i] == regime[i - 1]:
            local_t[i] = local_t[i - 1] + 1
        # else: local_t[i] = 0 (already zero-initialized)

    lam = np.where(regime == 0, 0.01, 0.05)
    ic = A * np.exp(-lam * local_t) + c + rng.normal(0, 0.01, n_months)

    dates = pd.date_range("2000-01-01", periods=n_months, freq="ME")
    df = pd.DataFrame({
        "date": dates,
        "ic": ic,
        "regime": regime,
        "true_lambda_0": 0.01,
        "true_lambda_1": 0.05,
        "true_A": A,
        "true_c": c,
    })
    df.to_parquet(PROCESSED_DIR / "synthetic_ic.parquet", index=False)
    print(f"Synthetic IC: {df.shape}, regimes: {np.bincount(regime)}")
    return df


# ── Data loading helpers ──────────────────────────────────────────────────────

def load_ff_factors() -> pd.DataFrame:
    """Load processed Fama-French factors."""
    df = pd.read_parquet(PROCESSED_DIR / "ff_factors.parquet")
    assert not df.empty, "FF factors file is empty"
    return df


def load_equity_returns() -> pd.DataFrame:
    """Load raw equity prices (daily adjusted close)."""
    prices = pd.read_parquet(RAW_DIR / "equity_prices.parquet")
    if isinstance(prices.columns, pd.MultiIndex):
        prices.columns = prices.columns.get_level_values(-1)
    return prices


def load_market_inputs() -> pd.DataFrame:
    """Load processed market regime inputs."""
    df = pd.read_parquet(PROCESSED_DIR / "market_regime_inputs.parquet")
    assert not df.empty, "Market regime inputs file is empty"
    assert "mkt_return" in df.columns, "Missing mkt_return column"
    return df


def load_factor_scores() -> pd.DataFrame:
    """Load processed factor scores."""
    df = pd.read_parquet(PROCESSED_DIR / "factor_scores.parquet")
    assert not df.empty, "Factor scores file is empty"
    assert "factor_name" in df.columns, "Missing factor_name column"
    return df


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="FADE data loader")
    parser.add_argument("--download-ff", action="store_true")
    parser.add_argument("--download-equity", action="store_true")
    parser.add_argument("--download-macro", action="store_true")
    parser.add_argument("--build-scores", action="store_true")
    parser.add_argument("--build-regime-inputs", action="store_true")
    parser.add_argument("--generate-synthetic", action="store_true")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    if args.all or args.download_ff:
        download_ff_factors()
    if args.all or args.download_equity:
        download_equity_prices()
    if args.all or args.download_macro:
        download_vix_and_macro()
    if args.all or args.generate_synthetic:
        generate_synthetic_data()
    if args.all or args.build_scores:
        build_factor_scores()
    if args.all or args.build_regime_inputs:
        build_market_regime_inputs()
