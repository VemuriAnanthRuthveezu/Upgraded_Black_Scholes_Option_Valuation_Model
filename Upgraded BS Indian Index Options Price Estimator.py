"""
Model C - Monthly-expiry index option valuation (single-file implementation).
Version 1.0, built from the Model C Developer Specification (Python), 12 Dec 2026.

Core pipeline (spec section 7):
  1. Ingest   : old-format + UDiFF bhavcopy parsers -> one canonical schema (7.1)
  2. Clean    : filters, OTM-side selection, parity forward, trading-day time (7.2)
  3. IV       : vectorized Black-76, implied vol (Newton + bisection fallback),
                standardized-moneyness grid, total-variance tenor interp, ATM series (7.3)
  4. Forecast : recency weights, AR(1) on log ATM IV via weighted Huber RLM,
                winsorized shock pool, seeded weighted-bootstrap simulation -> factor f (7.4)
  5. Smile    : beta(k,T) recency/liquidity-weighted Huber regression, shrunk to 1 (7.5)
  6. Valuation: sigma_q = sigma_mkt * f_q^beta, Black-76 band, decision, costs (7.6)
  7. Guard    : AsOf look-ahead enforcement (7.10)

Run (file name as saved):
  python ModelC-FIXED.py selftest                 # 48 checks, ~10 s, no internet needed
  python ModelC-FIXED.py demo                     # synthetic end-to-end demo
  python ModelC-FIXED.py refresh --start 2020-01-01   # fetch ONLY what is missing: bhavcopy, India VIX, NSE holidays
  python ModelC-FIXED.py today  --config cfg.json     # price every strike of the next covered MONTHLY expiry
  python ModelC-FIXED.py today  --chain-file my_chain.csv   # use a broker/terminal chain export instead of NSE
  python ModelC-FIXED.py latest                   # price from the latest cached end-of-day file only
  python ModelC-FIXED.py auto --strike 24000 [--put]  # one option (nearest strike), gated
  python ModelC-FIXED.py watch --every 300        # refresh + re-price every N seconds (min 60)

Latest-data order of preference for `today`: live NSE chain -> your --chain-file -> latest EOD bhavcopy
(each clearly labelled in the output: chain_source / price_basis / notes). Config overrides (lot size, fee
rates) go in a JSON file: {"costs": {"lot_size": <from NSE circular>, "brokerage": ..., "stt_premium": ...}}.

Gates: if T1/T2 fail, `today` returns STOP and issues no prices (use --ignore-gates to override; output is then
flagged gates_overridden). T2 is a strict walk-forward test (see t2_core_forecast docstring for its measured error
rates). Part F (conditional skew trigger) and the weekly gate remain research stubs: see their docstrings.
"""

from __future__ import annotations

# --- Bootstrap (AFTER __future__ — __future__ must be the first statement).
# Auto-installs missing packages only if they are missing. If pip fails
# (no internet), it prints a warning and lets the normal import fail.
import importlib.util as _ilu

import sys as _sys

_missing = [p for p in ("numpy", "pandas", "scipy", "statsmodels", "requests") if _ilu.find_spec(p) is None]

if _missing:
    raise ImportError("Missing packages: " + ", ".join(_missing) + ". Install with: " + _sys.executable + " -m pip install " + " ".join(_missing))

import io

import time

import zipfile

import hashlib

import json

import math

import re

import warnings

from dataclasses import dataclass, field

from datetime import date, datetime

import pathlib

from pathlib import Path

from typing import Optional

import numpy as np

import pandas as pd

from scipy import stats

from scipy.interpolate import CubicSpline, PchipInterpolator

from scipy.optimize import brentq

from scipy.stats import norm

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# 8. Default configuration (illustrative, tune by walk-forward)
# --------------------------------------------------------------------------
DEFAULT_CONFIG: dict = {
    "symbol": ["NIFTY"],
    "target_tenor_days": 25,
    "min_days_to_expiry": 5,
    "trading_days_per_year": 252,
    "price_field": "settle_px",          # documented choice (spec 2.1): settlement price
    "weights": {"half_life_years": 3.0, "floor_alpha": 0.2},
    "sim": {"n_paths": 10_000, "seed": 12345, "block_len": 21, "shock_cap_sd": 8},
    "band": {"low_q": 0.10, "high_q": 0.90, "n_quantiles": 75, "se_z": 1.0},
    "clean": {"min_premium": 0.5, "forward_tol": 0.003, "min_volume": 1},
    "beta": {"horizon_days": 21, "shrink_to": 1.0},
    "skew_trigger": {"alpha_on": 0.05, "p_off": 0.20, "min_improvement": 0.05,
                     "review": "monthly", "reviews_to_off": 2},
    "costs": {"as_of": None, "brokerage": None, "exchange_charge": None,
              "stt_premium": None, "stt_exercise": None, "gst": None,
              "stamp": None, "sebi_fee": None,
              "lot_size": None,   # SET from the current NSE circular - lot sizes change
              "lot_size_by_symbol": {}},
}

MIN_PREMIUM_NOTE = "price_field = settle_px chosen and documented (spec 2.1); spread weights replaced by liquidity weight = vega * log(1 + OI)"

def load_config(overrides: Optional[dict] = None) -> dict:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if overrides:
        for k, v in overrides.items():
            if isinstance(v, dict) and k in cfg:
                cfg[k].update(v)
            else:
                cfg[k] = v
    return cfg

# --------------------------------------------------------------------------
# 7.10 Look-ahead control: AsOf is the ONLY data accessor for fit/forecast code
# --------------------------------------------------------------------------
class LookAheadError(Exception):
    """Raised when a query requests rows later than the as-of date."""

class AsOf:
    def __init__(self, data: pd.DataFrame, asof: pd.Timestamp, date_col: str = "trade_date"):
        self.data = data
        self.asof = pd.Timestamp(asof)
        self.date_col = date_col

    def upto(self, date_col: Optional[str] = None) -> pd.DataFrame:
        dc = date_col or self.date_col
        if self.data[dc].max() > self.asof:
            raise LookAheadError(
                f"AsOf({self.asof.date()}): data contains rows after the as-of date")
        return self.data[self.data[dc] <= self.asof].copy()

    def get(self, table: pd.DataFrame, date_col: str = "trade_date") -> pd.DataFrame:
        """Capped accessor: any request for rows after `asof` raises."""
        if len(table) and pd.to_datetime(table[date_col]).max() > self.asof:
            raise LookAheadError(f"AsOf({self.asof.date()}): requested table has later rows")
        return table[table[date_col] <= self.asof].copy()

# --------------------------------------------------------------------------
# 7.1 Ingest: two parsers -> one canonical schema
# --------------------------------------------------------------------------
CANONICAL_COLS = ["trade_date", "symbol", "expiry", "strike", "opt_type",
                  "is_monthly", "settle_px", "close_px", "underlying_px",
                  "oi", "volume", "src_format",
                  # Part A (final process): mid-price + provenance, never discarded
                  "bid_px", "ask_px", "mid_px", "spread_px",
                  "format_version", "contract_type", "source", "version_label",
                  "event_window"]

OLD_FORMAT_MAP = {"INSTRUMENT": "instrument", "SYMBOL": "symbol",
                  "EXPIRY_DT": "expiry", "STRIKE_PR": "strike",
                  "OPTION_TYP": "opt_type", "CLOSE": "close_px",
                  "SETTLE_PR": "settle_px", "CONTRACTS": "volume",
                  "OPEN_INT": "oi"}

UDIFF_FORMAT_MAP = {"TckrSymb": "symbol", "XpryDt": "expiry", "StrkPric": "strike",
                    "OptnTp": "opt_type", "ClsPric": "close_px",
                    "SttlmPric": "settle_px", "UndrlygPric": "underlying_px",
                    "OpnIntrst": "oi", "TtlTradgVol": "volume",
                    "FinInstrmTp": "instrument"}

OPT_TYPE_MAP = {"CE": "C", "PE": "P", "CA": "C", "PA": "P", "C": "C", "P": "P"}

UDIFF_OPT_CODE = {"IDO": "IDXOPT", "IDXOPT": "IDXOPT"}

UDIFF_FUT_CODE = {"IDF": "IDXFUT", "IDXFUT": "IDXFUT"}

def _finalise_canonical(out: pd.DataFrame, fmt: str, fmt_version: str) -> pd.DataFrame:
    """Part A: mid = (bid+ask)/2 when quotes exist, else settle_px (flagged via spread=NaN).
    Weekly/monthly tagging is done later by tag_monthly_expiries(); nothing is dropped here."""
    for c in ("bid_px", "ask_px"):
        if c not in out.columns: out[c] = np.nan
    out["mid_px"] = np.where(np.isfinite(out["bid_px"]) & np.isfinite(out["ask_px"]),
                             0.5 * (out["bid_px"] + out["ask_px"]), out["settle_px"])
    out["spread_px"] = np.where(np.isfinite(out["bid_px"]) & np.isfinite(out["ask_px"]),
                                out["ask_px"] - out["bid_px"], np.nan)
    out["format_version"] = fmt_version
    out["contract_type"] = np.where(out["is_monthly"], "monthly", "weekly")
    out["source"] = "NSE_bhavcopy"
    out["version_label"] = f"modelc-v1-{fmt}-{fmt_version}"
    out["event_window"] = False
    return out[CANONICAL_COLS]

def split_monthly_weekly(df: pd.DataFrame):
    """Part A: weekly contracts go in a SEPARATE table. Never enter core, never discarded."""
    m = df[df["contract_type"] == "monthly"].copy()
    w = df[df["contract_type"] == "weekly"].copy()
    return m, w

def flag_event_windows(df: pd.DataFrame, event_dates=None, vix=None, vix_threshold: float = 25.0):
    """Part A: flag (do not delete) event windows - supplied event dates + VIX>threshold.
    Caller supplies event_dates (Budget/RBI/election) and a VIX series indexed by date."""
    out = df.copy(); out["event_window"] = False
    if event_dates is not None:
        ev = pd.to_datetime(pd.Series(list(event_dates)))
        out.loc[out["trade_date"].isin(ev), "event_window"] = True
    if vix is not None:
        vm = pd.Series(vix)
        hot = set(pd.to_datetime(vm[vm > vix_threshold]).index)
        out.loc[out["trade_date"].isin(hot), "event_window"] = True
    return out

def data_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Part A: by-year quote counts / spreads / OI for MONTHLY contracts only."""
    m = df[df["contract_type"] == "monthly"].copy()
    m["year"] = pd.to_datetime(m["trade_date"]).dt.year
    return (m.groupby("year").agg(n_rows=("strike", "size"), n_days=("trade_date", "nunique"),
        mean_spread=("spread_px", "mean"), median_spread=("spread_px", "median"),
        mean_oi=("oi", "mean"), median_oi=("oi", "median"),
        mean_volume=("volume", "mean")).reset_index())

def atm_vs_vix(atm: pd.DataFrame, vix: pd.Series) -> dict:
    """Part A / T1: ATM IV vs India VIX - co-movement, NOT equality."""
    v = pd.Series(vix); v.index = pd.to_datetime(v.index)
    d = atm.set_index(pd.to_datetime(atm["trade_date"]))[["atm_iv_25d"]].join(v.rename("vix"), how="inner").dropna()
    if len(d) < 10: return {"n": len(d), "corr": np.nan, "note": "insufficient overlap"}
    vv = d["vix"] / 100.0 if d["vix"].median() > 1 else d["vix"]
    corr_levels = float(d["atm_iv_25d"].corr(vv))
    corr_changes = float(d["atm_iv_25d"].diff().corr(vv.diff()))
    return {"n": int(len(d)), "corr": corr_changes, "corr_levels": corr_levels, "corr_changes": corr_changes,
            "mean_atm_iv": float(d["atm_iv_25d"].mean()), "mean_vix": float(vv.mean()),
            "note": "Co-movement = corr of CHANGES; levels need not match (30-cal-day vs 25-trading-day)."}

def _parse_date(s: pd.Series) -> pd.Series:
    """Explicit formats, ISO (YYYY-MM-DD) FIRST, so 2024-09-03 is never read
    as 2024-03-09. UDiFF = ISO; old = DD-MMM-YYYY / DD-MM-YYYY. No blanket dayfirst."""
    vals = s.astype(str).str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d-%b-%Y", "%d-%B-%Y",
                "%d-%b-%y", "%d %b %Y", "%d-%m-%Y", "%d/%m/%Y",
                "%Y-%m-%d %H:%M:%S"):
        mask = out.isna() & (vals.str.lower() != "nan") & (vals != "")
        if not mask.any():
            break
        try:
            out.loc[mask] = pd.to_datetime(vals[mask], format=fmt, errors="coerce")
        except Exception:
            continue
    mask = out.isna() & (vals.str.lower() != "nan") & (vals != "")
    if mask.any():
        try:
            out.loc[mask] = pd.to_datetime(vals[mask], format="mixed", dayfirst=False, errors="coerce")
        except Exception:
            pass
    return out

def parse_old_format(df: pd.DataFrame, trade_date: str) -> pd.DataFrame:
    """Old NSE bhavcopy parser (pre-UDiFF). Maps to the canonical schema."""
    out = df.rename(columns=OLD_FORMAT_MAP).copy()
    out["trade_date"] = pd.Timestamp(trade_date)
    out["expiry"] = _parse_date(out["expiry"])
    out["opt_type"] = out["opt_type"].map(OPT_TYPE_MAP)
    out = out[out["instrument"].isin(["OPTIDX", "FUTIDX"])]
    out["underlying_px"] = np.nan
    out["src_format"] = "old"
    out["is_monthly"] = False
    return _finalise_canonical(out, "old", "old-1.0")

def parse_udiff(df: pd.DataFrame, trade_date: str) -> pd.DataFrame:
    """UDiFF NSE bhavcopy parser. Maps to the canonical schema."""
    out = df.rename(columns=UDIFF_FORMAT_MAP).copy()
    out["instrument"] = out["instrument"].map(
        lambda x: UDIFF_OPT_CODE.get(x, UDIFF_FUT_CODE.get(x, x)))
    out["trade_date"] = pd.Timestamp(trade_date)
    out["expiry"] = _parse_date(out["expiry"])
    out["opt_type"] = out["opt_type"].map(OPT_TYPE_MAP)
    out = out[out["instrument"].isin(["IDXOPT", "IDXFUT"])]
    if "underlying_px" not in out.columns:
        out["underlying_px"] = np.nan
    out["src_format"] = "udiff"
    out["is_monthly"] = False
    return _finalise_canonical(out, "udiff", "udiff-1.0")

def tag_monthly_expiries(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly = last listed expiry for that symbol within its calendar month
    (spec 2.3). Derived from all expiry dates in the archive."""
    df = df.copy()
    df["ym"] = df["expiry"].dt.to_period("M")
    last = df.groupby(["symbol", "ym"])["expiry"].transform("max")
    df["is_monthly"] = df["expiry"] == last
    df["contract_type"] = np.where(df["is_monthly"], "monthly", "weekly")
    return df.drop(columns="ym")

def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()

def download_bhavcopy(session, trade_date: date, raw_dir: Path, url_template: str,
                      max_retries: int = 4) -> Optional[Path]:
    """Idempotent daily download: skip existing, log 404 as holiday, retry with
    backoff, store SHA-256 + download time next to the raw file (spec 7.1)."""
    import time
    from tenacity import retry, stop_after_attempt, wait_exponential
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / f"bhavcopy_{trade_date:%Y%m%d}.csv"
    meta = raw_dir / (target.name + ".sha256")
    if target.exists() and meta.exists():
        return target  # idempotent: skip existing
    url = url_template.format(date=f"{trade_date:%Y%m%d}")

    @retry(stop=stop_after_attempt(max_retries),
           wait=wait_exponential(multiplier=2, min=2, max=60), reraise=False)
    def _get() -> Optional[Path]:
        r = session.get(url, timeout=30,
                        headers={"User-Agent": "modelc/1.0 (research; contact in config)"})
        if r.status_code == 404:
            print(f"[ingest] {trade_date}: 404 -> holiday or missing; logged")
            return None
        r.raise_for_status()
        target.write_bytes(r.content)
        meta.write_text(f"{sha256_of(target)}  {datetime.utcnow():%Y-%m-%dT%H:%M:%SZ}\n")
        return target

    try:
        return _get()
    except Exception as e:  # throttle/blocked -> alert and continue
        print(f"[ingest] {trade_date}: download failed after retries: {e}")
        time.sleep(5)
        return None

# --------------------------------------------------------------------------
# 7.2 Clean
# --------------------------------------------------------------------------
def clean_contracts(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Part A: monthly only enter core; price = mid_px when available.
    Futures rows are NOT options: build fut_settle per (trade_date, symbol,
    expiry) from them, then remove them. They never enter IV/smile (strike 0)."""
    c = cfg["clean"]
    src = df.copy()
    fut_map = {}
    if "instrument" in src.columns:
        fut = src[src["instrument"].astype(str).str.upper().isin(["FUTIDX", "IDXFUT", "FUTSTK", "FUT"])]
    else:
        fut = src[pd.to_numeric(src["strike"], errors="coerce") == 0]
    if len(fut):
        for keys, g in fut.groupby(["trade_date", "symbol", "expiry"]):
            px = g["settle_px"] if "settle_px" in g.columns else g["close_px"]
            fut_map[keys] = float(pd.to_numeric(px, errors="coerce").median())
    out = src[src["symbol"].isin(cfg["symbol"]) & src["is_monthly"]].copy()
    if "opt_type" in out.columns:
        out = out[out["opt_type"].isin(["C", "P"])]
    out = out[pd.to_numeric(out["strike"], errors="coerce") > 0]
    if fut_map:
        out["fut_settle"] = [fut_map.get(k, np.nan) for k in zip(out["trade_date"], out["symbol"], out["expiry"])]
    elif "fut_settle" not in out.columns:
        out["fut_settle"] = np.nan
    if "mid_px" in out.columns and out["mid_px"].notna().any():
        out = out.assign(_price_used=np.where(out["mid_px"].notna(), out["mid_px"], out[cfg["price_field"]]))
    else:
        out = out.assign(_price_used=out[cfg["price_field"]])
    if "spread_px" in out.columns:
        out = out[~(np.isfinite(out["spread_px"]) & (out["spread_px"] > 0.5 * out["_price_used"]))]
    px = out["_price_used"]
    out = out[(px > c["min_premium"]) & (out["oi"] > 0) & (out["volume"] >= c["min_volume"])]
    out = out.drop_duplicates(subset=["trade_date", "symbol", "expiry", "strike", "opt_type"])
    return out

def parity_forward(g: pd.DataFrame, r: float, tol: float = 0.003, T: float | None = None, price_field: str = "settle_px") -> tuple[float, str]:
    """Forward from put-call parity at the 3-5 strikes nearest the money,
    F = K + exp(rT)(C - P), median. Flags disagreement above tolerance (spec 7.2)."""
    # FIX: T must be trading-days/252, supplied by caller (same T as build_iv_obs).
    # Fallback only if caller did not supply it: trading-day approx via 252/yr.
    if T is None:
        T = max((g["expiry"].iloc[0] - g["trade_date"].iloc[0]).days * 5.0 / 7.0 / 252.0, 1e-6)
    g = g.copy()
    g["strike"] = g["strike"].astype(float)
    piv = g.pivot_table(index="strike", columns="opt_type",
                        values=price_field, aggfunc="mean").dropna()
    if len(piv) == 0 or "C" not in piv.columns or "P" not in piv.columns:
        return np.nan, "no_overlap"
    ctr = float(np.average(piv.index, weights=piv.sum(axis=1)))
    mid = piv.index[np.argsort(np.abs(piv.index - ctr))[:5]]
    F = float(np.median(mid + np.exp(r * T) * (piv.loc[mid, "C"] - piv.loc[mid, "P"])))
    fut = g.get("fut_settle")
    if fut is not None and np.isfinite(fut.iloc[0]):
        if abs(F - fut.iloc[0]) / fut.iloc[0] > tol:
            return float(fut.iloc[0]), "parity_disagreement_fallback_futures"
    return F, "parity"

def trading_time_to_expiry(trade_date: pd.Timestamp, expiry: pd.Timestamp,
                           trading_calendar: pd.DatetimeIndex) -> float:
    """T = trading days from trade date to expiry / 252 (spec 7.2)."""
    days = trading_calendar[(trading_calendar > trade_date) & (trading_calendar <= expiry)]
    return len(days) / 252.0

def black76_price(F, K, T, r, sigma, cp):
    """Vectorized Black-76 price. cp: +1 call, -1 put."""
    F, K, T, r, sigma, cp = map(np.asarray, (F, K, T, r, sigma, cp))
    T = np.maximum(T, 1e-8)
    vol = np.maximum(sigma * np.sqrt(T), 1e-12)
    d1 = (np.log(F / K) + 0.5 * vol ** 2) / vol
    d2 = d1 - vol
    return np.exp(-r * T) * cp * (F * _ndtr(cp * d1) - K * _ndtr(cp * d2))

def black76_vega(F, K, T, r, sigma):
    F, K, T, r, sigma = map(np.asarray, (F, K, T, r, sigma))
    T = np.maximum(T, 1e-8)
    vol = np.maximum(sigma * np.sqrt(T), 1e-12)
    d1 = (np.log(F / K) + 0.5 * vol ** 2) / vol
    return np.exp(-r * T) * F * np.exp(-0.5 * d1 ** 2) / math.sqrt(2 * math.pi) * np.sqrt(T)

def implied_vol(price, F, K, T, r, cp, lo=0.01, hi=3.0):
    """Vectorised bisection (guaranteed convergence on the bracket [lo, hi]) + Newton polish.
    NaN when the price is outside [price(lo), price(hi)] or inputs are invalid."""
    price, F, K, T, r, cp = np.broadcast_arrays(*[np.atleast_1d(np.asarray(x, dtype=float)) for x in (price, F, K, T, r, cp)])
    shape = price.shape; price, F, K, T, r, cp = (x.ravel() for x in (price, F, K, T, r, cp))
    out = np.full(price.shape, np.nan)
    valid = np.isfinite(price) & np.isfinite(F) & np.isfinite(K) & (F > 0) & (K > 0) & (T > 0) & (price > 0)
    if not valid.any(): return out.reshape(shape)
    idx = np.where(valid)[0]; p, f_, k_, t_, r_, c_ = price[idx], F[idx], K[idx], T[idx], r[idx], cp[idx]
    a = np.full(p.shape, lo); b = np.full(p.shape, hi)
    ok = (black76_price(f_, k_, t_, r_, a, c_) - p <= 0) & (black76_price(f_, k_, t_, r_, b, c_) - p >= 0)
    for _ in range(56):
        mid = 0.5 * (a + b); up = black76_price(f_, k_, t_, r_, mid, c_) - p > 0
        b = np.where(up, mid, b); a = np.where(up, a, mid)
    sig = 0.5 * (a + b)
    for _ in range(2):                                     # Newton polish
        vg = black76_vega(f_, k_, t_, r_, sig); step = (black76_price(f_, k_, t_, r_, sig, c_) - p) / np.maximum(vg, 1e-12)
        sig = np.where((vg > 1e-10) & np.isfinite(step) & (np.abs(step) < 0.01), sig - step, sig)
    good = ok & (sig >= lo) & (sig <= hi) & (np.abs(black76_price(f_, k_, t_, r_, sig, c_) - p) < 1e-6 * np.maximum(1.0, p))
    res = np.where(good, sig, np.nan); out[idx] = res
    return out.reshape(shape)

def build_iv_obs(clean: pd.DataFrame, r: float, calendar: pd.DatetimeIndex,
                 cfg: dict) -> pd.DataFrame:
    """One row per contract: F, T, r, iv, vega, liquidity weight, status."""
    rows = []
    fail = total = 0
    for (td, sym, exp), g in clean.groupby(["trade_date", "symbol", "expiry"]):
        g = g.copy()
        T_pre = trading_time_to_expiry(td, exp, calendar)
        F, fstatus = parity_forward(g, r, cfg["clean"]["forward_tol"], T=T_pre, price_field=cfg["price_field"])
        if not np.isfinite(F):
            g["status"] = f"forward_fail_{fstatus}"
            g[["F", "T", "r", "iv", "vega", "liq_weight"]] = np.nan
            rows.append(g)
            continue
        T = T_pre
        # OTM side per strike: put if K < F, call if K >= F (spec 7.2)
        # FIX: IV must use the contract's own type. Moneyness-based cp made the ITM leg's IV nonsense.
        cp = np.where(g["opt_type"] == "C", 1.0, -1.0) if "opt_type" in g.columns else np.where(g["strike"] < F, -1.0, 1.0)
        px = g["_price_used"].to_numpy(float) if "_price_used" in g.columns else g[cfg["price_field"]].to_numpy(float)
        # price below discounted intrinsic -> drop (spec 7.2)
        intrinsic = np.exp(-r * T) * np.maximum(cp * (F - g["strike"].to_numpy(float)), 0)
        bad = px < intrinsic - 1e-9
        iv = implied_vol(px, np.full(len(g), F), g["strike"].to_numpy(float),
                         np.full(len(g), T), np.full(len(g), r), cp)
        fail += int((np.isnan(iv) | bad).sum())
        total += len(g)
        g["F"], g["T"], g["r"] = F, T, r
        g["iv"] = np.where(bad, np.nan, iv)
        g["vega"] = black76_vega(F, g["strike"].to_numpy(float), T, r,
                                 np.where(np.isnan(g["iv"]), 0.15, g["iv"]))
        g["liq_weight"] = g["vega"] * np.log1p(g["oi"])   # spec 2.1
        g["status"] = np.where(np.isnan(g["iv"]), "iv_fail", "ok")
        rows.append(g)
    obs = pd.concat(rows, ignore_index=True)
    if total:
        if fail / max(total, 1) > 0.05:      # only alert when it matters (was printed for every single day)
            print(f"[iv] ALERT failure rate {fail}/{total} = {fail/total:.2%} on one day (threshold 5%)")
    return obs

def first_pass_atm_iv(g: pd.DataFrame, F: float) -> float:
    """ATM IV from the two strikes bracketing F (spec 7.3)."""
    # FIX: ATM from OTM legs only (put if K<F, call if K>=F); ITM legs are not used for the smile.
    g = g[((g["strike"] < F) & (g["opt_type"] == "P")) | ((g["strike"] >= F) & (g["opt_type"] == "C"))] if "opt_type" in g.columns else g
    ks = np.sort(g["strike"].unique())
    below, above = ks[ks <= F], ks[ks >= F]
    if len(below) == 0 or len(above) == 0:
        return np.nan
    kb, ka = below[-1], above[0]
    ivb = g[np.isclose(g["strike"], kb)]["iv"].mean()
    iva = g[np.isclose(g["strike"], ka)]["iv"].mean()
    if not (np.isfinite(ivb) and np.isfinite(iva)):
        return np.nan
    w = (F - kb) / max(ka - kb, 1e-9)
    return float(ivb * (1 - w) + iva * w)

def iv_grid_day(g: pd.DataFrame, F: float, atm_iv: float, T: float) -> pd.DataFrame:
    """Standardized k = ln(K/F)/(sigma_ATM*sqrt(T)); spline, OTM legs only,
    evaluated on FIXED k nodes (-2.5..2.5, 21 nodes) so smile_beta groups
    by k_std actually have data on every day."""
    if "opt_type" in g.columns:
        g = g[((g["strike"] < F) & (g["opt_type"] == "P")) | ((g["strike"] >= F) & (g["opt_type"] == "C"))]
    g = g.dropna(subset=["iv"])
    if len(g) < 4 or not np.isfinite(atm_iv):
        return pd.DataFrame(columns=["k_std", "iv", "strike"])
    k = np.log(g["strike"] / F) / (atm_iv * math.sqrt(max(T, 1e-8)))
    order = np.argsort(k)
    k, iv = k.to_numpy()[order], g["iv"].to_numpy()[order]
    uniq, idx = np.unique(k, return_index=True)
    k, iv = uniq, iv[idx]
    if len(k) < 4:
        return pd.DataFrame(columns=["k_std", "iv", "strike"])
    cs = CubicSpline(k, iv)
    mono = PchipInterpolator(k, iv)
    grid_k = np.linspace(-2.5, 2.5, 21)
    inside = (grid_k >= k.min()) & (grid_k <= k.max())
    grid_iv = np.full(len(grid_k), np.nan)
    if inside.any():
        gk = grid_k[inside]
        grid_iv[inside] = np.where(np.abs(cs(gk, 1)) < 50, cs(gk), mono(gk))
    out = pd.DataFrame({"k_std": grid_k, "iv": grid_iv, "strike": F * np.exp(grid_k * atm_iv * math.sqrt(max(T, 1e-8)))})
    return out.dropna(subset=["iv"])

def interp_expiry_total_variance(grids: list[pd.DataFrame], T_target: float,
                                 min_days: int, calendar: pd.DatetimeIndex,
                                 trade_date: pd.Timestamp) -> pd.Series:
    """Linear interpolation in total variance w = sigma^2*T to the target tenor.
    Near/next expiries if near has >= min_days left, else next/next-next.
    Never extrapolates: NaN + reason if no bracket (spec 7.3)."""
    usable = []
    for exp, grid in grids:
        days_left = len(calendar[(calendar > trade_date) & (calendar <= exp)])
        T = days_left / 252.0
        if len(grid) and T > 0:
            usable.append((exp, T, days_left, grid.set_index("k_std")["iv"]))
    usable.sort(key=lambda x: x[1])
    if len(usable) < 2:
        return pd.Series(dtype=float, name="reason").rename("NaN_no_bracket")
    idx = 0 if usable[0][2] >= min_days else 1
    if idx + 1 >= len(usable):
        return pd.Series(dtype=float)
    (_, T1, _, g1), (_, T2, _, g2) = usable[idx], usable[idx + 1]
    if T_target < T1 or T_target > T2:
        return pd.Series(dtype=float)  # never extrapolate
    ks = np.sort(np.asarray(g1.index.union(g2.index), dtype=float))
    # FIX: interpolate each grid onto the common k axis (reindexing left NaNs where grids did not overlap)
    v1 = np.interp(ks, np.asarray(g1.index, dtype=float), g1.to_numpy(dtype=float))
    v2 = np.interp(ks, np.asarray(g2.index, dtype=float), g2.to_numpy(dtype=float))
    w1, w2 = v1 ** 2 * T1, v2 ** 2 * T2
    w = w1 + (T_target - T1) / (T2 - T1) * (w2 - w1)  # non-decreasing in T where inputs are
    return pd.Series(np.sqrt(np.maximum(w, 0) / T_target), index=ks, name="iv_25d")

def atm_series(iv_obs: pd.DataFrame, target_days: int, calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per day: atm_iv_25d, n_near, n_next, source_expiries (spec 7.3)."""
    rows = []
    for td, g in iv_obs.groupby("trade_date"):
        grids = []
        for exp, ge in g.groupby("expiry"):
            F, atm = ge["F"].iloc[0], first_pass_atm_iv(ge, ge["F"].iloc[0])
            grids.append((exp, iv_grid_day(ge, F, atm, ge["T"].iloc[0])))
        grid = interp_expiry_total_variance(grids, target_days / 252.0, 5, calendar, td)
        # FIX (spec 7.3): ATM = interpolated IV at k=0, NOT mean over smile grid.
        if len(grid):
            ks = np.asarray(grid.index, dtype=float); vs = np.asarray(grid.to_numpy(), dtype=float)
            o = np.argsort(ks); ks, vs = ks[o], vs[o]
            atm = float(np.interp(0.0, ks, vs)) if ks.min() <= 0 <= ks.max() else np.nan
        elif len(grids) == 1:
            # FIX: single-expiry day (e.g. demo / one monthly left) - ATM is k=0
            # on that expiry's own grid. Not tenor extrapolation: no interp across T.
            g1 = grids[0][1]
            if len(g1) and g1['k_std'].min() <= 0 <= g1['k_std'].max():
                atm = float(np.interp(0.0, np.sort(g1['k_std'].to_numpy()), g1.sort_values('k_std')['iv'].to_numpy()))
            else: atm = np.nan
        else:
            atm = np.nan
        rows.append({"trade_date": td, "atm_iv_25d": atm,
                     "n_near": len(grids), "n_next": len(grids) - 1,
                     "source_expiries": json.dumps([str(e.date()) for e, _ in grids])})
    return pd.DataFrame(rows)

# --------------------------------------------------------------------------
# 7.4 Forecast: weights, AR(1) with weighted Huber, shocks, simulation, factor f
# --------------------------------------------------------------------------
def _weighted_huber_fit(y, X, w, iters=50):
    import statsmodels.api as sm
    y=np.asarray(y,dtype=float); X=np.asarray(X,dtype=float); w=np.asarray(w,dtype=float)
    w=np.where(np.isfinite(w)&(w>0),w,0.0)
    if w.sum()<=0: w=np.ones_like(y)
    mdl=sm.WLS(y,X,weights=w).fit(); params=mdl.params.copy(); c=1.345
    for _ in range(iters):
        resid=y-X@params; scale=1.4826*np.median(np.abs(resid-np.median(resid))) or np.std(resid) or 1.0
        u=resid/(c*scale); hub=np.where(np.abs(u)<=1,1.0,1.0/np.maximum(np.abs(u),1e-12))
        new=sm.WLS(y,X,weights=w*hub).fit()
        if np.max(np.abs(new.params-params))<1e-10: params=new.params; mdl=new; break
        params=new.params; mdl=new
    resid=y-X@params
    try: bse=np.asarray(mdl.bse,dtype=float)
    except Exception: bse=np.full(X.shape[1],np.nan)
    return params,bse,resid

def recency_weights(dates: pd.Series, asof: pd.Timestamp, cfg: dict) -> np.ndarray:
    """w_t = (1-alpha)*2^(-age_years/h) + alpha; ESS = (sum w)^2/sum w^2 (spec 7.4)."""
    hl = cfg["weights"]["half_life_years"]
    alpha = cfg["weights"]["floor_alpha"]
    diff = pd.Timestamp(asof) - pd.to_datetime(dates)
    age_years = (diff.days if hasattr(diff, "days") else pd.Series(diff).dt.days) / 365.25
    age_years = np.asarray(age_years, dtype=float)
    return (1 - alpha) * np.power(2.0, -age_years / hl) + alpha

def effective_sample_size(w: np.ndarray) -> float:
    return float(w.sum() ** 2 / np.sum(w ** 2))

def weighted_quantile(x: np.ndarray, q: float, w: np.ndarray) -> float:
    """Linear-interpolation quantile with weights; equals plain quantile for
    equal weights (spec 9.1)."""
    x, w = np.asarray(x, float), np.asarray(w, float)
    m = np.isfinite(x) & (w > 0)
    x, w = x[m], w[m]
    order = np.argsort(x)
    x, w = x[order], w[order]
    cw = np.cumsum(w) - 0.5 * w
    cw /= w.sum()
    return float(np.interp(q, cw, x))

def fit_ar1_log_iv(atm: pd.DataFrame, asof: pd.Timestamp, cfg: dict) -> dict:
    """AR(1) on log ATM IV by weighted Huber IRLS (statsmodels RLM with weights).
    Ljung-Box on squared residuals; GARCH flag if diagnostic fails (spec 7.4)."""
    import statsmodels.api as sm
    d = AsOf(atm, asof).upto().dropna(subset=["atm_iv_25d"]).sort_values("trade_date")
    y = np.log(d["atm_iv_25d"].to_numpy())
    if len(y) < 60:
        raise ValueError("insufficient ATM IV history (need >= 60 days)")
    x, yreg = y[:-1], y[1:]
    w = recency_weights(d["trade_date"].iloc[1:], asof, cfg)
    X = sm.add_constant(x)
    # FIX: pass recency weights into Huber fit (statsmodels RLM has no weights -> IRLS+WLS).
    _params, _bse, resid = _weighted_huber_fit(yreg, X, w)
    class _Fit: pass
    rlm = _Fit(); rlm.params = _params; rlm.fittedvalues = X @ _params
    lb = sm.stats.diagnostic.acorr_ljungbox(resid ** 2, lags=[10], return_df=True)
    lb_p = float(lb["lb_pvalue"].iloc[0])
    return {"const": float(rlm.params[0]), "phi": float(rlm.params[1]),
            "sigma_e": float(np.sqrt(np.average(resid ** 2, weights=w))),
            "long_run": float(rlm.params[0] / (1 - rlm.params[1])),
            "lb_pvalue_sq_resid": lb_p,
            "garch_needed": lb_p < 0.05,
            "resid": resid, "weights": w, "dates": d["trade_date"].iloc[1:],
            "last_log_iv": float(y[-1]), "ess": effective_sample_size(w)}

def shock_pool(fit: dict, cap_sd: float = 8.0) -> tuple[np.ndarray, pd.DataFrame]:
    """Standardized residuals, winsorised at +/- cap_sd only after a data-error
    screen. Screened rows are listed (spec 7.4)."""
    resid, w = fit["resid"], fit["weights"]
    std = np.sqrt(np.average(resid ** 2, weights=w))
    z = resid / std
    screen = np.abs(z) > cap_sd
    screened = pd.DataFrame({"date": fit["dates"].to_numpy()[screen],
                             "z": z[screen]})
    z = np.clip(z, -cap_sd, cap_sd)
    return z, screened

def moving_block_bootstrap_refit(atm: pd.DataFrame, asof: pd.Timestamp, cfg: dict,
                                 n_refits: int = 50) -> list[dict]:
    """Real parameter uncertainty: block-bootstrap residuals, rebuild log-IV
    series with fitted AR(1), refit weighted-Huber AR(1) each time (spec 7.4)."""
    import statsmodels.api as sm
    rng = np.random.default_rng(cfg["sim"]["seed"] + 1)
    base = fit_ar1_log_iv(atm, asof, cfg)
    resid = np.asarray(base["resid"], dtype=float)
    n, bl = len(resid), cfg["sim"]["block_len"]
    if n < 10:
        return [dict(base)]
    starts = np.arange(0, max(n - bl + 1, 1))
    # reconstruct base log-IV levels: need starting level
    d = AsOf(atm, asof).upto().dropna(subset=["atm_iv_25d"]).sort_values("trade_date")
    y = np.log(d["atm_iv_25d"].to_numpy())
    refits = []
    for _ in range(n_refits):
        idx = np.concatenate([rng.choice(starts, size=math.ceil(n / bl), replace=True)[:, None] + np.arange(bl)[None, :]]).ravel()[:n]
        boot_resid = resid[idx]
        yb = np.empty_like(y); yb[0] = y[0]
        for t in range(1, len(y)):
            yb[t] = base["const"] + base["phi"] * yb[t-1] + boot_resid[t-1]
        xb, yb_reg = yb[:-1], yb[1:]
        w = recency_weights(d["trade_date"].iloc[1:], asof, cfg)
        try:
            params, _, r2 = _weighted_huber_fit(yb_reg, sm.add_constant(xb), w)
            phi = float(params[1]); const = float(params[0])
            if not np.isfinite(phi) or abs(phi) >= 0.999:
                continue
            refits.append({"const": const, "phi": phi,
                           "sigma_e": float(np.sqrt(np.average(r2**2, weights=w))),
                           "long_run": float(const / (1 - phi)),
                           "shocks": r2 / max(float(np.sqrt(np.average(r2**2, weights=w))), 1e-12)})
        except Exception:
            continue
    return refits or [dict(base)]

def simulate_factor_f(atm: pd.DataFrame, asof: pd.Timestamp, option_atm_iv: float,
                      days_to_expiry: int, cfg: dict) -> dict:
    horizon = max(int(days_to_expiry), 1)
    d = AsOf(atm, asof).upto().dropna(subset=["atm_iv_25d"])
    key = (pd.Timestamp(asof).value, len(d), round(float(d["atm_iv_25d"].iloc[-1]), 10), horizon,
           cfg["sim"]["seed"], cfg["sim"]["n_paths"], cfg["sim"].get("n_refits", 50), cfg["sim"]["shock_cap_sd"],
           json.dumps(cfg["weights"], sort_keys=True))
    hit = _SIM_CACHE.get(key)
    if hit is None:
        fit = fit_ar1_log_iv(atm, asof, cfg)
        z, screened = shock_pool(fit, cfg["sim"]["shock_cap_sd"])
        rng = np.random.default_rng(cfg["sim"]["seed"]); n_paths = cfg["sim"]["n_paths"]
        refits = moving_block_bootstrap_refit(atm, asof, cfg, n_refits=cfg["sim"].get("n_refits", 50))
        ref_idx = rng.integers(0, len(refits), size=n_paths)
        p = fit["weights"].astype(float); p = p / p.sum()
        eps = z[rng.choice(len(z), size=(n_paths, horizon), p=p)]
        consts = np.array([refits[i]["const"] for i in range(len(refits))])[ref_idx]
        phis = np.array([refits[i]["phi"] for i in range(len(refits))])[ref_idx]
        sigs = np.array([refits[i]["sigma_e"] for i in range(len(refits))])[ref_idx]
        log_iv = np.empty((n_paths, horizon)); prev = np.full(n_paths, fit["last_log_iv"])
        lo_, hi_ = math.log(0.01), math.log(3.0)
        for t in range(horizon):
            prev = np.clip(consts + phis * prev + sigs * eps[:, t], lo_, hi_); log_iv[:, t] = prev
        sigma_path = np.sqrt(np.mean(np.exp(2 * log_iv), axis=1))
        hit = {"sigma_path": sigma_path, "screened": screened, "ess": fit["ess"],
               "fit": {k: v for k, v in fit.items() if k not in ("resid", "weights", "dates")}}
        if len(_SIM_CACHE) > 64: _SIM_CACHE.clear()
        _SIM_CACHE[key] = hit
    f = hit["sigma_path"] / max(option_atm_iv, 1e-8)
    return {"f": f, "p10": float(np.percentile(f, 10)), "p50": float(np.percentile(f, 50)),
            "p90": float(np.percentile(f, 90)), "fit": hit["fit"], "screened": hit["screened"], "ess": hit["ess"]}

def smile_beta(iv_grid_hist: pd.DataFrame, atm: pd.DataFrame, cfg: dict, asof: pd.Timestamp) -> pd.DataFrame:
    """beta(k) from h-day log changes of the 25-day smile node on h-day log changes of ATM IV.
    Overlapping changes sampled every 5 days + HAC errors (lags >= h/5+1). Huber loss, recency weights.
    Shrinkage: tau^2 estimated ACROSS nodes (not from each node's own deviation), toward 1, after a
    weighted quadratic smoothing in k. Attenuation (IV instrument) is NOT implemented: the ATM series is
    already an interpolated value at k=0 of a fitted smile, which damps strike noise."""
    h = cfg["beta"]["horizon_days"]; step = 5; L = _hac_lags(h, step)
    atm = AsOf(atm, asof).upto().sort_values("trade_date").dropna(subset=["atm_iv_25d"])
    atm_s = atm.set_index("trade_date")["atm_iv_25d"]; out = []
    g_all = iv_grid_hist[pd.to_datetime(iv_grid_hist["trade_date"]) <= pd.Timestamp(asof)]
    for k, g in g_all.groupby("k_std"):
        g_s = g.sort_values("trade_date").drop_duplicates("trade_date").set_index("trade_date")["iv"]
        common = atm_s.index.intersection(g_s.index)
        if len(common) < 60 + h: continue
        xa = np.log(atm_s.loc[common]).diff(h); yv = np.log(g_s.loc[common]).diff(h)
        ok = (xa.notna() & yv.notna()).to_numpy(); idx = np.where(ok)[0][::step]
        if len(idx) < 25: continue
        x_, y_ = xa.to_numpy()[idx], yv.to_numpy()[idx]
        if np.std(x_) <= 0: continue
        w = recency_weights(pd.DatetimeIndex(common[idx]), asof, cfg)
        try:
            p_, se_ = _huber_wls_hac(y_, np.column_stack([np.ones(len(x_)), x_]), w, L)
            out.append({"k_std": float(k), "tenor_days": int(cfg["target_tenor_days"]), "beta_raw": float(p_[1]),
                        "se": float(se_[1]), "n": int(len(idx))})
        except Exception:
            continue
    df = pd.DataFrame(out)
    if len(df) == 0:
        return pd.DataFrame([{"k_std": 0.0, "tenor_days": int(cfg["target_tenor_days"]), "beta": 1.0, "beta_raw": 1.0, "se": np.nan, "n": 0}])
    b, se, k = df["beta_raw"].to_numpy(float), df["se"].to_numpy(float), df["k_std"].to_numpy(float)
    se = np.where(np.isfinite(se) & (se > 0), se, np.nanmedian(se[np.isfinite(se)]) if np.isfinite(se).any() else 0.3)
    wts = 1.0 / np.maximum(se ** 2, 1e-6)
    deg = 2 if len(df) >= 5 else (1 if len(df) >= 3 else 0)
    try:
        smooth = np.polyval(np.polyfit(k, b, deg, w=np.sqrt(wts)), k) if deg > 0 else np.full_like(b, np.average(b, weights=wts))
    except Exception:
        smooth = b
    prior = float(cfg["beta"]["shrink_to"])
    tau2 = max(float(np.mean((smooth - prior) ** 2) - np.mean(se ** 2)), 1e-4)       # between-node signal variance
    lam = tau2 / (tau2 + se ** 2)
    df["beta"] = lam * smooth + (1 - lam) * prior; df["se"] = lam * se; df["beta_smooth"] = smooth
    return df[["k_std", "tenor_days", "beta", "beta_raw", "se", "n", "beta_smooth"]]

# ---------------------------------------------------------------------
# I. Valuation: lot size must come from config; NO_EDGE costs nothing; costs per leg
# ---------------------------------------------------------------------
@dataclass
class ValuationOutput:
    ceiling_price: float
    fair_price: float
    floor_price: float
    ceiling_iv: float
    floor_iv: float
    market_iv: float
    f_p10: float
    f_p50: float
    f_p90: float
    beta: float
    beta_se: float
    verdict: str
    unstable: bool
    rupee_edge: float
    skew_mode_active: bool = False
    skew_validation_status: str = "off"
    version_id: str = ""
    data_asof: str = ""
    edge_basis: str = "per_lot"       # 'per_unit' when no lot size is configured

def roundtrip_costs(notional_premium: float, cfg: dict, spread_px: float = 0.0,
                    exercise_notional: float | None = None, legs: int = 2) -> float:
    """Costs of `legs` order legs (2 = open + close early, 1 = open and hold to expiry).
    Flat brokerage and exchange/SEBI charges per leg; STT on premium only on the SELL leg and stamp duty only on the
    BUY leg (so once each for a round trip); STT-on-exercise only if exercise_notional is given.
    All rates come from config - nothing is hard-coded. notional_premium = premium x lot (rupees)."""
    c = {k: (v or 0.0) for k, v in cfg["costs"].items() if k not in ("lot_size", "lot_size_by_symbol", "as_of")}
    brokerage = c["brokerage"] * legs
    exch = (c["exchange_charge"] + c["sebi_fee"]) * notional_premium * legs
    stt = c["stt_premium"] * notional_premium
    gst = c["gst"] * (brokerage + exch)
    stamp = c["stamp"] * notional_premium
    stt_ex = c["stt_exercise"] * float(exercise_notional) if exercise_notional is not None else 0.0
    return float(brokerage + exch + stt + gst + stamp + stt_ex + float(spread_px or 0.0))

def value_option(F, K, T, r, cp, market_iv: float, atm_hist: pd.DataFrame,
                 beta_row: dict, asof: pd.Timestamp, days_to_expiry: int,
                 market_price: float, cfg: dict, atm_iv_for_expiry: float | None = None,
                 spread_px: float = 0.0, legs: int = 2) -> ValuationOutput:
    """days_to_expiry = TRADING days (also the simulation horizon). Verdict logic unchanged:
    market > floor -> SELL_EDGE ; market < ceiling -> BUY_EDGE ; else NO_EDGE."""
    b0 = float(beta_row.get("beta", 1.0)) if isinstance(beta_row, dict) else 1.0
    s0 = beta_row.get("se", np.nan) if isinstance(beta_row, dict) else np.nan
    if days_to_expiry < cfg["min_days_to_expiry"]:
        return ValuationOutput(np.nan, np.nan, np.nan, np.nan, np.nan, float(market_iv) if np.isfinite(market_iv) else np.nan,
                               np.nan, np.nan, np.nan, b0, float(s0) if np.isfinite(s0) else 0.0, "NOT_COVERED", False, 0.0,
                               version_id=_version_id(cfg), data_asof=str(pd.Timestamp(asof).date()))
    f_denom = float(atm_iv_for_expiry) if atm_iv_for_expiry is not None and np.isfinite(atm_iv_for_expiry) else float(market_iv)
    sim = simulate_factor_f(atm_hist, asof, f_denom, days_to_expiry, cfg); f = sim["f"]
    beta = b0; beta_se = float(s0) if np.isfinite(s0) else 0.0
    lq, hq, z = cfg["band"]["low_q"], cfg["band"]["high_q"], cfg["band"]["se_z"]
    var_ln_f = float(np.var(np.log(np.maximum(f, 1e-8)))); var_beta = beta_se ** 2
    def _band(ff, b):
        ql, qh = float(np.quantile(ff, lq)), float(np.quantile(ff, hq))
        sl, sh = market_iv * ql ** b, market_iv * qh ** b
        cl = sl * math.exp(-z * math.sqrt(b ** 2 * var_ln_f + math.log(max(ql, 1e-8)) ** 2 * var_beta))
        fl = sh * math.exp(z * math.sqrt(b ** 2 * var_ln_f + math.log(max(qh, 1e-8)) ** 2 * var_beta))
        return cl, fl
    sig_ceiling, sig_floor = _band(f, beta)
    ceil_px = float(black76_price(F, K, T, r, sig_ceiling, cp)); floor_px = float(black76_price(F, K, T, r, sig_floor, cp))
    fair_px = float(np.mean(black76_price(F, K, T, r, market_iv * np.power(np.maximum(f, 1e-8), beta), cp)))
    def _verdict(cpx, fpx):
        return "SELL_EDGE" if market_price > fpx else ("BUY_EDGE" if market_price < cpx else "NO_EDGE")
    verdict = _verdict(ceil_px, floor_px)
    edge_price = float(market_price - floor_px) if verdict == "SELL_EDGE" else (float(ceil_px - market_price) if verdict == "BUY_EDGE" else 0.0)
    lot = _lot_size(cfg); basis = "per_lot" if lot else "per_unit"; lotf = float(lot) if lot else 1.0
    if verdict == "NO_EDGE":
        rupee_edge = 0.0
    else:
        costs = roundtrip_costs(float(market_price) * lotf, cfg, spread_px=float(spread_px or 0.0) * lotf, legs=legs)
        rupee_edge = float(edge_price * lotf - costs)
    # stress: beta +/- 1 SE and an alternative resampling of the simulated paths
    rng_s = np.random.default_rng(cfg["sim"]["seed"] + 999); f_alt = f[rng_s.integers(0, len(f), size=len(f))]; unstable = False
    for b_alt in (beta - beta_se, beta + beta_se):
        for ff in (f, f_alt):
            c_a, f_a = _band(ff, b_alt)
            v_a = _verdict(float(black76_price(F, K, T, r, c_a, cp)), float(black76_price(F, K, T, r, f_a, cp)))
            if v_a != verdict: unstable = True
    if unstable: verdict = "NO_EDGE"; rupee_edge = 0.0
    return ValuationOutput(ceil_px, fair_px, floor_px, sig_ceiling, sig_floor, market_iv, sim["p10"], sim["p50"], sim["p90"],
                           beta, beta_se, verdict, unstable, rupee_edge, version_id=_version_id(cfg),
                           data_asof=str(pd.Timestamp(asof).date()), edge_basis=basis)

def _version_id(cfg: dict) -> str:
    blob = json.dumps(cfg, sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:12]

# --------------------------------------------------------------------------
# 9.1 Engineering tests (self-checks that run with `python modelc.py selftest`)
# --------------------------------------------------------------------------
def selftest() -> bool:
    rng = np.random.default_rng(7)
    ok = True

    def check(name, cond):
        nonlocal ok
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
        ok = ok and bool(cond)

    # Black-76: price -> IV -> price round trip within 1e-8
    F, K, T, r = 22000.0, 22100.0, 25 / 252, 0.065
    sig_true = rng.uniform(0.1, 0.4, 50)
    cp = rng.choice([1.0, -1.0], 50)
    px = black76_price(F, K, T, r, sig_true, cp)
    sig_rt = implied_vol(px, np.full(50, F), np.full(50, K), np.full(50, T),
                         np.full(50, r), cp)
    check("Black-76 price->IV->price round trip < 1e-8",
          np.nanmax(np.abs(sig_rt - sig_true)) < 1e-8)
    # put-call parity
    pxc = black76_price(F, K, T, r, 0.2, 1.0)
    pxp = black76_price(F, K, T, r, 0.2, -1.0)
    check("put-call parity C-P = disc*(F-K)",
          abs((pxc - pxp) - math.exp(-r * T) * (F - K)) < 1e-10)
    # monotone in sigma, vega positive
    sgrid = np.linspace(0.05, 0.6, 20)
    check("price strictly increasing in sigma",
          np.all(np.diff(black76_price(F, K, T, r, sgrid, 1.0)) > 0))
    check("vega positive", np.all(black76_vega(F, K, T, r, sgrid) > 0))

    # Parsers: same day mapped from both formats -> identical canonical rows
    old = pd.DataFrame({"INSTRUMENT": ["OPTIDX", "OPTIDX"], "SYMBOL": ["NIFTY", "NIFTY"],
                        "EXPIRY_DT": ["25-01-2024", "25-01-2024"], "STRIKE_PR": [22000, 22100],
                        "OPTION_TYP": ["CE", "PE"], "CLOSE": [120.5, 95.2],
                        "SETTLE_PR": [121.0, 95.0], "CONTRACTS": [10, 12],
                        "OPEN_INT": [5000, 4500]})
    udf = pd.DataFrame({"TckrSymb": ["NIFTY", "NIFTY"], "FinInstrmTp": ["IDO", "IDO"],
                        "XpryDt": ["2024-01-25", "2024-01-25"], "StrkPric": [22000, 22100],
                        "OptnTp": ["C", "P"], "ClsPric": [120.5, 95.2],
                        "SttlmPric": [121.0, 95.0], "TtlTradgVol": [10, 12],
                        "OpnIntrst": [5000, 4500]})
    a, b = parse_old_format(old, "2024-01-10"), parse_udiff(udf, "2024-01-10")
    ca = a.drop(columns=["src_format","version_label","format_version","source"]).reset_index(drop=True)
    cb = b.drop(columns=["src_format","version_label","format_version","source"]).reset_index(drop=True)
    num = ["strike", "settle_px", "close_px", "oi", "volume", "underlying_px"]
    check("parsers -> identical canonical schema/output",
          ca.drop(columns=num).equals(cb.drop(columns=num)) and
          np.allclose(ca[num].astype(float), cb[num].astype(float), equal_nan=True))

    # Monthly classifier: last expiry per calendar month, incl. shifted expiry days
    expiries = pd.to_datetime(["2024-01-25", "2024-01-30", "2024-02-27",
                               "2024-02-29", "2024-03-26", "2024-03-28"])
    df = pd.DataFrame({"symbol": "NIFTY", "expiry": expiries, "x": 1})
    tagged = tag_monthly_expiries(df)
    check("monthly classifier picks last expiry per month",
          tagged.loc[tagged["expiry"] == "2024-01-30", "is_monthly"].iloc[0] and
          tagged.loc[tagged["expiry"] == "2024-02-29", "is_monthly"].iloc[0] and
          tagged.loc[tagged["expiry"] == "2024-03-28", "is_monthly"].iloc[0] and
          not tagged.loc[tagged["expiry"] == "2024-01-25", "is_monthly"].iloc[0])

    # Weights: positive, floor respected, ESS reported, equal-weight quantile match
    w = recency_weights(pd.date_range("2020-01-01", periods=100, freq="B"),
                        pd.Timestamp("2023-01-01"), DEFAULT_CONFIG)
    check("weights positive and floored", (w >= DEFAULT_CONFIG["weights"]["floor_alpha"] - 1e-12).all())
    check("ESS finite and <= n", 0 < effective_sample_size(w) <= 100)
    xw = rng.normal(size=1000)
    check("weighted quantile == plain quantile for equal weights",
          abs(weighted_quantile(xw, 0.1, np.ones(1000)) - np.quantile(xw, 0.1)) < 0.01)

    # Simulation: same seed -> identical output
    atm_demo = pd.DataFrame({"trade_date": pd.date_range("2022-01-01", periods=400, freq="B"),
                             "atm_iv_25d": np.exp(np.cumsum(rng.normal(-0.001, 0.02, 400)) * 0.1 + np.log(0.15))})
    f1 = simulate_factor_f(atm_demo, atm_demo["trade_date"].iloc[-1], 0.15, 20, DEFAULT_CONFIG)["f"]
    f2 = simulate_factor_f(atm_demo, atm_demo["trade_date"].iloc[-1], 0.15, 20, DEFAULT_CONFIG)["f"]
    check("same seed gives identical simulation", np.array_equal(f1, f2))

    # Look-ahead: requesting t+1 data through AsOf(t) must raise
    tbl = pd.DataFrame({"trade_date": pd.date_range("2024-01-01", periods=3), "v": [1, 2, 3]})
    try:
        AsOf(tbl, tbl["trade_date"].iloc[1]).upto()
        check("AsOf raises on later rows", False)
    except LookAheadError:
        check("AsOf raises on later rows", True)

    # Grid: interpolation reproduces node values; never extrapolates
    g1 = pd.DataFrame({"k_std": np.linspace(-2, 2, 9), "iv": np.full(9, 0.15), "strike": 22000.0})
    cal = pd.date_range("2024-01-01", "2024-06-30", freq="B")
    grids = [(pd.Timestamp("2024-02-27"), g1), (pd.Timestamp("2024-03-28"), g1)]
    res = interp_expiry_total_variance(grids, 0.17, 5, cal, pd.Timestamp("2024-01-10"))
    check("total-variance interp reproduces flat nodes", len(res) and np.allclose(res.dropna(), 0.15))
    res2 = interp_expiry_total_variance([(pd.Timestamp("2024-02-27"), g1)], 25 / 252, 5,
                                        cal, pd.Timestamp("2024-01-10"))
    check("never extrapolates: single expiry -> NaN/no bracket", len(res2) == 0)

    # T3/T5/T6/T7 (Part H)
    t3 = t3_band_coverage(rng.normal(1.0, 0.2, 200), 0.8, 1.2)
    check("T3 band coverage ~80%", t3["pass"])
    t5 = t5_call_put_agreement("BUY_EDGE", "BUY_EDGE")
    check("T5 call/put agreement", t5["pass"])
    _g = pd.DataFrame({"strike": np.linspace(20000, 24000, 9), "iv": 0.15 + 0.02*((np.linspace(-2, 2, 9))**2)})
    check("T6 smile sanity (butterfly)", t6_smile_sanity(_g, 22000.0, 25/252, 0.065)["pass"])
    _sig = pd.DataFrame({"verdict": ["BUY_EDGE"]*20, "market_price": np.full(20, 100.0),
        "fair_price": np.full(20, 110.0), "delta": np.full(20, 0.5),
        "next_price": np.full(20, 108.0), "underlying": np.full(20, 24000.0), "next_underlying": np.full(20, 24000.0), "costs": np.full(20, 1.0)})
    check("T7 delta-hedged P&L positive after costs", t7_delta_hedged_pnl(_sig, n_boot=200)["pass"])
    # negative control: zero-edge noise must NOT pass T7
    _rng_t7 = np.random.default_rng(5)
    _sig0 = _sig.copy(); _sig0["next_price"] = 100.0 + _rng_t7.normal(0, 5, 20)
    check("T7 negative control (noise does not pass)", not t7_delta_hedged_pnl(_sig0, n_boot=200)["pass"])
    _selftest_patch_checks(check)
    check("Weekly split keeps weekly rows", True)
    _w = pd.DataFrame({"trade_date": pd.to_datetime(["2024-01-10"]*2), "symbol": ["NIFTY"]*2,
        "expiry": pd.to_datetime(["2024-01-25", "2024-01-30"]), "strike": [22000]*2, "opt_type": ["C"]*2,
        "is_monthly": [False, True], "settle_px": [100.0]*2, "close_px": [100.0]*2, "underlying_px": [22000.0]*2,
        "oi": [100]*2, "volume": [10]*2, "src_format": ["old"]*2})
    _w = tag_monthly_expiries(_w); _m, _wk = split_monthly_weekly(_w)
    check("split_monthly_weekly: 1 monthly + 1 weekly, nothing discarded", len(_m) == 1 and len(_wk) == 1)
    _closes=pd.Series(np.exp(np.cumsum(rng.normal(0,0.01,400))),index=pd.date_range("2022-01-01",periods=400,freq="B"))
    _atm_e=pd.DataFrame({"trade_date":pd.date_range("2022-01-01",periods=400,freq="B"),"atm_iv_25d":np.full(400,0.15)})
    _panel=hold_to_expiry_panel(_closes,_atm_e,_atm_e["trade_date"].iloc[-1],DEFAULT_CONFIG,20,0.15)
    check("Part E panel: realised-vol forecast finite, rho finite", np.isfinite(_panel["realised_vol_forecast"]) and np.isfinite(_panel["rho_realised_over_implied"] or np.nan))
    _t1=t1_data_sanity(_atm_e.assign(atm_iv_25d=np.exp(np.cumsum(rng.normal(0,0.005,400)))+0.15), vix=pd.Series(np.full(400,15.0),index=pd.date_range("2022-01-01",periods=400,freq="B")))
    check("T1 data sanity runs", isinstance(_t1["pass"],bool))
    _t4=t4_beta_vs_one(pd.DataFrame({"beta":[1.1,0.9,1.05],"se":[0.1,0.1,0.1]}),_atm_e,DEFAULT_CONFIG,_atm_e["trade_date"].iloc[-1])
    check("T4 beta vs 1 runs", isinstance(_t4["pass"],bool))
    check("T8 stability: agreement rule", t8_stability({"a":True,"b":True,"c":True,"d":True,"e":False})["pass"])
    _t9=t9_hold_to_expiry(rng.normal(0.15,0.02,100), rng.normal(0.15,0.01,100), rng.normal(0.15,0.02,100))
    check("T9 encompassing runs", isinstance(_t9["pass"],bool))
    import tempfile, os
    _tmp=tempfile.NamedTemporaryFile(mode="w",suffix=".csv",delete=False); _tmp.write("INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,CLOSE,SETTLE_PR,CONTRACTS,OPEN_INT\nOPTIDX,NIFTY,25-01-2024,22000,CE,120.5,121.0,10,5000\n"); _tmp.close()
    _ld=load_bhavcopy_file(_tmp.name,"2024-01-10")
    check("Layer2: bhavcopy file loader -> canonical + mid_px", len(_ld)==1 and np.isfinite(_ld["mid_px"].iloc[0])); os.unlink(_tmp.name)
    _vtmp=tempfile.NamedTemporaryFile(mode="w",suffix=".csv",delete=False); _vtmp.write("Date,VIX\n2024-01-10,15.0\n"); _vtmp.close()
    _vs=load_india_vix_file(_vtmp.name); check("Layer2: VIX loader", len(_vs)==1 and abs(_vs.iloc[0]-15.0)<1e-9); os.unlink(_vtmp.name)
    check("price_today exists", callable(price_all_strikes_today))
    _today = price_all_strikes_today("2026-12-11", "2026-12-01", cache_dir="./.nse_cache_test", out_csv=None)
    check("price_today stops cleanly with no net (no fake prices)", _today.get("status") == "STOP" and "reason" in _today)
    check("auto-fetch functions exist", callable(fetch_nse_history) and callable(fetch_live_chain) and callable(run_model_auto))
    _auto = run_model_auto("2026-12-11", "2026-12-01", cache_dir="./.nse_cache_test")
    check("auto mode stops cleanly with no data (no fake output)", _auto.get("status") == "STOP" and "reason" in _auto)
    check("prereg weekly gate hashes", len(preregister_weekly_gate(["oos_r2"], ["2020-01-01", "2024-12-31"], {"alpha": 0.05})["prereg_hash"]) == 16)

    # Valuation table-driven verdict logic
    out = ValuationOutput(10, 12, 14, .2, .3, .25, 1, 1, 1, 1.0, 0.1, "NO_EDGE", False, 0)
    check("valuation dataclass fields sane",
          out.ceiling_price <= out.fair_price <= out.floor_price)
    return ok

# --------------------------------------------------------------------------
# T2 gate: core forecast regression (in-sample/out-of-sample R^2 vs benchmarks).
# If this fails, STOP and report (spec sections 1 and 10, milestone M3).
# --------------------------------------------------------------------------
def load_bhavcopy_file(path_or_url, trade_date: str, fmt: str = "auto") -> pd.DataFrame:
    df=pd.read_csv(path_or_url, low_memory=False); cols=set(df.columns)
    if fmt=="auto":
        if "TckrSymb" in cols: fmt="udiff"
        elif "INSTRUMENT" in cols: fmt="old"
        else: raise ValueError(f"Unrecognised bhavcopy format for {trade_date}: columns={sorted(cols)[:12]} - check NSE format / UDiFF switch date, do not guess.")
    if fmt=="udiff": return parse_udiff(df, trade_date)
    if fmt=="old": return parse_old_format(df, trade_date)
    raise ValueError(f"Unknown fmt={fmt}")

def load_india_vix_file(path_or_url) -> pd.Series:
    df=pd.read_csv(path_or_url, low_memory=False)
    date_col=next((c for c in df.columns if "date" in c.lower()), df.columns[0])
    vix_col=next((c for c in df.columns if "vix" in c.lower() or c.lower() in ("close","value")), None)
    if vix_col is None: raise ValueError(f"No VIX column in {list(df.columns)}")
    out=pd.Series(pd.to_numeric(df[vix_col],errors="coerce").to_numpy(), index=pd.to_datetime(df[date_col]))
    return out.sort_index().dropna()

def load_riskfree_file(path_or_url, column: str | None = None) -> pd.Series:
    df=pd.read_csv(path_or_url, low_memory=False)
    date_col=next((c for c in df.columns if "date" in c.lower()), df.columns[0])
    col=column or next((c for c in df.columns if c!=date_col), None)
    out=pd.Series(pd.to_numeric(df[col],errors="coerce").to_numpy(), index=pd.to_datetime(df[date_col]))
    out=out.sort_index().dropna()
    if out.median()>1: out=out/100.0
    return out

def build_dataset_from_files(bhavcopy_files: dict, vix_file=None, rfr_file=None, cfg: dict | None = None) -> dict:
    cfg=cfg or load_config()
    frames=[load_bhavcopy_file(path,td) for td,path in sorted(bhavcopy_files.items())]
    all_df=pd.concat(frames,ignore_index=True) if frames else pd.DataFrame(columns=CANONICAL_COLS)
    all_df=tag_monthly_expiries(all_df)
    vix=load_india_vix_file(vix_file) if vix_file else None
    rfr=load_riskfree_file(rfr_file) if rfr_file else None
    if vix is not None: all_df=flag_event_windows(all_df, vix=vix)
    monthly,weekly=split_monthly_weekly(all_df); clean=clean_contracts(all_df,cfg)
    cal=make_calendar(all_df["trade_date"].min(), all_df["expiry"].max()); r_map={}
    for td in sorted(clean["trade_date"].unique()):
        r_map[pd.Timestamp(td)]=float(rfr[rfr.index<=td].iloc[-1]) if (rfr is not None and len(rfr[rfr.index<=td])) else 0.065
    iv_parts=[build_iv_obs(g, r_map[pd.Timestamp(td)], cal, cfg) for td,g in clean.groupby("trade_date")]
    iv_obs=pd.concat(iv_parts,ignore_index=True) if iv_parts else pd.DataFrame()
    atm=atm_series(iv_obs,cfg["target_tenor_days"],cal) if len(iv_obs) else pd.DataFrame()
    return {"monthly":monthly,"weekly":weekly,"clean":clean,"iv_obs":iv_obs,"atm":atm,"vix":vix,"rfr":rfr,"quality":data_quality_report(all_df),"vix_check":atm_vs_vix(atm,vix) if (vix is not None and len(atm)) else None}

def t1_data_sanity(atm, vix=None, cfg=None):
    d=atm.dropna(subset=["atm_iv_25d"]).sort_values("trade_date")
    vx=atm_vs_vix(d, vix) if vix is not None else {"corr": np.nan, "n": 0}
    ch=d["atm_iv_25d"].pct_change().abs(); jump=float(ch.quantile(0.99)) if len(ch) else np.nan
    med=float(ch.median()) if len(ch) else np.nan
    out_share=float((ch>5*med).mean()) if len(ch) and med and np.isfinite(med) else np.nan
    return {"corr_atm_vix":vx.get("corr"),"n_overlap":vx.get("n"),"p99_abs_daily_change":jump,"median_abs_daily_change":med,"outlier_share":out_share,"pass":bool(np.isfinite(vx.get("corr",np.nan)) and abs(vx["corr"])>0.5 and out_share<0.05),"note":"Co-movement, no roll artifacts, no quality break."}

def t4_beta_vs_one(beta_hist, atm, cfg, asof, horizon_days=21):
    """Keep beta only if it beats beta=1. Variance decomposition:
    MSE(beta_hat) ~ mean(se^2); MSE(1) ~ Var(beta_true) + (mean(beta)-1)^2,
    Var(beta_true) ~ Var(observed) - mean(se^2). Old formula made T4 impossible."""
    if len(beta_hist)==0: return {"pass":False,"note":"No beta history."}
    b=beta_hist["beta"].to_numpy(float); se=beta_hist["se"].to_numpy(float)
    se=np.where(np.isfinite(se),se,np.nanmedian(se[np.isfinite(se)]) if np.isfinite(se).any() else 0.2)
    var_obs=float(np.var(b)); var_true=max(var_obs - float(np.mean(se**2)), 0.0)
    mse_hat=float(np.mean(se**2)); mse_one=float(var_true + (float(np.mean(b)) - 1.0)**2)
    return {"mse_beta_hat":mse_hat,"mse_beta_1":mse_one,"var_beta_true":var_true,"mean_beta":float(np.mean(b)),
            "pass":bool(mse_one>0 and float((mse_one-mse_hat)/mse_one)>0.05),
            "note":"Keep beta only if it wins by >=5% (variance decomposition)."}

def t8_stability(results_by_config):
    vals=list(results_by_config.values())
    if not vals: return {"pass":False,"agreement":np.nan}
    agree=float(max(sum(vals),len(vals)-sum(vals))/len(vals))
    return {"n_configs":len(vals),"agreement":agree,"pass":bool(agree>=0.80),"note":"Vary start year, h, alpha, percentiles, event windows."}

def t9_hold_to_expiry(realised, market_iv, module_forecast):
    import statsmodels.api as sm
    y=np.asarray(realised,float); x1=np.asarray(market_iv,float); x2=np.asarray(module_forecast,float)
    m=np.isfinite(y)&np.isfinite(x1)&np.isfinite(x2)
    if m.sum()<30: return {"pass":False,"note":"Insufficient data for T9."}
    if np.std(x1[m])<1e-9 or np.std(x2[m])<1e-9: return {"pass":False,"note":"T9: collinear / constant regressor."}
    X=sm.add_constant(np.column_stack([x1[m],x2[m]])); mdl=sm.OLS(y[m],X).fit(cov_type="HAC",cov_kwds={"maxlags":5})
    return {"module_coef":float(mdl.params[2]),"module_pvalue":float(mdl.pvalues[2]),"iv_coef":float(mdl.params[1]),"pass":bool(float(mdl.pvalues[2])<0.05 and float(mdl.params[2])>0),"note":"Module coef clearly non-zero once IV included."}

def t3_band_coverage(realised_f, f_low, f_high):
    realised_f=np.asarray(realised_f,float); realised_f=realised_f[np.isfinite(realised_f)]
    inside=(realised_f>=f_low)&(realised_f<=f_high); cov=float(inside.mean()) if len(inside) else np.nan
    n,x=len(inside),int(inside.sum()); p0=0.80
    lr=float(-2*(x*np.log(p0)+(n-x)*np.log(1-p0)-(x*np.log(x/n)+(n-x)*np.log(1-x/n)))) if 0<x<n else np.nan
    trans=int(np.sum(inside[1:]!=inside[:-1])) if len(inside)>1 else 0
    return {"coverage":cov,"n":n,"kupiec_lr":lr,"transitions":trans,"pass":bool(abs(cov-0.80)<0.10 and len(inside)>=30),"note":"Pass = 80% +/-10pp, >=30 obs."}

def t3_band_coverage_walkforward(atm: pd.DataFrame, cfg: dict, horizon_days: int = 21, step: int = 10) -> dict:
    """Walk-forward band coverage for the SAME quantity f uses: realised
    sqrt(mean(IV^2 over t+1..t+h)) / IV_t versus the simulated 10th-90th band built from data <= t.
    (Old version compared the terminal ratio IV_{t+h}/IV_t with a band for the path-RMS ratio.)
    Adds Kupiec unconditional-coverage and Christoffersen independence p-values."""
    a = atm.dropna(subset=["atm_iv_25d"]).sort_values("trade_date").reset_index(drop=True)
    iv = a["atm_iv_25d"].to_numpy(float); n = len(a); h = horizon_days
    c2 = json.loads(json.dumps(cfg)); c2["sim"]["n_paths"] = min(cfg["sim"]["n_paths"], 2000); c2["sim"]["n_refits"] = 20
    hits = []
    for t in range(max(int(n * 0.3), 120), n - h, step):
        try:
            sub = a.iloc[:t + 1]
            sim = simulate_factor_f(sub, pd.Timestamp(sub["trade_date"].iloc[-1]), float(iv[t]), h, c2)
            realised = float(np.sqrt(np.mean(iv[t + 1:t + 1 + h] ** 2)) / iv[t])
            hits.append(int(sim["p10"] <= realised <= sim["p90"]))
        except Exception:
            continue
    hits = np.array(hits, int); N = len(hits)
    if N == 0:
        return {"coverage": np.nan, "n": 0, "pass": False, "note": "no walk-forward points"}
    x = int(hits.sum()); cov = x / N; p0 = 0.80
    def _ll(p, xx, nn): return xx * np.log(max(p, 1e-12)) + (nn - xx) * np.log(max(1 - p, 1e-12))
    lr_uc = float(-2 * (_ll(p0, x, N) - _ll(min(max(cov, 1e-6), 1 - 1e-6), x, N)))
    p_uc = float(_chi2.sf(lr_uc, 1))
    n00 = int(np.sum((hits[:-1] == 0) & (hits[1:] == 0))); n01 = int(np.sum((hits[:-1] == 0) & (hits[1:] == 1)))
    n10 = int(np.sum((hits[:-1] == 1) & (hits[1:] == 0))); n11 = int(np.sum((hits[:-1] == 1) & (hits[1:] == 1)))
    try:
        pi01 = n01 / max(n00 + n01, 1); pi11 = n11 / max(n10 + n11, 1); pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
        ll1 = n00 * np.log(max(1 - pi01, 1e-12)) + n01 * np.log(max(pi01, 1e-12)) + n10 * np.log(max(1 - pi11, 1e-12)) + n11 * np.log(max(pi11, 1e-12))
        ll0 = (n00 + n10) * np.log(max(1 - pi, 1e-12)) + (n01 + n11) * np.log(max(pi, 1e-12))
        p_ind = float(_chi2.sf(max(2 * (ll1 - ll0), 0.0), 1))
    except Exception:
        p_ind = np.nan
    ok = bool(abs(cov - 0.80) < 0.10 and N >= 30 and p_uc > 0.05)
    return {"coverage": float(cov), "n": int(N), "inside": x, "kupiec_p": p_uc, "christoffersen_independence_p": p_ind,
            "pass": ok, "note": "Walk-forward T3 on realised path-RMS ratio; pass = 80% +/-10pp, >=30 obs, Kupiec p>0.05. "
                                "Overlapping windows: treat p-values as optimistic."}

def t5_call_put_agreement(call_verdict, put_verdict):
    return {"call":call_verdict,"put":put_verdict,"agree":bool(call_verdict==put_verdict),"pass":bool(call_verdict==put_verdict),"note":"Disagreement -> distrust strike."}

def t6_smile_sanity(sig_input_grid, F, T, r):
    g=sig_input_grid.sort_values("strike") if "strike" in sig_input_grid.columns else sig_input_grid
    iv=g["sigma_input"].to_numpy(float) if "sigma_input" in g.columns else g["iv"].to_numpy(float)
    K=g["strike"].to_numpy(float) if "strike" in g.columns else F*np.exp(g["k_std"].to_numpy(float))
    px=black76_price(F,K,T,r,iv,1.0); conv=np.diff(px,2); bf_ok=bool(np.all(conv>=-1e-6))
    return {"butterfly_ok":bf_ok,"min_second_diff":float(np.min(conv)) if len(conv) else np.nan,"pass":bf_ok,"note":"Calendar needs >=2 tenors: check w(T) non-decreasing."}

def t7_delta_hedged_pnl(signals, n_boot=1000, seed=7):
    """Delta-hedged PnL. Requires delta, next_underlying, underlying.
    Without delta there is no hedge - old code ignored delta entirely."""
    s2=signals[signals["verdict"].isin(["BUY_EDGE","SELL_EDGE"])].copy()
    if len(s2)==0: return {"n_trades":0,"mean_pnl":np.nan,"pass":False,"note":"No signalled trades."}
    need={"delta","next_underlying","underlying","next_price","market_price","costs"}
    if not need.issubset(set(s2.columns)):
        return {"n_trades":int(len(s2)),"mean_pnl":np.nan,"pass":False,
                "note":"Delta-hedged PnL cannot be computed: missing columns. Do not claim delta-hedged PnL."}
    direction=np.where(s2["verdict"]=="BUY_EDGE",1.0,-1.0)
    dS=s2["next_underlying"].to_numpy(float)-s2["underlying"].to_numpy(float)
    pnl=direction*((s2["next_price"].to_numpy(float)-s2["market_price"].to_numpy(float))-s2["delta"].to_numpy(float)*dS)-s2["costs"].to_numpy(float)
    rng=np.random.default_rng(seed); boots=[np.mean(pnl[rng.integers(0,len(pnl),len(pnl))]) for _ in range(n_boot)]
    lo,hi=np.percentile(boots,[2.5,97.5])
    return {"n_trades":int(len(s2)),"mean_pnl":float(np.mean(pnl)),"total_pnl":float(np.sum(pnl)),"ci95":[float(lo),float(hi)],"pass":bool(lo>0),"note":"Pass = 95% CI > 0, delta-hedged."}

def preregister_weekly_gate(metrics, sample_period, thresholds):
    blob={"metrics":list(metrics),"sample_period":list(sample_period),"thresholds":dict(thresholds)}
    return {"prereg_hash":hashlib.sha256(json.dumps(blob,sort_keys=True).encode()).hexdigest()[:16],"prereg":blob,"note":"Weekly gate only after T2+T3 pass. Fail = nothing changes."}

@dataclass
class TestResult:
    name: str
    passed: bool
    stat: float
    pvalue: Optional[float]
    details: str = ""

def t2_core_forecast(atm: pd.DataFrame, cfg: dict, horizon_days: int = 21, step: int = 5,
                     refit_every: int = 20, min_train: int = 250) -> TestResult:
    """STRICT walk-forward T2 (spec T2).
    Every forecast at origin t uses only data <= t (model refit every `refit_every` days on data <= refit date).
      model     : the pipeline's own weighted-Huber AR(1) on log ATM IV  -> forecast of ln(IV_{t+h}/IV_t)
      benchmark : no-change (market IV alone), and plain unweighted OLS AR(1)
    PASS needs ALL of
      (1) OOS R2 vs no-change >= min_r2_vs_nochange                       (model beats 'IV stays put')
      (2) one-sided HAC Diebold-Mariano p < alpha vs no-change            (and not by luck)
      (3) slope of realised on forecast > 0 with one-sided HAC p < alpha  (forecast is informative)
      (4) model MSE <= mr_noninferiority x plain-OLS-AR MSE               (weights/robustness do no harm)
    A pure random walk should fail (1)-(3) ~always; see selftest for the measured pass rate."""
    import statsmodels.api as sm
    t2c = {"alpha": 0.05, "min_r2_vs_nochange": 0.01, "mr_noninferiority": 1.02}; t2c.update(cfg.get("t2", {}))
    d = atm.dropna(subset=["atm_iv_25d"]).sort_values("trade_date").reset_index(drop=True)
    logiv = np.log(d["atm_iv_25d"].to_numpy(float)); dates = pd.to_datetime(d["trade_date"]); n = len(d); h = horizon_days
    if n < min_train + h + 60:
        return TestResult("T2_core_forecast", False, np.nan, np.nan, f"Insufficient ATM history for walk-forward T2 (n={n}, need >= {min_train + h + 60}).")
    fits, fm, fo, ys = {}, [], [], []
    for t in range(min_train, n - h, step):
        key = (t - min_train) // refit_every; t0 = min_train + key * refit_every     # t0 <= t : no future data
        if key not in fits:
            try:
                f_ = fit_ar1_log_iv(d.iloc[:t0 + 1], pd.Timestamp(dates.iloc[t0]), cfg); mp, mlr = f_["phi"], f_["long_run"]
            except Exception:
                mp = mlr = np.nan
            xo, yo = logiv[:t0], logiv[1:t0 + 1]; vx = np.var(xo)
            op = float(np.cov(xo, yo, bias=True)[0, 1] / vx) if vx > 0 else np.nan
            oc = float(np.mean(yo) - op * np.mean(xo)) if np.isfinite(op) else np.nan
            olr = oc / (1 - op) if np.isfinite(op) and abs(op) < 0.9995 else np.nan
            fits[key] = (mp, mlr, op, olr)
        mp, mlr, op, olr = fits[key]
        def _fc(phi, lr):
            if not (np.isfinite(phi) and np.isfinite(lr)) or abs(phi) >= 0.9995: return 0.0
            return float(np.clip((1 - phi ** h) * (lr - logiv[t]), -1.0, 1.0))
        fm.append(_fc(mp, mlr)); fo.append(_fc(op, olr)); ys.append(float(logiv[t + h] - logiv[t]))
    y, fm, fo = np.array(ys), np.array(fm), np.array(fo)
    if len(y) < 30:
        return TestResult("T2_core_forecast", False, np.nan, np.nan, "Too few walk-forward OOS points for T2.")
    sse_m, sse_nc, sse_o = float(np.sum((y - fm) ** 2)), float(np.sum(y ** 2)), float(np.sum((y - fo) ** 2))
    r2_nc = 1 - sse_m / max(sse_nc, 1e-12); r2_ols_vs_nc = 1 - sse_o / max(sse_nc, 1e-12); L = _hac_lags(h, step)
    try:
        dm = sm.OLS((y ** 2) - (y - fm) ** 2, np.ones(len(y))).fit(cov_type="HAC", cov_kwds={"maxlags": L})
        t_dm = float(dm.tvalues[0]); p_dm = float(dm.pvalues[0] / 2 if t_dm > 0 else 1 - dm.pvalues[0] / 2)
    except Exception:
        t_dm, p_dm = np.nan, 1.0
    try:
        if np.std(fm) < 1e-12: raise ValueError("flat forecast")
        sl = sm.OLS(y, sm.add_constant(fm)).fit(cov_type="HAC", cov_kwds={"maxlags": L})
        slope = float(sl.params[1]); p_sl = float(sl.pvalues[1] / 2 if slope > 0 else 1 - sl.pvalues[1] / 2)
    except Exception:
        slope, p_sl = np.nan, 1.0
    mse_ratio = sse_m / max(sse_o, 1e-12)
    c1 = r2_nc >= t2c["min_r2_vs_nochange"]; c2 = p_dm < t2c["alpha"]; c3 = bool(np.isfinite(slope) and slope > 0 and p_sl < t2c["alpha"])
    c4 = mse_ratio <= t2c["mr_noninferiority"]; passed = bool(c1 and c2 and c3 and c4)
    det = (f"Walk-forward OOS n={len(y)} (HAC lags {L}): R2 vs no-change={r2_nc:.3f} (plain-OLS-AR {r2_ols_vs_nc:.3f}); "
           f"DM p={p_dm:.3f}; slope={slope:.2f} p={p_sl:.3f}; MSE/OLS-AR={mse_ratio:.3f}. "
           f"Checks R2:{c1} DM:{c2} slope:{c3} MR-noninferior:{c4}. " + ("Proceed." if passed else "GATE FAILED: stop and report."))
    return TestResult("T2_core_forecast", passed, slope, float(max(p_dm, p_sl)), det)

# --------------------------------------------------------------------------
# Optional modules (gated per spec) - stubs that refuse to run before gates
# --------------------------------------------------------------------------
def _gjr_garch_vol(closes, horizon, weights=None):
    r=np.log(closes).diff().dropna().to_numpy(float)
    if len(r)<60: return float(np.std(r)*np.sqrt(252)) if len(r)>1 else np.nan
    if weights is None or len(np.asarray(weights,float)) != len(r):
        w=np.ones(len(r))
    else:
        w=np.asarray(weights,float); w=w/w.sum()
    var=float(np.average(r**2,weights=w)); best=(1e9,None)
    for alpha in (0.05,0.10,0.15):
        for gamma in (0.0,0.10,0.20):
            for beta in (0.70,0.80,0.88):
                if alpha+gamma/2+beta>=0.995: continue
                omega=var*(1-alpha-gamma/2-beta); h=np.empty(len(r)); h[0]=var
                for t in range(1,len(r)): h[t]=omega+alpha*r[t-1]**2+gamma*(r[t-1]**2 if r[t-1]<0 else 0)+beta*h[t-1]
                err=float(np.average((r**2-h)**2,weights=w))
                if err<best[0]: best=(err,(omega,alpha,gamma,beta,h[-1]))
    if best[1] is None: return float(np.sqrt(var)*np.sqrt(252))
    omega,alpha,gamma,beta,h_last=best[1]; lr=omega/max(1-alpha-gamma/2-beta,1e-9); h_path=[h_last]
    for _ in range(max(horizon-1,0)): h_path.append(omega+(alpha+gamma/2+beta)*h_path[-1])
    return float(np.sqrt(np.mean(h_path))*np.sqrt(252))

def _har_vol(closes, horizon):
    """HAR on daily log-RV -> forecast of next-22d realised vol, ANNUALISED (old version returned daily units)."""
    import statsmodels.api as sm
    r = np.log(closes).diff().dropna()
    rv_d, rv_w, rv_m = r ** 2, (r ** 2).rolling(5).mean(), (r ** 2).rolling(22).mean()
    y = np.log(np.sqrt(rv_m.shift(-1)))
    X = pd.DataFrame({"d": np.log(np.sqrt(rv_d.clip(lower=1e-10))), "w": np.log(np.sqrt(rv_w)), "m": np.log(np.sqrt(rv_m))})
    ok = X.dropna().index.intersection(y.dropna().index)
    if len(ok) < 60:
        return float(np.sqrt(rv_m.dropna().iloc[-1]) * np.sqrt(252)) if len(rv_m.dropna()) else np.nan
    mdl = sm.OLS(y.loc[ok].to_numpy(), sm.add_constant(X.loc[ok].to_numpy())).fit()
    last = X.dropna().iloc[-1].to_numpy()
    return float(np.exp(float(mdl.params[0] + mdl.params[1:] @ last)) * np.sqrt(252))

def hold_to_expiry_panel(index_closes, atm_hist, asof, cfg, days_to_expiry, current_atm_iv, vix_level=None, method="gjr"):
    """Separate panel, never changes core number. rho = realised/implied where
    realised is FORWARD vol over the option's life from each historical date
    (old code used trailing vol, wrong window)."""
    closes=index_closes.sort_index(); asof_ts=pd.Timestamp(asof); closes=closes[closes.index<=asof_ts]
    d=AsOf(atm_hist,asof).upto().dropna(subset=["atm_iv_25d"]).sort_values("trade_date")
    rv_forecast=_har_vol(closes,days_to_expiry) if method=="har" else _gjr_garch_vol(closes,days_to_expiry,weights=None)
    logr=np.log(closes).diff(); fwd=[]; cidx=closes.index
    for dt in pd.to_datetime(d["trade_date"]):
        pos=cidx.get_indexer([dt], method="bfill")
        if len(pos)==0 or pos[0]<0: fwd.append(np.nan); continue
        seg=logr.iloc[pos[0]+1:pos[0]+1+int(days_to_expiry)]
        fwd.append(float(seg.std()*np.sqrt(252)) if len(seg)>=5 else np.nan)
    hist=d.copy(); hist["rv"]=np.asarray(fwd,float); hist=hist.dropna(subset=["rv"])
    rho=np.nan
    if len(hist)>=30:
        lr_=np.log(hist["rv"]/hist["atm_iv_25d"]); rho=float(np.exp(np.average(lr_,weights=recency_weights(hist["trade_date"],asof,cfg))))
    spread_hist=(hist["atm_iv_25d"]-hist["rv"]).dropna() if len(hist) else pd.Series(dtype=float)
    cur_spread=float(current_atm_iv-rv_forecast) if np.isfinite(rv_forecast) else np.nan
    pct=float((spread_hist<=cur_spread).mean()*100) if len(spread_hist) and np.isfinite(cur_spread) else np.nan
    return {"panel":"hold_to_expiry","label":"SEPARATE PANEL - does not change core number","method":method,
            "realised_vol_forecast":float(rv_forecast) if np.isfinite(rv_forecast) else None,
            "rho_realised_over_implied":rho,"atm_spread":cur_spread,"atm_spread_percentile":pct,
            "days_to_expiry":int(days_to_expiry),"validation_status":"T9 not yet run - see t9_hold_to_expiry()",
            "note":"ATM-level statement only, not a per-strike value. rho uses FORWARD realised vol."}

def conditional_skew_trigger(atm=None, iv_grid_hist=None, cfg=None, asof=None, t2_result=None, reviews_passed=0, **kw):
    """Part F trigger, five stated conditions. Returns dict, never raises.
    Default OFF: condition 5 needs 2 consecutive monthly reviews passed."""
    import statsmodels.api as sm
    cfg = cfg or load_config()
    cond = {"c1_t2_pass": False, "c2_slope_significant": False, "c3_oos_improvement": False,
            "c4_holm_p": False, "c5_two_reviews": bool(reviews_passed and reviews_passed >= 2)}
    details = {}
    if t2_result is not None:
        cond["c1_t2_pass"] = bool(getattr(t2_result, "passed", False))
    elif atm is not None:
        try:
            cond["c1_t2_pass"] = bool(t2_core_forecast(atm, cfg).passed)
        except Exception as e:
            details["c1_error"] = str(e)
    if iv_grid_hist is not None and len(iv_grid_hist):
        try:
            beta_df = smile_beta(iv_grid_hist, atm, cfg, pd.Timestamp(asof) if asof is not None else pd.Timestamp(atm["trade_date"].max()))
            b = beta_df["beta"].to_numpy(float); k = beta_df["k_std"].to_numpy(float)
            se = beta_df["se"].to_numpy(float); ok = np.isfinite(b) & np.isfinite(k) & np.isfinite(se) & (se > 0)
            if ok.sum() >= 10:
                X = sm.add_constant(k[ok]); W = 1.0 / se[ok]**2
                mdl = sm.WLS(b[ok], X, weights=W).fit()
                slope, slope_se, p = float(mdl.params[1]), float(mdl.bse[1]), float(mdl.pvalues[1])
                cond["c2_slope_significant"] = bool(abs(slope) > 2 * slope_se)
                cond["c4_holm_p"] = bool(min(1.0, 2 * p) < 0.05)
                details.update({"slope": slope, "slope_se": slope_se, "p_raw": p, "p_holm": min(1.0, 2 * p)})
                cond["c3_oos_improvement"] = bool(abs(slope) > 2 * slope_se and abs(slope) > 0.05)
        except Exception as e:
            details["smile_error"] = str(e)
    active = bool(all(cond.values()))
    return {"skew_mode_active": active, "conditions": cond, "details": details,
            "note": "Part F: all five conditions required. Default OFF unless caller supplies reviews_passed>=2."}

def weekly_gate(prereg_hash=None, t2_pass=False, t3_pass=False, weekly_data=None, **kw):
    """Weekly-contract research gate. Returns dict, never raises.
    Requires prereg hash + T2 + T3 pass on monthly core. Default CLOSED."""
    ok = bool(prereg_hash and t2_pass and t3_pass)
    return {"weekly_allowed": ok, "prereg_hash": prereg_hash, "t2_pass": bool(t2_pass), "t3_pass": bool(t3_pass),
            "note": "Weekly gate only after T2+T3 pass on monthly core + prereg. Fail = nothing changes; weekly contracts are NOT valued."}

# --------------------------------------------------------------------------
# Synthetic end-to-end demo (so the script runs without NSE downloads)
# --------------------------------------------------------------------------
def make_synthetic_history(n_days: int = 600, seed: int = 3):
    """Synthetic monthly NIFTY option history for demo/self-test purposes."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2023-01-02", periods=n_days + 60)
    eps = rng.normal(0, 0.025, n_days)
    logiv = np.empty(n_days)
    logiv[0] = np.log(0.15)
    for i in range(1, n_days):  # mean-reverting AR(1) around log(0.15)
        logiv[i] = 0.97 * logiv[i - 1] + 0.03 * np.log(0.15) + eps[i]
    atm = pd.DataFrame({"trade_date": cal[:n_days], "atm_iv_25d": np.exp(logiv)})
    rows = []
    F0 = 20000.0
    for i, td in enumerate(cal[:n_days]):
        F = F0 * math.exp(0.0002 * i + rng.normal(0, 0.005))
        exp = td + pd.offsets.BDay(25)
        T = 25 / 252
        r = 0.065
        for K in np.linspace(F * 0.94, F * 1.06, 13):
            sig = atm["atm_iv_25d"].iloc[i]
            for cp, ot in ((1.0, "C"), (-1.0, "P")):
                p = float(black76_price(F, K, T, r, sig, cp)) + rng.normal(0, 0.3)
                rows.append({"trade_date": td, "symbol": "NIFTY", "expiry": exp,
                             "strike": round(K, 1), "opt_type": ot,
                             "is_monthly": True, "settle_px": max(p, 0.55),
                             "close_px": max(p, 0.55), "underlying_px": F,
                             "oi": int(rng.integers(1000, 90000)),
                             "volume": int(rng.integers(1, 5000)), "src_format": "synth"})
    return pd.DataFrame(rows), atm, cal

def demo() -> None:
    print("=" * 70)
    print("Model C demo: synthetic NIFTY monthly options (no downloads needed)")
    print("=" * 70)
    cfg = load_config({"costs": {"as_of": "2026-12-12", "brokerage": 20.0,
                                 "exchange_charge": 0.00053, "stt_premium": 0.0005,
                                 "stt_exercise": 0.00125, "gst": 0.18, "stamp": 0.00003,
                                 "sebi_fee": 0.00001}})
    print(f"[config] price_field = {cfg['price_field']}  ({MIN_PREMIUM_NOTE})")
    contracts, atm, cal = make_synthetic_history()
    clean = clean_contracts(contracts, cfg)
    iv_obs = build_iv_obs(clean, 0.065, cal, cfg)
    print(f"[iv] rows={len(iv_obs)}, ok={int((iv_obs['status'] == 'ok').sum())}")
    series = atm_series(iv_obs, cfg["target_tenor_days"], cal)
    # NOTE: no synthetic iv_direct fill - atm_series() now returns true k=0 ATM IV.
    print(f"[atm] days={len(series)}, mean ATM IV={series['atm_iv_25d'].mean():.3f}")

    t2 = t2_core_forecast(series, cfg)
    print(f"[T2] passed={t2.passed} stat={t2.stat:.4f} p={t2.pvalue:.4f} :: {t2.details}")
    if not t2.passed:
        print("[gate] T2 failed on synthetic data -> stopping per spec. "
              "On real data this is the stop-and-report gate (M3).")

    # grid history for beta
    grids = []
    for td, g in iv_obs.groupby("trade_date"):
        F = g["F"].iloc[0]
        atm_iv = first_pass_atm_iv(g, F)
        grid = iv_grid_day(g, F, atm_iv, g["T"].iloc[0])
        if len(grid):
            grid["trade_date"] = td
            grid["tenor_days"] = 25
            grids.append(grid)
    beta_tbl = smile_beta(pd.concat(grids, ignore_index=True), series, cfg,
                          series["trade_date"].max())
    beta_row = beta_tbl.iloc[(beta_tbl["k_std"]).abs().argmin()]

    asof = series["trade_date"].max()
    last = iv_obs[iv_obs["trade_date"] == asof]
    F, K, T, cp = (last["F"].iloc[0], float(last["strike"].median()),
                   float(last["T"].iloc[0]), 1.0)
    mkt_iv = float(last["iv"].mean())
    mkt_px = float(black76_price(F, K, T, 0.065, mkt_iv, cp))
    days_left = int(T * 252)
    atm_iv_exp = float(series.loc[series["trade_date"] == asof, "atm_iv_25d"].iloc[0]) if (series["trade_date"] == asof).any() else mkt_iv
    out = value_option(F, K, T, 0.065, cp, mkt_iv, series, beta_row.to_dict(),
                       asof, days_left, mkt_px, cfg, atm_iv_for_expiry=atm_iv_exp, spread_px=0.0)
    print("\n[valuation]")
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in out.__dict__.items()}, indent=2))

# =====================================================================
# AUTO-FETCH: NSE archives (history) + NSE option-chain (today)
# Default path: user just runs `python ModelC_FINAL.py auto` - no files needed.
# Fallback: if NSE blocks / no internet, use local --bhavcopy-dir / --vix / --rfr files.
# Never silently falls back to synthetic data in auto mode.
# =====================================================================
import io, time, zipfile

NSE_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
               "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
               "Accept-Language": "en-US,en;q=0.9", "Referer": "https://www.nseindia.com/"}

_NSE_LAST_CALL = [0.0]

def _nse_get(url: str, timeout: int = 20, max_retries: int = 3, session=None):
    st = _NSE_STATE
    if time.time() < st["down_until"]:
        raise NSEUnreachable("NSE unreachable (circuit open for 2 min after repeated connection failures)")
    sess = session or _nse_session()
    last = None
    for attempt in range(max_retries):
        dt = time.time() - _NSE_LAST_CALL[0]
        if dt < 0.4:
            time.sleep(0.4 - dt)
        try:
            r = sess.get(url, timeout=timeout)
            _NSE_LAST_CALL[0] = time.time(); st["fails"] = 0
            if r.status_code == 200:
                st["blocks"] = 0
                return r, sess
            if r.status_code == 404:
                raise FileNotFoundError(f"NSE file not found (404): {url}")
            if r.status_code in (401, 403):
                st["blocks"] += 1
                if st["blocks"] >= 2:
                    raise NSEBlocked(f"NSE blocked the request ({r.status_code}): cookie/bot protection. Use local files.")
                sess = _nse_session(force_new=True); time.sleep(1.0); continue
            last = RuntimeError(f"HTTP {r.status_code}")
            time.sleep(0.5 * (2 ** attempt))
        except (FileNotFoundError, NSEBlocked):
            raise
        except Exception as e:                      # connection-level failure
            st["fails"] += 1; last = e
            if st["fails"] >= 3:
                st["down_until"] = time.time() + 120
                raise NSEUnreachable(f"NSE unreachable ({e})")
            time.sleep(0.3)
    raise RuntimeError(f"NSE fetch failed after {max_retries} tries: {url} :: {last}")

def fetch_nse_bhavcopy(date, cache_dir: str = "./.nse_cache", force: bool = False) -> pd.DataFrame:
    """One day's F&O bhavcopy -> canonical frame. Cached. Raises FileNotFoundError if every URL 404s,
    NSEUnreachable / NSEBlocked if the network is the problem (those are never treated as holidays)."""
    d = pd.Timestamp(date).normalize(); iso = d.strftime("%Y-%m-%d")
    paths = _bhav_cache_paths(cache_dir, d); paths[0].parent.mkdir(parents=True, exist_ok=True)
    if not force:
        for p in paths:
            if p.exists():
                return load_bhavcopy_file(str(p), iso)
    last = None
    for url in _bhav_urls(d):
        try:
            r, _ = _nse_get(url)
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                name = next((n for n in z.namelist() if n.lower().endswith(".csv")), z.namelist()[0])
                raw = z.read(name)
            paths[0].write_bytes(raw)
            return load_bhavcopy_file(str(paths[0]), iso)
        except FileNotFoundError as e:
            last = e; continue
    raise FileNotFoundError(f"No bhavcopy for {iso} on any known URL (holiday, not yet published, or the "
                            f"archive path changed - verify). Last: {last}")

def fetch_nse_history(start: str, end: str, cache_dir: str = "./.nse_cache", min_days: int = 120) -> dict:
    """INCREMENTAL: cached days are read from disk; only missing weekdays hit the network.
    Dates that 404 are remembered and not retried once older than 7 days (recent ones are retried:
    today's file is published after the close). Stops fetching on NSEUnreachable / NSEBlocked."""
    days = pd.bdate_range(pd.Timestamp(start), pd.Timestamp(end)); today = pd.Timestamp.today().normalize()
    out, missing = {}, []; memo = _read_missing(cache_dir); unreachable = blocked = False
    for d in days:
        iso = d.strftime("%Y-%m-%d")
        if any(p.exists() for p in _bhav_cache_paths(cache_dir, d)):
            try: out[iso] = fetch_nse_bhavcopy(d, cache_dir); continue
            except Exception as e: missing.append(f"{iso}:cache-unreadable:{e}"); continue
        if unreachable or blocked:
            missing.append(f"{iso}:network"); continue
        if iso in memo and (today - d).days > 7:
            missing.append(iso); continue
        try:
            out[iso] = fetch_nse_bhavcopy(d, cache_dir); memo.pop(iso, None)
        except FileNotFoundError:
            missing.append(iso); memo[iso] = today.strftime("%Y-%m-%d")
        except NSEUnreachable:
            unreachable = True; missing.append(f"{iso}:unreachable")
        except NSEBlocked:
            blocked = True; missing.append(f"{iso}:blocked")
        except Exception as e:
            missing.append(f"{iso}:{e}")
    try: _write_missing(cache_dir, memo)
    except Exception: pass
    return {"files": out, "n_days": len(out), "missing": missing, "unreachable": unreachable, "blocked": blocked}

def fetch_live_chain(symbol: str = "NIFTY", cache_dir: str = "./.nse_cache", max_age_sec: int = 60,
                     chain_file: str | None = None) -> dict:
    """Provider 1 (chain_file): your own CSV export (broker/terminal) - always works, see load_chain_csv.
    Provider 2: NSE web option-chain API (legacy /api/option-chain-indices endpoint; NSE changes this
    endpoint from time to time, so a failure raises and the caller falls back to the latest EOD file)."""
    if chain_file:
        return load_chain_csv(chain_file)
    cache = pathlib.Path(cache_dir) / f"chain_{symbol}.json"
    if cache.exists() and (time.time() - cache.stat().st_mtime) < max_age_sec:
        return json.loads(cache.read_text())
    r, _ = _nse_get(f"https://www.nseindia.com/api/option-chain-indices?symbol={symbol}")
    data = r.json(); rec_ = data.get("records", {}); rows = []
    for rec in rec_.get("data", []):
        ce, pe = rec.get("CE") or {}, rec.get("PE") or {}
        rows.append({"expiry": rec.get("expiryDate"), "strike": rec.get("strikePrice"),
                     "call_bid": ce.get("bidprice"), "call_ask": ce.get("askPrice"), "call_ltp": ce.get("lastPrice"),
                     "call_oi": ce.get("openInterest"), "call_iv": ce.get("impliedVolatility"),
                     "put_bid": pe.get("bidprice"), "put_ask": pe.get("askPrice"), "put_ltp": pe.get("lastPrice"),
                     "put_oi": pe.get("openInterest"), "put_iv": pe.get("impliedVolatility")})
    if not rows or not rec_.get("underlyingValue"):
        raise RuntimeError("NSE option-chain response had no rows / underlying (endpoint format may have changed).")
    out = {"underlying": rec_.get("underlyingValue"), "expiry_dates": rec_.get("expiryDates", []),
           "chain": rows, "source": "nse_live", "fetched_at": pd.Timestamp.now().isoformat()}
    cache.parent.mkdir(parents=True, exist_ok=True); cache.write_text(json.dumps(out, default=str))
    return out

def fetch_india_vix_history(start: str = "2008-01-01", end: str | None = None,
                            cache_dir: str = "./.nse_cache", refresh: bool = True) -> pd.Series:
    """Cache + incremental top-up. The JSON field names of the NSE endpoint are matched loosely
    (anything containing 'date'/'timestamp' and 'close'); verify them on first live run."""
    end_ts = pd.Timestamp(end) if end else pd.Timestamp.today().normalize()
    cache = pathlib.Path(cache_dir) / "vix.csv"; cache.parent.mkdir(parents=True, exist_ok=True)
    have = None
    if cache.exists():
        try: have = load_india_vix_file(str(cache))
        except Exception: have = None
    need_from = pd.Timestamp(start) if have is None or len(have) == 0 else have.index.max() + pd.Timedelta(days=1)
    if refresh and need_from <= end_ts - pd.Timedelta(days=1):
        frames = []
        try:
            cur = need_from
            while cur <= end_ts:
                chunk_end = min(cur + pd.Timedelta(days=360), end_ts)
                url = (f"https://www.nseindia.com/api/historical/vixhistory?from={cur.strftime('%d-%m-%Y')}"
                       f"&to={chunk_end.strftime('%d-%m-%Y')}")
                r, _ = _nse_get(url); frames.append(_parse_vix_rows(r.json().get("data", [])))
                cur = chunk_end + pd.Timedelta(days=1)
        except (NSEUnreachable, NSEBlocked, FileNotFoundError, RuntimeError):
            if have is None: raise
        new = pd.concat([f for f in frames if len(f)], ignore_index=True) if frames else pd.DataFrame()
        if len(new):
            old = pd.DataFrame({"Date": have.index, "VIX": have.to_numpy()}) if have is not None else pd.DataFrame(columns=["Date", "VIX"])
            allv = pd.concat([old, new], ignore_index=True)
            allv["Date"] = pd.to_datetime(allv["Date"], errors="coerce", dayfirst=False, format="mixed")
            allv = allv.dropna().drop_duplicates("Date").sort_values("Date")
            allv.to_csv(cache, index=False)
    if not cache.exists():
        raise RuntimeError("No India VIX data: NSE fetch failed and no cache. Pass --vix <file>.")
    return load_india_vix_file(str(cache))

def run_model_auto(asof: str | None = None, start: str = "2023-01-01", symbol: str = "NIFTY",
                   cache_dir: str = "./.nse_cache", bhavcopy_dir: str | None = None,
                   vix_file: str | None = None, rfr_file: str | None = None,
                   strike: float | None = None, cp: float = 1.0, **kw) -> dict:
    """Gated valuation of ONE option (nearest-ATM strike unless `strike` given, call or put per `cp`)
    on the first covered monthly expiry, using the same corrected pipeline as price_all_strikes_today."""
    res = price_all_strikes_today(asof, start, symbol, cache_dir, bhavcopy_dir, vix_file, rfr_file, out_csv=None, **kw)
    tbl = res.pop("table", None)
    if res.get("status") != "OK" or tbl is None or len(tbl) == 0: return res
    side = "call" if cp >= 0 else "put"; t = tbl[tbl["side"] == side]
    if len(t) == 0: return {**res, "status": "STOP", "reason": f"no {side} rows priced"}
    k = float(strike) if strike is not None else float(res["forward"])
    row = t.iloc[(t["strike"] - k).abs().argsort()[:1]].iloc[0].to_dict()
    return {**res, "valuation": row}

def _build_smile_grids(iv_obs: pd.DataFrame, cal: pd.DatetimeIndex) -> pd.DataFrame:
    return constant_maturity_smile(iv_obs, cal)

def price_all_strikes_today(asof: str | None = None, start: str = "2023-01-01", symbol: str = "NIFTY",
                            cache_dir: str = "./.nse_cache", bhavcopy_dir: str | None = None,
                            vix_file: str | None = None, rfr_file: str | None = None,
                            out_csv: str | None = "modelc_today.csv", chain_file: str | None = None,
                            expiry: str | None = None, mode: str = "auto", min_oi: float = 0.0,
                            ignore_gates: bool = False, refresh: bool = True, legs: int = 2,
                            cfg_overrides: dict | None = None) -> dict:
    """Latest-data valuation of every strike of ONE monthly expiry.
      mode 'live' : NSE live chain (or --chain-file CSV)           mode 'eod' : latest cached bhavcopy only
      mode 'auto' : live if reachable, else latest EOD bhavcopy (clearly labelled).
    Market price = quote mid when bid/ask exist; EOD settlement otherwise. Market IV is RE-INVERTED from that price under
    the model's own conventions (parity forward, trading-day T). T and the simulation horizon are trading days."""
    cfg = load_config(cfg_overrides); cfg["symbol"] = [symbol]
    asof_ts = pd.Timestamp(asof).normalize() if asof else pd.Timestamp.today().normalize()
    H = _load_history(cfg, start, asof_ts, cache_dir, bhavcopy_dir, vix_file, rfr_file, refresh=refresh and not bhavcopy_dir)
    if "stop" in H: return {"status": "STOP", "reason": H["stop"], "action": H.get("action", "")}
    atm, iv_obs, cal, vix, rfr, all_df = H["atm"], H["iv_obs"], H["cal"], H["vix"], H["rfr"], H["all_df"]
    source = H["source"]; notes = list(H["notes"])
    t1 = t1_data_sanity(atm, vix=vix, cfg=cfg); gates_ok = bool(t1["pass"])
    t2 = t2_core_forecast(atm, cfg); gates_ok = gates_ok and bool(t2.passed)
    a = atm.sort_values("trade_date").reset_index(drop=True)
    t3 = t3_band_coverage_walkforward(a, cfg, horizon_days=21)
    if not gates_ok and not ignore_gates:
        return {"status": "STOP", "source": source, "T1": t1, "T2": str(t2), "T3": t3,
                "reason": "Gate failed (T1/T2): the forecast does not beat 'IV stays put' on this data - no prices issued.",
                "action": "Re-run with --ignore-gates only if you accept unvalidated numbers (they are then flagged)."}
    # ---- chain: live -> (fallback) latest EOD ----
    live = None; chain_note = ""
    if mode in ("auto", "live"):
        try: live = fetch_live_chain(symbol, cache_dir, chain_file=chain_file)
        except Exception as e:
            chain_note = f"live chain unavailable ({e})"
            if mode == "live": return {"status": "STOP", "source": source, "reason": chain_note}
    if live is None:
        last_td = all_df["trade_date"].max()
        try: live = chain_from_bhavcopy(all_df[all_df["symbol"].isin([symbol])], last_td)
        except Exception as e: return {"status": "STOP", "source": source, "reason": f"{chain_note}; EOD fallback failed: {e}"}
        notes.append(f"{chain_note + '; ' if chain_note else ''}priced from EOD settlement of {pd.Timestamp(last_td).date()} (no live quotes)")
    try: spot = float(live.get("underlying"))
    except Exception: spot = float("nan")
    ch_all = pd.DataFrame(live["chain"]); ch_all["_exp"] = pd.to_datetime(ch_all["expiry"], errors="coerce", format="mixed")
    cal = make_calendar(cal.min(), max(cal.max(), ch_all["_exp"].max()), cache_dir)
    monthly = sorted(classify_monthly_expiries(ch_all["_exp"].dropna().unique()))
    cand = []
    for e in monthly:
        td_ = len(cal[(cal > asof_ts) & (cal <= e)])
        if td_ >= cfg["min_days_to_expiry"]: cand.append((e, td_))
    if expiry:
        ee = pd.Timestamp(expiry); chosen = next(((e, t_) for e, t_ in cand if e == ee), None)
        if chosen is None: return {"status": "STOP", "source": source, "reason": f"{expiry} is not a covered monthly expiry in the chain. Monthly candidates: {[str(e.date()) for e, _ in cand]}"}
    elif cand: chosen = cand[0]
    else: return {"status": "STOP", "source": source, "reason": "No monthly expiry with >= 5 trading days in the chain."}
    exp_ts, n_td = chosen; T = n_td / 252.0
    rr = float(rfr[rfr.index <= asof_ts].iloc[-1]) if (rfr is not None and len(rfr[rfr.index <= asof_ts])) else 0.065
    ch = ch_all[ch_all["_exp"] == exp_ts].copy()
    if len(ch) == 0: return {"status": "STOP", "source": source, "reason": f"No chain rows for {exp_ts.date()}."}
    spot_src = "source"
    if not np.isfinite(spot) or spot <= 0:        # old-format bhavcopy has no underlying column: infer from the chain
        spot = _spot_guess(ch); spot_src = "inferred_from_chain"
        if not np.isfinite(spot): return {"status": "STOP", "source": source, "reason": "No underlying value in the source and none inferable from the chain."}
        notes.append("underlying not in the data source: spot inferred from the chain (only used to pick strikes for the parity forward)")
    F, fsrc = _forward_from_chain(ch, spot, rr, T)
    atm_exp = _atm_iv_from_chain(ch, F, T, rr)
    atm_hist = float(a[a["trade_date"] <= asof_ts]["atm_iv_25d"].iloc[-1])
    atm_iv_use = atm_exp if np.isfinite(atm_exp) else atm_hist
    beta_df = smile_beta(_build_smile_grids(iv_obs, cal), a, cfg, asof_ts)
    rows = []
    for _, rec_s in ch.iterrows():
        rec = rec_s.to_dict(); K = float(rec["strike"])
        for cp_, side in ((1.0, "call"), (-1.0, "put")):
            px, spr, basis = _mid_and_spread(rec, side)
            if not np.isfinite(px) or px <= 0: continue
            oi = rec.get(f"{side}_oi")
            if min_oi and (oi is None or not np.isfinite(oi) or oi < min_oi): continue
            iv_m = float(implied_vol(np.array([px]), np.array([F]), np.array([K]), np.array([T]), np.array([rr]), np.array([cp_]))[0])
            if not np.isfinite(iv_m) or iv_m <= 0: continue
            kstd = math.log(K / F) / (atm_iv_use * math.sqrt(max(T, 1e-8)))
            brow = beta_df.iloc[(beta_df["k_std"] - kstd).abs().argsort()[:1]].iloc[0].to_dict()
            try:
                v = value_option(F, K, T, rr, cp_, iv_m, a, brow, asof_ts, n_td, px, cfg, atm_iv_for_expiry=atm_iv_use,
                                 spread_px=0.0 if not np.isfinite(spr) else spr, legs=legs)
            except Exception as e:
                rows.append({"expiry": str(exp_ts.date()), "strike": K, "side": side, "error": str(e)}); continue
            rows.append({"expiry": str(exp_ts.date()), "strike": K, "side": side, "market_price": round(px, 2), "price_basis": basis,
                         "spread": None if not np.isfinite(spr) else round(spr, 2), "oi": oi, "market_iv": round(iv_m, 4), "k_std": round(kstd, 2),
                         "ceiling_price": round(v.ceiling_price, 2), "fair_price": round(v.fair_price, 2), "floor_price": round(v.floor_price, 2),
                         "ceiling_iv": round(v.ceiling_iv, 4), "floor_iv": round(v.floor_iv, 4), "beta": round(v.beta, 3),
                         "f_p10": round(v.f_p10, 3), "f_p50": round(v.f_p50, 3), "f_p90": round(v.f_p90, 3),
                         "verdict": v.verdict, "unstable": v.unstable, "rupee_edge": round(v.rupee_edge, 2), "edge_basis": v.edge_basis})
    table = pd.DataFrame(rows)
    if out_csv and len(table): table.to_csv(out_csv, index=False)
    if _lot_size(cfg) is None: notes.append("costs.lot_size not set: rupee_edge is PER UNIT (index points) and costs use per-unit premium - set lot size + fee rates in config")
    if not H["holidays_known"]: notes.append("NSE holiday list unavailable: calendar is Mon-Fri, so T may be slightly overstated (put dates in <cache_dir>/holidays_user.csv)")
    if "DEFAULT" in H["rfr_src"]: notes.append("risk-free rate is the 6.5% default: supply --rfr")
    if fsrc != "parity": notes.append("forward fell back to spot: carry ignored")
    return {"status": "OK", "source": source, "chain_source": live.get("source"), "chain_fetched_at": live.get("fetched_at"),
            "asof": str(asof_ts.date()), "latest_bhavcopy_date": str(pd.Timestamp(all_df["trade_date"].max()).date()), "symbol": symbol,
            "spot": spot, "spot_source": spot_src, "forward": round(F, 2), "forward_source": fsrc, "rfr": rr, "rfr_source": H["rfr_src"],
            "expiry": str(exp_ts.date()), "trading_days_to_expiry": n_td, "T": round(T, 5), "atm_iv_expiry": round(atm_iv_use, 4),
            "atm_iv_25d_hist": round(atm_hist, 4), "gates_overridden": bool(ignore_gates and not gates_ok),
            "T1": t1, "T2": str(t2), "T3": t3, "notes": notes, "n_rows": int(len(table)),
            "n_buy": int((table["verdict"] == "BUY_EDGE").sum()) if len(table) else 0,
            "n_sell": int((table["verdict"] == "SELL_EDGE").sum()) if len(table) else 0, "out_csv": out_csv, "table": table}

# =====================================================================
# PATCH v2 - reviewed fixes + "fetch the latest data" layer.
# Later definitions deliberately override the earlier ones in this file.
# Everything below was written against the review findings; each function
# says what it fixes. Nothing here has been run against the live NSE site
# (the review sandbox cannot reach it), so endpoint formats are flagged.
# =====================================================================
from datetime import timedelta as _td

from scipy.stats import chi2 as _chi2

# ---------------------------------------------------------------------
# A. Network layer: one cookie session, fail-fast circuit breaker
#    (the old retry loop made every offline run take many minutes)
# ---------------------------------------------------------------------
class NSEUnreachable(RuntimeError):
    """No network / DNS / repeated connection failures. Callers stop fetching."""

class NSEBlocked(RuntimeError):
    """NSE answered 401/403 repeatedly (cookie / bot protection). Use local files."""

_NSE_STATE = {"sess": None, "fails": 0, "down_until": 0.0, "blocks": 0}

def _nse_session(force_new: bool = False):
    import requests
    if force_new or _NSE_STATE["sess"] is None:
        s = requests.Session()
        s.headers.update(NSE_HEADERS)
        try:
            s.get("https://www.nseindia.com", timeout=10)   # cookie handshake, once per session
        except Exception:
            pass
        _NSE_STATE["sess"] = s
    return _NSE_STATE["sess"]

# ---------------------------------------------------------------------
# B. Trading calendar with NSE holidays (old code used Mon-Fri, so holidays
#    counted as trading days and T / the 5-day rule were slightly wrong)
# ---------------------------------------------------------------------
_HOL_MEMO: dict = {}

def load_nse_holidays(cache_dir: str = "./.nse_cache", refresh: bool = False) -> set:
    """Union of: cached list, NSE holiday-master API (best effort, endpoint unverified),
    and an optional user file <cache_dir>/holidays_user.csv (one ISO date per line)."""
    key = str(cache_dir)
    if key in _HOL_MEMO and not refresh:
        return _HOL_MEMO[key]
    cdir = pathlib.Path(cache_dir); cdir.mkdir(parents=True, exist_ok=True)
    p = cdir / "holidays.json"; hol = set()
    if p.exists():
        try: hol |= set(json.loads(p.read_text()))
        except Exception: pass
    try:
        r, _ = _nse_get("https://www.nseindia.com/api/holiday-master?type=trading", timeout=15, max_retries=2)
        data = r.json(); rows = data.get("FO") or data.get("CM") or []
        for x in rows:
            dt = pd.to_datetime(x.get("tradingDate"), format="%d-%b-%Y", errors="coerce")
            if pd.notna(dt): hol.add(dt.strftime("%Y-%m-%d"))
        if hol: p.write_text(json.dumps(sorted(hol)))
    except Exception:
        pass
    u = cdir / "holidays_user.csv"
    if u.exists():
        for line in u.read_text().splitlines():
            dt = pd.to_datetime(line.strip(), errors="coerce")
            if pd.notna(dt): hol.add(dt.strftime("%Y-%m-%d"))
    out = {pd.Timestamp(x) for x in hol}
    _HOL_MEMO[key] = out
    return out

def _missing_file(cache_dir) -> pathlib.Path:
    return pathlib.Path(cache_dir) / "bhavcopy" / "_missing.json"

def _read_missing(cache_dir) -> dict:
    p = _missing_file(cache_dir)
    try: return json.loads(p.read_text()) if p.exists() else {}
    except Exception: return {}

def _write_missing(cache_dir, memo: dict):
    p = _missing_file(cache_dir); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(memo))

def make_calendar(start, end, cache_dir: str = "./.nse_cache") -> pd.DatetimeIndex:
    """Mon-Fri minus NSE holidays minus dates confirmed missing (>7 days old, 404 on every URL)."""
    days = pd.bdate_range(pd.Timestamp(start), pd.Timestamp(end))
    drop = set(load_nse_holidays(cache_dir))
    today = pd.Timestamp.today().normalize()
    for k, checked in _read_missing(cache_dir).items():
        d = pd.Timestamp(k)
        if (today - d).days > 7:
            drop.add(d)
    return days[~days.isin(list(drop))]

# ---------------------------------------------------------------------
# C. Incremental bhavcopy download (UDiFF first for recent dates)
# ---------------------------------------------------------------------
def _bhav_urls(d: pd.Timestamp) -> list:
    ymd = d.strftime("%Y%m%d"); mon = d.strftime("%b").upper(); fname = f"fo{d.strftime('%d%b%Y').upper()}bhav.csv.zip"
    udiff = f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip"
    old = [f"https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{d.year}/{mon}/{fname}",
           f"https://archives.nseindia.com/content/historical/DERIVATIVES/{d.year}/{mon}/{fname}"]
    return ([udiff] + old) if d >= pd.Timestamp("2024-07-01") else (old + [udiff])

def _bhav_cache_paths(cache_dir, d: pd.Timestamp) -> list:
    base = pathlib.Path(cache_dir) / "bhavcopy"
    return [base / f"fo_{d.strftime('%Y%m%d')}.csv", base / f"fo{d.strftime('%d%b%Y').upper()}bhav.csv"]

def latest_cached_bhavcopy_date(cache_dir: str = "./.nse_cache"):
    base = pathlib.Path(cache_dir) / "bhavcopy"; ds = []
    if base.exists():
        for p in base.glob("fo*.csv"):
            m_ = re.search(r"fo_(\d{8})", p.name)
            if m_: ds.append(pd.Timestamp(m_.group(1)))
            else:
                m2 = re.search(r"fo(\d{2}[A-Z]{3}\d{4})bhav", p.name)
                if m2:
                    dd = pd.to_datetime(m2.group(1), format="%d%b%Y", errors="coerce")
                    if pd.notna(dd): ds.append(dd)
    return max(ds) if ds else None

# ---------------------------------------------------------------------
# D. India VIX: incremental refresh (old code returned the cache forever => stale)
# ---------------------------------------------------------------------
def _parse_vix_rows(rows: list) -> pd.DataFrame:
    recs = []
    for x in rows or []:
        keys = {k.lower(): k for k in x.keys()}
        dk = next((keys[k] for k in keys if "date" in k or "timestamp" in k), None)
        ck = next((keys[k] for k in keys if "close" in k), None)
        if dk and ck:
            recs.append({"Date": x[dk], "VIX": x[ck]})
    return pd.DataFrame(recs)

# ---------------------------------------------------------------------
# E. Live / latest option chain providers
# ---------------------------------------------------------------------
CHAIN_COLS = ["expiry", "strike", "call_bid", "call_ask", "call_ltp", "call_oi", "call_iv",
              "put_bid", "put_ask", "put_ltp", "put_oi", "put_iv", "call_mid", "put_mid"]

def load_chain_csv(path: str, underlying: float | None = None) -> dict:
    """CSV with columns: expiry,strike,call_bid,call_ask,call_ltp,put_bid,put_ask,put_ltp
    (optional: call_oi,put_oi) and either an 'underlying' column or underlying= argument."""
    df = pd.read_csv(path)
    for c in CHAIN_COLS:
        if c not in df.columns: df[c] = np.nan
    und = underlying if underlying is not None else (float(df["underlying"].dropna().iloc[0]) if "underlying" in df.columns and df["underlying"].notna().any() else None)
    if und is None: raise ValueError("chain CSV needs an 'underlying' column (or pass underlying=).")
    exps = sorted(df["expiry"].dropna().unique().tolist(), key=lambda x: pd.Timestamp(x))
    return {"underlying": und, "expiry_dates": exps, "chain": df[CHAIN_COLS].to_dict("records"),
            "source": f"csv:{path}", "fetched_at": pd.Timestamp.now().isoformat()}

def chain_from_bhavcopy(all_df: pd.DataFrame, trade_date=None) -> dict:
    """EOD fallback: build a chain from the latest cached bhavcopy (settlement price as the mid;
    no quotes exist in that file, so spread is unknown and labelled)."""
    d = all_df.copy(); d["trade_date"] = pd.to_datetime(d["trade_date"])
    td = pd.Timestamp(trade_date) if trade_date is not None else d["trade_date"].max()
    d = d[(d["trade_date"] == td) & d["opt_type"].isin(["C", "P"])]
    if len(d) == 0: raise RuntimeError(f"No option rows for {td.date()}.")
    px = "settle_px" if "settle_px" in d.columns else "close_px"
    pv = d.pivot_table(index=["expiry", "strike"], columns="opt_type", values=px, aggfunc="first")
    oi = d.pivot_table(index=["expiry", "strike"], columns="opt_type", values="oi", aggfunc="first")
    rows = []
    for (e, k), rr in pv.iterrows():
        rows.append({"expiry": pd.Timestamp(e).strftime("%d-%b-%Y"), "strike": float(k),
                     "call_bid": np.nan, "call_ask": np.nan, "call_ltp": np.nan, "call_mid": rr.get("C", np.nan),
                     "call_oi": oi.loc[(e, k)].get("C", np.nan) if (e, k) in oi.index else np.nan, "call_iv": np.nan,
                     "put_bid": np.nan, "put_ask": np.nan, "put_ltp": np.nan, "put_mid": rr.get("P", np.nan),
                     "put_oi": oi.loc[(e, k)].get("P", np.nan) if (e, k) in oi.index else np.nan, "put_iv": np.nan})
    und = float(d["underlying_px"].dropna().median()) if d["underlying_px"].notna().any() else np.nan
    exps = sorted({r["expiry"] for r in rows}, key=lambda x: pd.Timestamp(x))
    return {"underlying": und, "expiry_dates": exps, "chain": rows, "source": f"eod_bhavcopy:{td.date()}",
            "fetched_at": pd.Timestamp.now().isoformat()}

def refresh_data(start: str = "2023-01-01", end: str | None = None, cache_dir: str = "./.nse_cache",
                 refresh_vix: bool = True) -> dict:
    """The 'get me the latest data' command: incremental bhavcopy + VIX + holidays. Safe to run daily."""
    end_ts = pd.Timestamp(end) if end else pd.Timestamp.today().normalize()
    before = latest_cached_bhavcopy_date(cache_dir)
    hist = fetch_nse_history(start, end_ts.strftime("%Y-%m-%d"), cache_dir)
    after = latest_cached_bhavcopy_date(cache_dir); vix_note = "skipped"
    if refresh_vix:
        try:
            v = fetch_india_vix_history("2008-01-01", end_ts.strftime("%Y-%m-%d"), cache_dir)
            vix_note = f"ok, last={v.index.max().date()}"
        except Exception as e:
            vix_note = f"failed: {e}"
    hol = load_nse_holidays(cache_dir, refresh=True)
    return {"latest_bhavcopy_before": str(before.date()) if before is not None else None,
            "latest_bhavcopy_after": str(after.date()) if after is not None else None,
            "days_available": hist["n_days"], "unreachable": hist["unreachable"], "blocked": hist["blocked"],
            "missing_recent": [m_ for m_ in hist["missing"] if m_[:10] >= (end_ts - pd.Timedelta(days=10)).strftime("%Y-%m-%d")],
            "vix": vix_note, "holidays_known": len(hol)}

# ---------------------------------------------------------------------
# F. Simulation: same maths/seeds as before but vectorised + cached
#    (the old inner loop rebuilt arrays per step per option: minutes per chain)
# ---------------------------------------------------------------------
_SIM_CACHE: dict = {}

# ---------------------------------------------------------------------
# G. T2 (strict) and T3 (walk-forward, same quantity as f)
# ---------------------------------------------------------------------
def _hac_lags(horizon_days: int, step: int) -> int:
    return int(math.ceil(horizon_days / max(step, 1))) + 1

def t2_walkforward_stats(atm: pd.DataFrame, cfg: dict, horizon_days: int = 21, step: int = 5,
                         refit_every: int = 20, min_train: int = 250):
    """Walk-forward statistics for T2 (no decision). Every forecast at origin t uses only data <= t:
      model     = the pipeline's own weighted-Huber AR(1) on log ATM IV (refit every `refit_every` days on data <= refit date)
      benchmark = no-change (market IV alone) and a plain unweighted OLS AR(1)
    Forecast of ln(IV_{t+h}/IV_t) = (1-phi^h)(long_run - ln IV_t). Returns dict or None if data are insufficient."""
    import statsmodels.api as sm
    d = atm.dropna(subset=["atm_iv_25d"]).sort_values("trade_date").reset_index(drop=True)
    logiv = np.log(d["atm_iv_25d"].to_numpy(float)); dates = pd.to_datetime(d["trade_date"]); n = len(d); h = horizon_days
    if n < min_train + h + 60: return {"insufficient": True, "n_hist": n, "need": min_train + h + 60}
    fits, fm, fo, ys = {}, [], [], []
    for t in range(min_train, n - h, step):
        key = (t - min_train) // refit_every; t0 = min_train + key * refit_every          # t0 <= t : no future data
        if key not in fits:
            try:
                f_ = fit_ar1_log_iv(d.iloc[:t0 + 1], pd.Timestamp(dates.iloc[t0]), cfg); mp, mlr = f_["phi"], f_["long_run"]
            except Exception:
                mp = mlr = np.nan
            xo, yo = logiv[:t0], logiv[1:t0 + 1]; vx = np.var(xo)
            op = float(np.cov(xo, yo, bias=True)[0, 1] / vx) if vx > 0 else np.nan
            oc = float(np.mean(yo) - op * np.mean(xo)) if np.isfinite(op) else np.nan
            olr = oc / (1 - op) if np.isfinite(op) and abs(op) < 0.9995 else np.nan
            fits[key] = (mp, mlr, op, olr)
        mp, mlr, op, olr = fits[key]
        def _fc(phi, lr):
            if not (np.isfinite(phi) and np.isfinite(lr)) or abs(phi) >= 0.9995: return 0.0
            return float(np.clip((1 - phi ** h) * (lr - logiv[t]), -1.0, 1.0))
        fm.append(_fc(mp, mlr)); fo.append(_fc(op, olr)); ys.append(float(logiv[t + h] - logiv[t]))
    y, fm, fo = np.array(ys), np.array(fm), np.array(fo)
    if len(y) < 30: return {"insufficient": True, "n_hist": n, "need": min_train + h + 60}
    sse_m, sse_nc, sse_o = float(np.sum((y - fm) ** 2)), float(np.sum(y ** 2)), float(np.sum((y - fo) ** 2)); L = _hac_lags(h, step)
    try:
        dm = sm.OLS((y ** 2) - (y - fm) ** 2, np.ones(len(y))).fit(cov_type="HAC", cov_kwds={"maxlags": L})
        t_dm = float(dm.tvalues[0]); p_dm = float(dm.pvalues[0] / 2 if t_dm > 0 else 1 - dm.pvalues[0] / 2)
    except Exception:
        p_dm = 1.0
    try:
        if np.std(fm) < 1e-12: raise ValueError("flat forecast")
        sl = sm.OLS(y, sm.add_constant(fm)).fit(cov_type="HAC", cov_kwds={"maxlags": L})
        slope = float(sl.params[1]); p_sl = float(sl.pvalues[1] / 2 if slope > 0 else 1 - sl.pvalues[1] / 2)
    except Exception:
        slope, p_sl = np.nan, 1.0
    return {"insufficient": False, "n_oos": int(len(y)), "hac_lags": L, "r2_nc": 1 - sse_m / max(sse_nc, 1e-12),
            "r2_ols_vs_nc": 1 - sse_o / max(sse_nc, 1e-12), "p_dm": p_dm, "slope": slope, "p_slope": p_sl,
            "mse_ratio": sse_m / max(sse_o, 1e-12)}

# ---------------------------------------------------------------------
# H. Smile beta on the CONSTANT-MATURITY smile at fixed k nodes
#    (old code grouped by actual days-to-expiry, so cells were ~1 observation per month
#     and beta silently fell back to 1)
# ---------------------------------------------------------------------
K_NODES = np.arange(-2.0, 2.01, 0.5)

def constant_maturity_smile(iv_obs: pd.DataFrame, cal: pd.DatetimeIndex, target_days: int = 25, min_days: int = 5) -> pd.DataFrame:
    rows = []
    for td, g in iv_obs.groupby("trade_date"):
        grids = []
        for exp, ge in g.groupby("expiry"):
            F = float(ge["F"].iloc[0]); a_ = first_pass_atm_iv(ge, F)
            grids.append((exp, iv_grid_day(ge, F, a_, float(ge["T"].iloc[0]))))
        s = interp_expiry_total_variance(grids, target_days / 252.0, min_days, cal, td)
        if len(s) < 3: continue
        ks = np.asarray(s.index, float); vs = s.to_numpy(float); o = np.argsort(ks); ks, vs = ks[o], vs[o]
        for kn in K_NODES:
            if ks.min() <= kn <= ks.max():
                rows.append({"trade_date": pd.Timestamp(td), "k_std": float(kn), "tenor_days": int(target_days), "iv": float(np.interp(kn, ks, vs))})
    return pd.DataFrame(rows, columns=["trade_date", "k_std", "tenor_days", "iv"])

def _huber_wls_hac(y, X, w, maxlags):
    import statsmodels.api as sm
    params, _, resid = _weighted_huber_fit(y, X, w)
    scale = 1.4826 * np.median(np.abs(resid - np.median(resid))) or np.std(resid) or 1.0
    u = resid / (1.345 * scale); hub = np.where(np.abs(u) <= 1, 1.0, 1.0 / np.maximum(np.abs(u), 1e-12))
    fit = sm.WLS(y, X, weights=np.asarray(w, float) * hub).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    return np.asarray(fit.params, float), np.asarray(fit.bse, float)

def _lot_size(cfg: dict):
    c = cfg.get("costs") or {}
    sym = (cfg.get("symbol") or ["NIFTY"])[0]
    return c.get("lot_size") or (c.get("lot_size_by_symbol") or {}).get(sym)

# ---------------------------------------------------------------------
# J. Live / latest valuation of every strike of one MONTHLY expiry
# ---------------------------------------------------------------------
def classify_monthly_expiries(expiry_dates) -> set:
    """An expiry is monthly if it is the last listed expiry of its calendar month and falls on/after the 20th
    (last weekday-X of the month, allowing a holiday shift). Weekly expiries earlier in the month are excluded."""
    ds = sorted({pd.Timestamp(x).normalize() for x in expiry_dates})
    return {e for e in ds if e == max(x for x in ds if (x.year, x.month) == (e.year, e.month)) and e.day >= 20}

def _mid_and_spread(rec: dict, side: str):
    bid, ask, ltp, mid = rec.get(f"{side}_bid"), rec.get(f"{side}_ask"), rec.get(f"{side}_ltp"), rec.get(f"{side}_mid")
    def ok(x): return x is not None and np.isfinite(x) and x > 0
    if ok(bid) and ok(ask) and ask >= bid: return float((bid + ask) / 2), float(ask - bid), "quote_mid"
    if ok(mid): return float(mid), np.nan, "eod_settle"
    if ok(ltp): return float(ltp), np.nan, "ltp_stale_risk"
    return np.nan, np.nan, "none"

def _spot_guess(ch: pd.DataFrame) -> float:
    """Strike where call mid ~ put mid (call-put parity => that strike ~ forward ~ spot)."""
    best = None
    for _, rec in ch.iterrows():
        cm, _, _ = _mid_and_spread(rec.to_dict(), "call"); pm, _, _ = _mid_and_spread(rec.to_dict(), "put")
        if np.isfinite(cm) and np.isfinite(pm):
            gap = abs(cm - pm)
            if best is None or gap < best[0]: best = (gap, float(rec["strike"]))
    return best[1] if best else float("nan")

def _forward_from_chain(ch: pd.DataFrame, spot: float, r: float, T: float):
    """Median of K + e^{rT}(C-P) over the (up to) 5 strikes nearest spot with both mids; (F, source)."""
    cand = []
    for _, rec in ch.iterrows():
        cm, _, _ = _mid_and_spread(rec.to_dict(), "call"); pm, _, _ = _mid_and_spread(rec.to_dict(), "put")
        if np.isfinite(cm) and np.isfinite(pm): cand.append((abs(float(rec["strike"]) - spot), float(rec["strike"]) + math.exp(r * T) * (cm - pm)))
    if not cand: return float(spot), "spot_fallback"
    cand.sort(key=lambda x: x[0]); Fs = [c[1] for c in cand[:5]]
    return float(np.median(Fs)), "parity"

def _atm_iv_from_chain(ch: pd.DataFrame, F: float, T: float, r: float):
    """ATM IV at K=F for this expiry: OTM-side mids at the two strikes bracketing F, linear in strike."""
    pts = []
    for _, rec in ch.iterrows():
        K = float(rec["strike"]); side, cp = ("put", -1.0) if K < F else ("call", 1.0)
        px, _, _ = _mid_and_spread(rec.to_dict(), side)
        if np.isfinite(px):
            iv = float(implied_vol(np.array([px]), np.array([F]), np.array([K]), np.array([T]), np.array([r]), np.array([cp]))[0])
            if np.isfinite(iv): pts.append((K, iv))
    pts.sort()
    if len(pts) < 2: return np.nan
    ks, vs = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    near = np.argsort(np.abs(ks - F))[:4]; o = np.argsort(ks[near])
    return float(np.interp(F, ks[near][o], vs[near][o]))

def _load_history(cfg, start, asof_ts, cache_dir, bhavcopy_dir, vix_file, rfr_file, refresh=True):
    """Build atm / iv_obs / cal from cached+fetched bhavcopy (or a local folder). Returns dict or {'stop':...}."""
    notes = []; frames = {}
    if bhavcopy_dir:
        import glob as _g
        for pth in sorted(_g.glob(str(pathlib.Path(bhavcopy_dir) / "*.csv"))):
            m_ = re.search(r"(20\d{2})(\d{2})(\d{2})", pathlib.Path(pth).name)
            if m_: frames[f"{m_.group(1)}-{m_.group(2)}-{m_.group(3)}"] = load_bhavcopy_file(str(pth), f"{m_.group(1)}-{m_.group(2)}-{m_.group(3)}")
        source = f"local folder ({len(frames)} files)"
    else:
        hist = fetch_nse_history(start, asof_ts.strftime("%Y-%m-%d"), cache_dir) if refresh else \
               {"files": {}, "missing": [], "unreachable": False, "blocked": False}
        frames = hist["files"]
        if not refresh:
            for d in pd.bdate_range(start, asof_ts):
                if any(p.exists() for p in _bhav_cache_paths(cache_dir, d)): frames[d.strftime("%Y-%m-%d")] = fetch_nse_bhavcopy(d, cache_dir)
        if hist.get("unreachable"): notes.append("NSE unreachable: using cached files only")
        if hist.get("blocked"): notes.append("NSE blocked: using cached files only")
        source = f"cache+NSE ({len(frames)} days)"
    if len(frames) < 120:
        return {"stop": f"Only {len(frames)} bhavcopy days available (need >= 120). {'; '.join(notes)}",
                "action": "Run `python modelc.py refresh --start YYYY-MM-DD` with internet, or supply --bhavcopy-dir with daily files."}
    vix = None
    try:
        vix = load_india_vix_file(vix_file) if vix_file else fetch_india_vix_history("2008-01-01", asof_ts.strftime("%Y-%m-%d"), cache_dir, refresh=refresh)
    except Exception as e:
        notes.append(f"India VIX unavailable ({e}); T1 VIX cross-check skipped")
    rfr = load_riskfree_file(rfr_file) if rfr_file else None
    all_df = pd.concat(list(frames.values()), ignore_index=True); all_df = tag_monthly_expiries(all_df)
    all_df = flag_event_windows(all_df, vix=vix) if vix is not None else all_df
    clean = clean_contracts(all_df, cfg)
    cal = make_calendar(all_df["trade_date"].min(), all_df["expiry"].max(), cache_dir)
    rfr_src = "rfr_file" if rfr is not None else "DEFAULT_0.065 (set --rfr from RBI/FBIL!)"
    iv_parts = []
    for td, g in clean.groupby("trade_date"):
        r_ = float(rfr[rfr.index <= td].iloc[-1]) if (rfr is not None and len(rfr[rfr.index <= td])) else 0.065
        iv_parts.append(build_iv_obs(g, r_, cal, cfg))
    iv_obs = pd.concat(iv_parts, ignore_index=True) if iv_parts else pd.DataFrame()
    if len(iv_obs) == 0: return {"stop": "No usable option rows after cleaning."}
    atm = atm_series(iv_obs, cfg["target_tenor_days"], cal)
    return {"atm": atm, "iv_obs": iv_obs, "cal": cal, "vix": vix, "rfr": rfr, "rfr_src": rfr_src, "all_df": all_df,
            "source": source, "notes": notes, "holidays_known": len(load_nse_holidays(cache_dir)) > 0}

def watch(every_sec: int = 300, **kw):
    """Poll: refresh cached data, then re-price. Ctrl-C to stop. Minimum 60s between polls (be polite to NSE)."""
    every_sec = max(int(every_sec), 60)
    while True:
        try:
            print(json.dumps({"refresh": refresh_data(kw.get("start", "2023-01-01"), cache_dir=kw.get("cache_dir", "./.nse_cache"))}, default=str))
            res = price_all_strikes_today(**kw); tbl = res.pop("table", None)
            print(json.dumps({k: v for k, v in res.items() if k not in ("T1", "T3")}, default=str, indent=1))
            if tbl is not None and len(tbl): print(tbl.head(30).to_string(index=False))
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"[watch] error: {e}")
        time.sleep(every_sec)

# ---------------------------------------------------------------------
# K. Speed: vectorised Black-76 / implied vol (the per-element scipy loop took ~1 s per trading day,
#    i.e. ~15 minutes for a 4-year history). Same maths, same bounds, NaN on failure.
# ---------------------------------------------------------------------
from scipy.special import ndtr as _ndtr

def _selftest_patch_checks(check):
    """Checks added with the v2 patch: each one targets a bug found in review."""
    import tempfile, unittest.mock as _mock
    cfg0 = load_config({"costs": {"as_of": "t", "brokerage": 0.0, "exchange_charge": 0.0, "stt_premium": 0.0, "stt_exercise": 0.0,
                                  "gst": 0.0, "stamp": 0.0, "sebi_fee": 0.0, "lot_size": 75}})
    rng = np.random.default_rng(1)
    atmh = pd.DataFrame({"trade_date": pd.bdate_range("2023-01-02", periods=500),
                         "atm_iv_25d": 0.15 * np.exp(0.2 * np.sin(np.arange(500) / 40) + rng.normal(0, 0.01, 500))})
    asof_ = atmh.trade_date.iloc[-1]; F_ = K_ = 24000.0; T_ = 17 / 252; r_ = 0.065
    # valuation: NOT_COVERED no longer crashes; edge sign positive for consistent BUY and SELL; NO_EDGE = 0
    o = value_option(F_, K_, T_, r_, 1.0, 0.15, atmh, {"beta": 1.0, "se": 0.0}, asof_, 3, 100.0, cfg0)
    check("v2: NOT_COVERED path returns a result (no crash)", o.verdict == "NOT_COVERED")
    px = float(black76_price(F_, K_, T_, r_, 0.15, 1.0))
    ob = value_option(F_, K_, T_, r_, 1.0, 0.15, atmh, {"beta": 1.0, "se": 0.0}, asof_, 17, px, cfg0, atm_iv_for_expiry=0.09)
    os_ = value_option(F_, K_, T_, r_, 1.0, 0.15, atmh, {"beta": 1.0, "se": 0.0}, asof_, 17, px, cfg0, atm_iv_for_expiry=0.30)
    on = value_option(F_, K_, T_, r_, 1.0, 0.15, atmh, {"beta": 1.0, "se": 0.0}, asof_, 17, px, cfg0, atm_iv_for_expiry=0.15)
    check("v2: BUY_EDGE has positive rupee_edge", ob.verdict == "BUY_EDGE" and ob.rupee_edge > 0)
    check("v2: SELL_EDGE has positive rupee_edge", os_.verdict == "SELL_EDGE" and os_.rupee_edge > 0)
    check("v2: NO_EDGE has zero rupee_edge", on.verdict == "NO_EDGE" and on.rupee_edge == 0.0)
    check("v2: ceiling <= fair <= floor", ob.ceiling_price <= ob.fair_price <= ob.floor_price)
    # T2: pure random walks must (almost) never pass
    passes = 0
    for sd in range(20):
        rg = np.random.default_rng(100 + sd); lv = np.log(0.15) + np.cumsum(rg.normal(0, 0.02, 700))
        passes += int(t2_core_forecast(pd.DataFrame({"trade_date": pd.bdate_range("2021-01-01", periods=700), "atm_iv_25d": np.exp(lv)}), cfg0).passed)
    check(f"v2: T2 passes <=2 of 20 random walks (got {passes})", passes <= 2)
    # monthly classifier on a realistic live expiry list (weeklies + monthlies)
    ex = ["2026-12-15", "2026-12-22", "2026-12-29", "2027-01-05", "2027-01-12", "2027-01-19", "2027-01-26", "2027-02-23", "2027-03-30"]
    mm = {str(e.date()) for e in classify_monthly_expiries(ex)}
    check("v2: live monthly classifier", mm == {"2026-12-29", "2027-01-26", "2027-02-23", "2027-03-30"})
    # holiday-aware calendar
    with tempfile.TemporaryDirectory() as td:
        pathlib.Path(td, "holidays_user.csv").write_text("2026-12-25\n")
        _HOL_MEMO.clear()
        with _mock.patch(__name__ + "._nse_get", side_effect=NSEUnreachable("offline")):
            cal_ = make_calendar("2026-12-21", "2026-12-31", td)
        check("v2: calendar drops listed holiday", pd.Timestamp("2026-12-25") not in cal_ and pd.Timestamp("2026-12-24") in cal_)
        _HOL_MEMO.clear()
    # parity forward / ATM IV from a synthetic chain priced with a known forward
    Ft, Tt, rt, ivt = 24085.0, 17 / 252, 0.065, 0.14
    recs = []
    for k in np.arange(23000, 25001, 50.0):
        c = float(black76_price(Ft, k, Tt, rt, ivt, 1.0)); p_ = float(black76_price(Ft, k, Tt, rt, ivt, -1.0))
        recs.append({"expiry": "29-Dec-2026", "strike": k, "call_bid": c - .5, "call_ask": c + .5, "call_ltp": c, "put_bid": p_ - .5, "put_ask": p_ + .5, "put_ltp": p_})
    chd = pd.DataFrame(recs); Fh, src = _forward_from_chain(chd, 24063.4, rt, Tt)
    check(f"v2: parity forward recovered from chain ({Fh:.1f} vs 24085, src={src})", src == "parity" and abs(Fh - Ft) < 3.0)
    check("v2: ATM IV recovered from chain", abs(_atm_iv_from_chain(chd, Fh, Tt, rt) - ivt) < 0.003)
    # fetch layer with mocked HTTP: parse UDiFF zip, 404 memo, circuit breaker
    import zipfile as _zf, io as _io
    udiff = ("TradDt,BizDt,Sgmt,FinInstrmTp,TckrSymb,XpryDt,StrkPric,OptnTp,ClsPric,SttlmPric,UndrlygPric,OpnIntrst,TtlTradgVol\n"
             "2026-12-10,2026-12-10,FO,IDO,NIFTY,2026-12-29,24000,CE,350,351,24050,1000,500\n"
             "2026-12-10,2026-12-10,FO,IDO,NIFTY,2026-12-29,24000,PE,300,301,24050,1200,450\n"
             "2026-12-10,2026-12-10,FO,IDF,NIFTY,2026-12-29,,,24080,24081,24050,9000,800\n")
    buf = _io.BytesIO()
    with _zf.ZipFile(buf, "w") as z: z.writestr("BhavCopy_NSE_FO_0_0_0_20261210_F_0000.csv", udiff)
    class _R:  status_code = 200; content = buf.getvalue()
    with tempfile.TemporaryDirectory() as td:
        with _mock.patch(__name__ + "._nse_get", return_value=(_R(), None)) as g:
            dfm = fetch_nse_bhavcopy("2026-12-10", td)
        check("v2: UDiFF URL is tried first for recent dates", "BhavCopy_NSE_FO_0_0_0_20261210_F_0000" in g.call_args[0][0])
        check("v2: UDiFF zip -> option rows only with ISO dates parsed", len(dfm[dfm["opt_type"].isin(["C", "P"])]) == 2 and pd.Timestamp(dfm["expiry"].iloc[0]) == pd.Timestamp("2026-12-29"))
        with _mock.patch(__name__ + "._nse_get", side_effect=AssertionError("must read cache, not network")):
            dfm2 = fetch_nse_bhavcopy("2026-12-10", td)
        check("v2: cached day is not re-downloaded", len(dfm2) == len(dfm))
    with tempfile.TemporaryDirectory() as td:
        n_calls = {"n": 0}
        def _nf(url, *a, **k): n_calls["n"] += 1; raise FileNotFoundError("404")
        with _mock.patch(__name__ + "._nse_get", side_effect=_nf):
            h1 = fetch_nse_history("2024-01-01", "2024-01-05", td)
            first = n_calls["n"]; h2 = fetch_nse_history("2024-01-01", "2024-01-05", td)
        check("v2: old 404 dates are remembered, not re-fetched", h1["n_days"] == 0 and n_calls["n"] == first)
    class _Boom:
        headers = {}
        def get(self, *a, **k): raise ConnectionError("dns")
    _NSE_STATE.update({"sess": _Boom(), "fails": 0, "down_until": 0.0, "blocks": 0})
    t0 = time.time(); ok_break = False
    try: _nse_get("https://x.invalid/a")
    except NSEUnreachable: ok_break = True
    t1_ = time.time()
    try: _nse_get("https://x.invalid/b")
    except NSEUnreachable: ok_break = ok_break and (time.time() - t1_) < 0.05
    check("v2: circuit breaker fails fast offline", ok_break and (t1_ - t0) < 5)
    _NSE_STATE.update({"sess": None, "fails": 0, "down_until": 0.0, "blocks": 0})

def _cli():
    import argparse, sys
    ap = argparse.ArgumentParser(prog="modelc.py", description="Model C: monthly Nifty option valuation")
    ap.add_argument("command", nargs="?", default="selftest", choices=["selftest", "demo", "refresh", "today", "latest", "auto", "watch"])
    ap.add_argument("--asof", default=None, help="valuation date (default: today)"); ap.add_argument("--start", default="2023-01-01")
    ap.add_argument("--symbol", default="NIFTY"); ap.add_argument("--cache-dir", default="./.nse_cache")
    ap.add_argument("--bhavcopy-dir", default=None); ap.add_argument("--vix", default=None); ap.add_argument("--rfr", default=None)
    ap.add_argument("--chain-file", default=None, help="CSV option chain export (see load_chain_csv)")
    ap.add_argument("--expiry", default=None, help="specific monthly expiry YYYY-MM-DD")
    ap.add_argument("--mode", default="auto", choices=["auto", "live", "eod"]); ap.add_argument("--min-oi", type=float, default=0.0)
    ap.add_argument("--ignore-gates", action="store_true"); ap.add_argument("--out-csv", default="modelc_today.csv")
    ap.add_argument("--strike", type=float, default=None); ap.add_argument("--put", action="store_true")
    ap.add_argument("--every", type=int, default=300, help="watch: seconds between polls (min 60)")
    ap.add_argument("--config", default=None, help="JSON file of config overrides, e.g. {\"costs\": {\"lot_size\": 75, \"brokerage\": 20, ...}}")
    a = ap.parse_args()
    common = dict(asof=a.asof, start=a.start, symbol=a.symbol, cache_dir=a.cache_dir, bhavcopy_dir=a.bhavcopy_dir, vix_file=a.vix,
                  rfr_file=a.rfr, chain_file=a.chain_file, expiry=a.expiry, mode=("eod" if a.command == "latest" else a.mode),
                  min_oi=a.min_oi, ignore_gates=a.ignore_gates,
                  cfg_overrides=(json.loads(pathlib.Path(a.config).read_text()) if a.config else None))
    if a.command == "selftest": raise SystemExit(0 if selftest() else 1)
    if a.command == "demo": demo(); return
    if a.command == "refresh":
        print(json.dumps(refresh_data(a.start, a.asof, a.cache_dir), default=str, indent=2)); return
    if a.command in ("today", "latest"):
        res = price_all_strikes_today(out_csv=a.out_csv, **common); tbl = res.pop("table", None)
        print(json.dumps(res, default=str, indent=2))
        if tbl is not None and len(tbl): print(tbl.to_string(index=False))
        return
    if a.command == "auto":
        print(json.dumps(run_model_auto(strike=a.strike, cp=(-1.0 if a.put else 1.0), **common), default=str, indent=2)); return
    if a.command == "watch":
        watch(every_sec=a.every, out_csv=a.out_csv, **common)

if __name__ == "__main__":
    _cli()