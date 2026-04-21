"""
SMC model backtest for EURUSD (Python script version).
Converted from Colab-style notebook into runnable .py.
"""

import warnings
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from matplotlib.patches import Rectangle

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG
# ============================================================

SYMBOL = "EURUSD=X"
TZ = "Europe/Warsaw"

DOWNLOAD_DAYS = 59
BACKTEST_DAYS = 55

TRADE_START = "08:00"
TRADE_END = "21:00"

ASIA_START = "02:00"
ASIA_END = "06:00"
FRANKFURT_START = "08:00"
FRANKFURT_END = "09:00"
LONDON_START = "09:00"
LONDON_END = "11:00"
NY_START = "14:00"
NY_END = "17:00"

ACCOUNT_SIZE = 5000.0
RISK_PCT = 0.01
RISK_USD = ACCOUNT_SIZE * RISK_PCT

# Blueberry-like evaluation assumptions
PHASE1_TARGET = 0.10
PHASE2_TARGET = 0.05
MAX_DAILY_DD = 0.05
MAX_TOTAL_DD = 0.10
MIN_ACTIVE_DAYS = 3
ACTIVE_DAY_PCT = 0.005

POINT = 0.00001
ENTRY_BUFFER_POINTS = 10
SL_BUFFER_POINTS = 20
TP_BUFFER_POINTS = 10

DECISION_WINDOW_BARS = 7
BOS_LOOKBACK_BARS = 10
MAX_RETEST_BARS = 36
MAX_TRADE_BARS = 144
MIN_RR = 1.0

SKIP_RED_NEWS = True
NEWS_COUNTRIES = ["united states", "euro zone", "germany"]

NUM_CHARTS = 2


# ============================================================
# HELPERS
# ============================================================

def p(points: int) -> float:
    return points * POINT


def fx(x: float) -> float:
    return float(np.round(x, 5))


def hhmm(s: str) -> tuple[int, int]:
    h, m = map(int, s.split(":"))
    return h, m


def in_window(ts: pd.Timestamp, start_s: str, end_s: str) -> bool:
    sh, sm = hhmm(start_s)
    eh, em = hhmm(end_s)

    t = ts.timetz().replace(tzinfo=None)
    start_t = pd.Timestamp(2000, 1, 1, sh, sm).time()
    end_t = pd.Timestamp(2000, 1, 1, eh, em).time()
    return start_t <= t <= end_t


def session_name(ts: pd.Timestamp) -> str:
    if in_window(ts, ASIA_START, ASIA_END):
        return "Asia"
    if in_window(ts, FRANKFURT_START, FRANKFURT_END):
        return "Frankfurt"
    if in_window(ts, LONDON_START, LONDON_END):
        return "London"
    if in_window(ts, NY_START, NY_END):
        return "NewYork"
    return "Other"


# ============================================================
# DATA DOWNLOAD
# ============================================================

def download_5m_data() -> pd.DataFrame:
    end_utc = datetime.now(ZoneInfo("UTC"))
    start_utc = end_utc - timedelta(days=DOWNLOAD_DAYS)

    print(f"Downloading 5m data for {SYMBOL}...")
    df = yf.download(
        SYMBOL,
        interval="5m",
        start=start_utc,
        end=end_utc,
        progress=False,
        auto_adjust=False
    )

    if df.empty:
        raise ValueError("Yahoo returned no 5m data.")

    df = df.reset_index()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]

    time_col = None
    for c in df.columns:
        if str(c).lower() in ["datetime", "date", "timestamp"]:
            time_col = c
            break
    if time_col is None:
        time_col = df.columns[0]

    df.rename(columns={time_col: "time"}, inplace=True)
    df = df[["time", "Open", "High", "Low", "Close", "Volume"]].copy()
    df.columns = ["time", "open", "high", "low", "close", "volume"]

    df["time"] = pd.to_datetime(df["time"], utc=True)
    df["time"] = df["time"].dt.tz_convert(TZ)

    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    cutoff = df["time"].max() - pd.Timedelta(days=BACKTEST_DAYS)
    df = df[df["time"] >= cutoff].reset_index(drop=True)

    return df


def resample_ohlc(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    out = (
        df.set_index("time")
        .resample(rule, label="right", closed="right")
        .agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum"
        })
        .dropna()
        .reset_index()
    )
    return out


# ============================================================
# 3-BAR FRACTALS
# ============================================================

def add_fractals_3bar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["fractal_high"] = False
    df["fractal_low"] = False

    for i in range(1, len(df) - 1):
        left_high = df.loc[i - 1, "high"]
        mid_high = df.loc[i, "high"]
        right_high = df.loc[i + 1, "high"]

        left_low = df.loc[i - 1, "low"]
        mid_low = df.loc[i, "low"]
        right_low = df.loc[i + 1, "low"]

        if mid_high > left_high and mid_high > right_high:
            df.loc[i, "fractal_high"] = True

        if mid_low < left_low and mid_low < right_low:
            df.loc[i, "fractal_low"] = True

    df["fractal_high_price"] = np.where(df["fractal_high"], df["high"], np.nan)
    df["fractal_low_price"] = np.where(df["fractal_low"], df["low"], np.nan)
    return df


# ============================================================
# RED NEWS FILTER
# ============================================================

def load_red_news_skip_days(start_date, end_date):
    if not SKIP_RED_NEWS:
        return set(), pd.DataFrame()

    try:
        import investpy

        news = investpy.economic_calendar(
            from_date=start_date.strftime("%d/%m/%Y"),
            to_date=end_date.strftime("%d/%m/%Y"),
            countries=NEWS_COUNTRIES,
            importances=["high"]
        )

        if news is None or len(news) == 0:
            return set(), pd.DataFrame()

        news = news.copy()
        news.columns = [str(c).strip().lower() for c in news.columns]

        if "date" not in news.columns or "time" not in news.columns:
            return set(), pd.DataFrame()

        def parse_dt(row):
            try:
                d = pd.to_datetime(row["date"]).date()
                t = str(row["time"]).strip()
                if t.lower() in ["all day", "tentative", "nan", "none", ""]:
                    return pd.NaT
                hh, mm = map(int, t.split(":"))
                return pd.Timestamp(d.year, d.month, d.day, hh, mm, tz=TZ)
            except Exception:
                return pd.NaT

        news["dt"] = news.apply(parse_dt, axis=1)
        news = news.dropna(subset=["dt"]).reset_index(drop=True)
        news = news[news["dt"].apply(lambda x: in_window(x, TRADE_START, TRADE_END))]

        skip_days = set(news["dt"].dt.date.tolist())
        return skip_days, news

    except Exception as e:
        print(f"Could not load economic calendar: {e}")
        print("Backtest will run without red news filter.")
        return set(), pd.DataFrame()


# ============================================================
# M15 SWEEP
# ============================================================

def build_m15_sweeps(m15: pd.DataFrame) -> pd.DataFrame:
    sweeps = []
    last_fractal_high_idx = None
    last_fractal_low_idx = None

    for i in range(len(m15)):
        row = m15.loc[i]

        if last_fractal_low_idx is not None:
            swept_level = float(m15.loc[last_fractal_low_idx, "low"])
            if row["low"] < swept_level and row["close"] > swept_level:
                sweeps.append({
                    "type": "long",
                    "sweep_time": row["time"],
                    "sweep_price": fx(swept_level),
                    "sweep_extreme": fx(row["low"]),
                    "ref_fractal_time": m15.loc[last_fractal_low_idx, "time"],
                    "ref_fractal_price": fx(swept_level)
                })

        if last_fractal_high_idx is not None:
            swept_level = float(m15.loc[last_fractal_high_idx, "high"])
            if row["high"] > swept_level and row["close"] < swept_level:
                sweeps.append({
                    "type": "short",
                    "sweep_time": row["time"],
                    "sweep_price": fx(swept_level),
                    "sweep_extreme": fx(row["high"]),
                    "ref_fractal_time": m15.loc[last_fractal_high_idx, "time"],
                    "ref_fractal_price": fx(swept_level)
                })

        if row["fractal_high"]:
            last_fractal_high_idx = i
        if row["fractal_low"]:
            last_fractal_low_idx = i

    if len(sweeps) == 0:
        return pd.DataFrame()

    sweeps = pd.DataFrame(sweeps).sort_values("sweep_time").reset_index(drop=True)
    sweeps = sweeps.drop_duplicates(subset=["sweep_time", "type"], keep="last").reset_index(drop=True)
    return sweeps


# ============================================================
# CLEAN BOS M5 WITHIN DECISION WINDOW
# ============================================================

def detect_clean_bos_m5(m5: pd.DataFrame, sweep_row: pd.Series, decision_window_bars=DECISION_WINDOW_BARS):
    direction = sweep_row["type"]
    sweep_time = sweep_row["sweep_time"]

    pre_sweep = m5[m5["time"] < sweep_time].copy().reset_index(drop=True)
    if len(pre_sweep) < BOS_LOOKBACK_BARS:
        return None
    pre_sweep = pre_sweep.iloc[-BOS_LOOKBACK_BARS:]

    bos_level = fx(pre_sweep["high"].max()) if direction == "long" else fx(pre_sweep["low"].min())

    sub = m5[m5["time"] > sweep_time].copy().reset_index(drop=True)
    if len(sub) < 2:
        return None
    sub = sub.iloc[:decision_window_bars].copy()
    if len(sub) < 2:
        return None

    for i in range(len(sub) - 1):
        row = sub.loc[i]
        nxt = sub.loc[i + 1]
        if direction == "long":
            cond = row["close"] > bos_level and nxt["close"] > bos_level
        else:
            cond = row["close"] < bos_level and nxt["close"] < bos_level

        if cond:
            return {
                "bos_time": nxt["time"],
                "bos_price": fx(bos_level),
                "bos_swing_time": sweep_time,
                "bos_first_close_time": row["time"],
                "bos_second_close_time": nxt["time"],
                "decision_window_used": i + 2
            }
    return None


# ============================================================
# M30 TARGET
# ============================================================

def first_m30_target(m30: pd.DataFrame, direction: str, after_time: pd.Timestamp):
    sub = m30[m30["time"] > after_time].copy().reset_index(drop=True)
    if sub.empty:
        return None

    for _, row in sub.iterrows():
        if direction == "long" and row["fractal_high"]:
            return fx(row["high"])
        if direction == "short" and row["fractal_low"]:
            return fx(row["low"])
    return None


# ============================================================
# BUILD TRADE
# ============================================================

def build_trade(m5: pd.DataFrame, m30: pd.DataFrame, sweep_row: pd.Series, bos: dict):
    direction = sweep_row["type"]
    bos_time = bos["bos_time"]
    bos_price = fx(bos["bos_price"])

    entry_price = fx(bos_price + p(ENTRY_BUFFER_POINTS)) if direction == "long" else fx(bos_price - p(ENTRY_BUFFER_POINTS))

    future = m5[m5["time"] > bos_time].copy().reset_index(drop=True).iloc[:MAX_RETEST_BARS]
    if future.empty:
        return None

    entry_time = None
    for _, row in future.iterrows():
        if row["low"] <= entry_price <= row["high"]:
            entry_time = row["time"]
            break
    if entry_time is None:
        return None

    real_sweep_extreme = fx(sweep_row["sweep_extreme"])
    real_sweep_extreme_time = sweep_row["sweep_time"]

    stop_price = fx(real_sweep_extreme - p(SL_BUFFER_POINTS)) if direction == "long" else fx(real_sweep_extreme + p(SL_BUFFER_POINTS))
    risk = abs(entry_price - stop_price)
    if risk <= 0:
        return None

    target_fractal = first_m30_target(m30, direction, entry_time)
    if target_fractal is None:
        return None

    take_price = fx(target_fractal - p(TP_BUFFER_POINTS)) if direction == "long" else fx(target_fractal + p(TP_BUFFER_POINTS))

    if direction == "long":
        if not (stop_price < entry_price < take_price):
            return None
        reward = take_price - entry_price
    else:
        if not (take_price < entry_price < stop_price):
            return None
        reward = entry_price - take_price

    rr_planned = reward / risk
    if not np.isfinite(rr_planned) or rr_planned < MIN_RR:
        return None

    units = RISK_USD / risk
    if units <= 0 or not np.isfinite(units):
        return None

    trade_bars = m5[m5["time"] >= entry_time].copy().reset_index(drop=True).iloc[:MAX_TRADE_BARS]
    if trade_bars.empty:
        return None

    exit_time, exit_price, result = None, None, None
    for _, row in trade_bars.iterrows():
        hi = row["high"]
        lo = row["low"]

        if direction == "long":
            sl_hit = lo <= stop_price
            tp_hit = hi >= take_price
        else:
            sl_hit = hi >= stop_price
            tp_hit = lo <= take_price

        if sl_hit and tp_hit:
            exit_time = row["time"]
            exit_price = stop_price
            result = "SL"
            break
        if sl_hit:
            exit_time = row["time"]
            exit_price = stop_price
            result = "SL"
            break
        if tp_hit:
            exit_time = row["time"]
            exit_price = take_price
            result = "TP"
            break

    if exit_time is None:
        last = trade_bars.iloc[-1]
        exit_time = last["time"]
        exit_price = fx(last["close"])
        result = "TIME"

    pnl_usd = (exit_price - entry_price) * units if direction == "long" else (entry_price - exit_price) * units
    rr_realized = pnl_usd / RISK_USD

    if result == "SL" and rr_realized < -1.02:
        pnl_usd = -RISK_USD
        rr_realized = -1.0
        exit_price = stop_price

    return {
        "direction": direction,
        "session": session_name(entry_time),
        "sweep_time": sweep_row["sweep_time"],
        "sweep_price": fx(sweep_row["sweep_price"]),
        "sweep_extreme": real_sweep_extreme,
        "sweep_extreme_time": real_sweep_extreme_time,
        "bos_time": bos_time,
        "bos_price": bos_price,
        "decision_window_used": bos["decision_window_used"],
        "entry_time": entry_time,
        "entry_price": entry_price,
        "stop_price": stop_price,
        "take_price": take_price,
        "exit_time": exit_time,
        "exit_price": exit_price,
        "risk_usd": round(RISK_USD, 2),
        "pnl_usd": round(pnl_usd, 2),
        "rr_planned": round(rr_planned, 2),
        "rr_realized": round(rr_realized, 2),
        "result": result
    }


# ============================================================
# GENERATE ALL TRADES
# ============================================================

def generate_trades(m5: pd.DataFrame, m15: pd.DataFrame, m30: pd.DataFrame, skip_days: set):
    sweeps = build_m15_sweeps(m15)
    if sweeps.empty:
        return pd.DataFrame(), sweeps

    trades = []
    traded_days = set()
    sweeps = sweeps.sort_values("sweep_time").reset_index(drop=True)

    for _, sw in sweeps.iterrows():
        day = sw["sweep_time"].date()
        if day in traded_days:
            continue
        if day in skip_days:
            continue
        if not in_window(sw["sweep_time"], TRADE_START, TRADE_END):
            continue

        bos = detect_clean_bos_m5(m5=m5, sweep_row=sw, decision_window_bars=DECISION_WINDOW_BARS)
        if bos is None:
            continue
        if not in_window(bos["bos_time"], TRADE_START, TRADE_END):
            continue

        tr = build_trade(m5, m30, sw, bos)
        if tr is None:
            continue
        if not in_window(tr["entry_time"], TRADE_START, TRADE_END):
            continue

        trades.append(tr)
        traded_days.add(day)

    if len(trades) == 0:
        return pd.DataFrame(), sweeps

    trades = pd.DataFrame(trades).sort_values("entry_time").reset_index(drop=True)
    return trades, sweeps


# ============================================================
# PHASE EVALUATION
# ============================================================

def eval_phase(trades: pd.DataFrame, start_balance: float, target_pct: float):
    if trades.empty:
        return {
            "status": "NO_TRADES",
            "passed": False,
            "failed": False,
            "days_to_pass": None,
            "pass_idx": None
        }

    balance = start_balance
    target_usd = start_balance * target_pct
    max_daily_loss = start_balance * MAX_DAILY_DD
    total_floor = start_balance * (1 - MAX_TOTAL_DD)

    active_days = set()
    phase_pnl = 0.0
    start_day = trades.iloc[0]["entry_time"].date()
    daily_pnl = {}

    for i, row in trades.iterrows():
        pnl = row["pnl_usd"]
        d = row["entry_time"].date()

        daily_pnl[d] = daily_pnl.get(d, 0.0) + pnl
        if daily_pnl[d] < -max_daily_loss:
            return {"status": "FAILED_DAILY_DD", "passed": False, "failed": True, "days_to_pass": None, "pass_idx": None}

        balance += pnl
        phase_pnl += pnl
        if balance <= total_floor:
            return {"status": "FAILED_TOTAL_DD", "passed": False, "failed": True, "days_to_pass": None, "pass_idx": None}

        if pnl >= start_balance * ACTIVE_DAY_PCT:
            active_days.add(d)

        if phase_pnl >= target_usd and len(active_days) >= MIN_ACTIVE_DAYS:
            return {
                "status": "PASSED",
                "passed": True,
                "failed": False,
                "days_to_pass": (d - start_day).days + 1,
                "pass_idx": i
            }

    return {"status": "NOT_PASSED", "passed": False, "failed": False, "days_to_pass": None, "pass_idx": None}


def eval_blueberry(trades: pd.DataFrame):
    p1 = eval_phase(trades, ACCOUNT_SIZE, PHASE1_TARGET)
    if not p1["passed"]:
        return {"phase1": p1, "phase2": None, "overall": "PHASE_1_NOT_PASSED"}

    phase2_trades = trades.iloc[p1["pass_idx"] + 1:].reset_index(drop=True)
    p2 = eval_phase(phase2_trades, ACCOUNT_SIZE, PHASE2_TARGET)
    overall = "PASSED_BOTH_PHASES" if p2["passed"] else "PHASE_2_NOT_PASSED"
    return {"phase1": p1, "phase2": p2, "overall": overall}


# ============================================================
# STATS
# ============================================================

def make_stats(trades: pd.DataFrame, phase_eval: dict, skip_days: set) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame([{
            "trades_total": 0,
            "wr_pct": 0.0,
            "avg_rr": 0.0,
            "net_pnl_usd": 0.0,
            "red_news_skipped_days": len(skip_days),
            "phase1": phase_eval["phase1"]["status"],
            "phase1_days": None,
            "phase2": None,
            "phase2_days": None,
            "passed_both": "No"
        }])

    wr = (trades["pnl_usd"] > 0).mean() * 100
    avg_rr = trades["rr_realized"].mean()
    net = trades["pnl_usd"].sum()

    p1 = phase_eval["phase1"]
    p2 = phase_eval["phase2"]

    return pd.DataFrame([{
        "trades_total": len(trades),
        "wr_pct": round(wr, 2),
        "avg_rr": round(avg_rr, 2),
        "net_pnl_usd": round(net, 2),
        "red_news_skipped_days": len(skip_days),
        "phase1": p1["status"],
        "phase1_days": p1["days_to_pass"],
        "phase2": None if p2 is None else p2["status"],
        "phase2_days": None if p2 is None else p2["days_to_pass"],
        "passed_both": "Yes" if phase_eval["overall"] == "PASSED_BOTH_PHASES" else "No"
    }])


# ============================================================
# VISUALIZATION
# ============================================================

def plot_candles(ax, df: pd.DataFrame):
    for i, row in df.iterrows():
        x = i
        o, h, l, c = row["open"], row["high"], row["low"], row["close"]
        color = "white" if c >= o else "gray"
        ax.plot([x, x], [l, h], color="black", linewidth=1)

        body_low = min(o, c)
        body_h = max(abs(c - o), 0.00001)
        rect = Rectangle((x - 0.3, body_low), 0.6, body_h, facecolor=color, edgecolor="black", linewidth=0.7)
        ax.add_patch(rect)


def visualize_trade_matplotlib(m5: pd.DataFrame, trade_row: pd.Series, title_suffix=""):
    sub = m5.copy().reset_index(drop=True)
    idx_list = sub.index[sub["time"] == trade_row["entry_time"]].tolist()
    if len(idx_list) == 0:
        return

    idx = idx_list[0]
    left = max(0, idx - 35)
    right = min(len(sub), idx + 45)
    chart = sub.iloc[left:right].copy().reset_index(drop=True)
    if chart.empty:
        return

    fig, ax = plt.subplots(figsize=(16, 7))
    plot_candles(ax, chart)

    entry_x = chart.index[chart["time"] == trade_row["entry_time"]]
    exit_x = chart.index[chart["time"] == trade_row["exit_time"]]
    bos_x = chart.index[chart["time"] == trade_row["bos_time"]]
    sweep_x = chart.index[chart["time"] == trade_row["sweep_time"]]

    entry_x = entry_x[0] if len(entry_x) > 0 else None
    exit_x = exit_x[0] if len(exit_x) > 0 else None
    bos_x = bos_x[0] if len(bos_x) > 0 else 0
    sweep_x = sweep_x[0] if len(sweep_x) > 0 else 0

    ax.axhline(trade_row["sweep_extreme"], linestyle=":", linewidth=1, label=f'Sweep extreme {trade_row["sweep_extreme"]}')
    ax.axhline(trade_row["bos_price"], linestyle="--", linewidth=1, label=f'BOS {trade_row["bos_price"]}')
    ax.axhline(trade_row["entry_price"], linestyle="-", linewidth=1, label=f'Entry {trade_row["entry_price"]}')
    ax.axhline(trade_row["stop_price"], linestyle="-", linewidth=1, label=f'SL {trade_row["stop_price"]}')
    ax.axhline(trade_row["take_price"], linestyle="-", linewidth=1, label=f'TP {trade_row["take_price"]}')

    if entry_x is not None:
        x0, x1 = entry_x, len(chart) - 1
        top_tp = max(trade_row["entry_price"], trade_row["take_price"])
        bot_tp = min(trade_row["entry_price"], trade_row["take_price"])
        ax.add_patch(Rectangle((x0, bot_tp), x1 - x0, top_tp - bot_tp, facecolor="lightblue", alpha=0.25, edgecolor=None))

        top_sl = max(trade_row["entry_price"], trade_row["stop_price"])
        bot_sl = min(trade_row["entry_price"], trade_row["stop_price"])
        ax.add_patch(Rectangle((x0, bot_sl), x1 - x0, top_sl - bot_sl, facecolor="lightcoral", alpha=0.20, edgecolor=None))

        ax.scatter(entry_x, trade_row["entry_price"], s=90, marker="o")
        ax.text(entry_x + 0.5, trade_row["entry_price"], f' Entry {trade_row["entry_price"]}', fontsize=10)

    if exit_x is not None:
        ax.scatter(exit_x, trade_row["exit_price"], s=90, marker="x")

    ax.text(bos_x + 0.5, trade_row["bos_price"], f' BOS {trade_row["bos_price"]}', fontsize=10)
    ax.text(sweep_x + 0.5, trade_row["sweep_extreme"], f' Sweep {trade_row["sweep_extreme"]}', fontsize=10)
    ax.text(2, trade_row["stop_price"], f' SL {trade_row["stop_price"]}', fontsize=10)
    ax.text(2, trade_row["take_price"], f' TP {trade_row["take_price"]}', fontsize=10)

    step = max(1, len(chart) // 10)
    xticks = list(range(0, len(chart), step))
    xlabels = [chart.loc[i, "time"].strftime("%m-%d %H:%M") for i in xticks]
    ax.set_xticks(xticks)
    ax.set_xticklabels(xlabels, rotation=45, ha="right")

    ax.set_title(
        f'{trade_row["direction"].upper()} | {trade_row["result"]} | '
        f'SweepExtreme={trade_row["sweep_extreme"]} | BOS={trade_row["bos_price"]} | '
        f'Entry={trade_row["entry_price"]} | SL={trade_row["stop_price"]} | TP={trade_row["take_price"]} | '
        f'BOS window={trade_row["decision_window_used"]}/{DECISION_WINDOW_BARS} {title_suffix}'
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.show()


# ============================================================
# MAIN BACKTEST
# ============================================================

def run_backtest():
    m5 = download_5m_data()
    m5 = add_fractals_3bar(m5)

    m15 = resample_ohlc(m5, "15min")
    m30 = resample_ohlc(m5, "30min")
    m15 = add_fractals_3bar(m15)
    m30 = add_fractals_3bar(m30)

    start_date = m5["time"].min().date()
    end_date = m5["time"].max().date()
    skip_days, news_df = load_red_news_skip_days(start_date, end_date)

    trades, sweeps = generate_trades(m5, m15, m30, skip_days)
    phase_eval = eval_blueberry(trades)
    stats = make_stats(trades, phase_eval, skip_days)

    print("\n" + "=" * 80)
    print("STATS")
    print("=" * 80)
    print(stats.to_string(index=False))

    print("\n" + "=" * 80)
    print("TRADES")
    print("=" * 80)
    if trades.empty:
        print("No trades found.")
    else:
        out = trades.copy()
        for c in ["entry_time", "sweep_time", "bos_time", "exit_time"]:
            out[c] = out[c].astype(str)
        print(out.to_string(index=False))

    if SKIP_RED_NEWS:
        print("\n" + "=" * 80)
        print("SKIPPED DAYS (RED NEWS)")
        print("=" * 80)
        print("None" if len(skip_days) == 0 else sorted(list(skip_days)))

    if not trades.empty:
        print("\n" + "=" * 80)
        print("VISUALIZATION")
        print("=" * 80)

        shown = []
        longs = trades[trades["direction"] == "long"]
        shorts = trades[trades["direction"] == "short"]
        if not longs.empty:
            shown.append(longs.iloc[0])
        if not shorts.empty:
            shown.append(shorts.iloc[0])

        if len(shown) < NUM_CHARTS:
            for _, row in trades.iterrows():
                already = any(row["entry_time"] == x["entry_time"] for x in shown)
                if not already:
                    shown.append(row)
                if len(shown) >= NUM_CHARTS:
                    break

        for i, tr in enumerate(shown[:NUM_CHARTS], 1):
            visualize_trade_matplotlib(m5, tr, title_suffix=f"| Chart #{i}")

    return {
        "m5": m5,
        "m15": m15,
        "m30": m30,
        "sweeps": sweeps,
        "trades": trades,
        "stats": stats,
        "phase_eval": phase_eval,
        "news_df": news_df,
    }


if __name__ == "__main__":
    run_backtest()
