
import os
import sys
import csv
import json
import time
import math
import asyncio
import logging
import subprocess
import re

from pathlib import Path
from datetime import datetime, timezone
from urllib.parse import urlencode
from urllib.request import urlopen


# ============================================================
# MP BREAKOUT RETEST V3.0
# MOCK TRADING ONLY
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("MP_V3")

STRATEGY_NAME = "MP Breakout Retest V3.0"

STATE = Path("momentum_mock_state.json")
MOCK = Path("momentum_mock_trades.csv")
BT_LOG = Path("momentum_backtest.log")
BT_RESULT = Path("momentum_backtest_results.json")
BT_TRADES = Path("momentum_backtest_trades.csv")
BT_COMPARE = Path("momentum_backtest_comparison.csv")

DEFAULT_COINS = [
    "BTC-USDT",
    "ETH-USDT",
    "SOL-USDT",
    "XRP-USDT",
    "ADA-USDT",
    "DOGE-USDT",
    "LINK-USDT",
    "AVAX-USDT",
    "LTC-USDT",
    "DOT-USDT",
]

FEE = 0.001
SLIP = 0.0002
HALF_SPREAD = 0.0002
COST = HALF_SPREAD + SLIP

HOLD = 3600
WARMUP = 4 * 86400

VARIANTS = [
    # Name, hold minutes, trail ride, volume, BTC filter
    ("cooldown15", 60, False, 0, False),
    ("retest60", 60, False, 1.10, False),
    ("retest120", 120, False, 1.10, False),
    ("retest_ride", 120, True, 1.10, False),
    ("retest_volume", 120, True, 1.35, False),
    ("retest_btc", 120, True, 1.35, True),
]

BT_FIELDS = [
    "time", "symbol", "setup",
    "entry_time", "exit_time",
    "entry", "exit", "stake",
    "initial_stop", "final_stop",
    "highest", "lowest",
    "mfe_pct", "mae_pct",
    "duration_min", "gross_pnl",
    "fees", "net_pnl", "reason",
    "trail_active", "variant", "period"
]

MOCK_FIELDS = [
    x for x in BT_FIELDS
    if x not in ("variant", "period")
] + ["trade_id"]


# ============================================================
# STORAGE
# ============================================================

def stamp(t=None):
    return datetime.fromtimestamp(
        time.time() if t is None else t,
        timezone.utc
    ).isoformat()


def atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8"
    )
    tmp.replace(path)


def atomic_csv(path, rows, fields):
    tmp = path.with_suffix(".tmp")

    with tmp.open(
        "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()
        writer.writerows(rows)

    tmp.replace(path)


def read_csv(path):
    if not path.exists():
        return []

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:

        return list(csv.DictReader(f))


def ensure_log():
    if not MOCK.exists() or not MOCK.stat().st_size:

        with MOCK.open(
            "w", newline="", encoding="utf-8"
        ) as f:

            csv.writer(f).writerow(MOCK_FIELDS)

        return

    with MOCK.open(
        newline="", encoding="utf-8-sig"
    ) as f:

        old = next(csv.reader(f), [])

    if old[:len(MOCK_FIELDS)] == MOCK_FIELDS:
        return

    if not {"symbol", "net_pnl"}.issubset(old):

        raise RuntimeError(
            "Unknown mock CSV schema"
        )

    rows = read_csv(MOCK)

    fields = MOCK_FIELDS + [
        h for h in old
        if h not in MOCK_FIELDS
    ]

    backup = MOCK.with_name(
        MOCK.stem
        + ".before_upgrade_"
        + str(time.time_ns())
        + ".csv"
    )

    backup.write_bytes(MOCK.read_bytes())

    atomic_csv(MOCK, rows, fields)


def append_trade(row):
    with MOCK.open(
        newline="", encoding="utf-8"
    ) as f:

        fields = next(csv.reader(f))

    with MOCK.open(
        "a", newline="", encoding="utf-8"
    ) as f:

        csv.DictWriter(
            f,
            fieldnames=fields
        ).writerow(row)


def metrics(rows):
    vals = [
        float(r["net_pnl"])
        for r in rows
        if r.get("net_pnl") not in (None, "")
    ]

    wins = sum(x > 0 for x in vals)

    return {
        "trades": len(vals),
        "wins": wins,
        "losses": len(vals)-wins,
        "net": sum(vals)
    }


# ============================================================
# PUBLIC KUCOIN API
# ============================================================

def public(endpoint, params):
    url = (
        "https://api.kucoin.com"
        + endpoint
        + "?"
        + urlencode(params)
    )

    with urlopen(url, timeout=10) as r:
        data = json.load(r)

    if (
        data.get("code") != "200000"
        or data.get("data") is None
    ):

        raise RuntimeError(
            str(data)[:150]
        )

    return data["data"]


def candles(symbol, minutes):
    step = minutes * 60
    end = int(time.time())

    timeframe = (
        "1hour" if minutes == 60
        else f"{minutes}min"
    )

    raw = public(
        "/api/v1/market/candles",
        {
            "symbol": symbol,
            "type": timeframe,
            "startAt": end-step*112,
            "endAt": end
        }
    )

    result = {}

    for x in raw:
        t = int(x[0])
        o, c, h, l, v = map(float, x[1:6])

        if (
            t+step <= end
            and all(
                math.isfinite(z)
                for z in (o,c,h,l,v)
            )
            and 0 < l <= min(o,c)
            <= max(o,c) <= h
            and v >= 0
        ):

            result[t] = (
                t,o,h,l,c,v
            )

    return sorted(
        result.values()
    )[-100:]


def ticker(symbol):
    d = public(
        "/api/v1/market/orderbook/level1",
        {"symbol": symbol}
    )

    bid = float(d["bestBid"])
    ask = float(d["bestAsk"])

    if not (
        math.isfinite(bid)
        and math.isfinite(ask)
        and 0 < bid <= ask
    ):

        raise RuntimeError(
            "Invalid bid/ask"
        )

    return bid, ask


def normalize_symbol(s):
    s = s.upper().replace("/", "-")

    if s.endswith("USDT") and "-" not in s:
        s = s[:-4] + "-USDT"

    if "-" not in s:
        s += "-USDT"

    if not re.fullmatch(
        r"[A-Z0-9]{1,15}-USDT",
        s
    ):

        raise ValueError("Ogiltig coin")

    return s


# ============================================================
# INDICATORS
# ============================================================

def ema(values, period):
    if len(values) < period:
        return None

    value = sum(
        values[:period]
    )/period

    for x in values[period:]:

        value += (
            x-value
        )*2/(period+1)

    return value


def ema_series(bars, period):
    result = [None]*len(bars)

    if len(bars) < period:
        return result

    value = sum(
        c[4] for c in bars[:period]
    )/period

    result[period-1] = value

    for i in range(period,len(bars)):

        value += (
            bars[i][4]-value
        )*2/(period+1)

        result[i] = value

    return result


def indicators(bars):
    return {
        p: ema_series(bars,p)
        for p in (20,50,200)
    }


def bullish_hours(bars):
    e20 = ema_series(bars,20)
    e50 = ema_series(bars,50)

    return {
        b[0]+3600: (

            e50[i] is not None

            and e20[i] > e50[i]

            and b[4] > e20[i]

            and e20[i] > e20[i-1]

        )
        for i,b in enumerate(bars)
        if i >= 49
    }


# ============================================================
# EXISTING MOCK STRATEGY
# Remains unchanged until new backtest is approved
# ============================================================

def current_signal(one,five):
    if len(one)<60 or len(five)<60:
        return None,"WARMUP"

    t,o,h,l,c,v = one[-1]

    if (
        t+60 < time.time()-90
        or five[-1][0]+300 < time.time()-390
    ):

        return None,"STALE"

    if t-one[-21][0] != 1200:
        return None,"GAP"

    closes = [x[4] for x in five]

    fast = ema(closes,20)
    slow = ema(closes,50)

    if fast<=slow or c<slow:
        return None,"TREND"

    e = ema(
        [x[4] for x in one],
        20
    )

    a = sum(
        max(
            one[i][2]-one[i][3],
            abs(one[i][2]-one[i-1][4]),
            abs(one[i][3]-one[i-1][4])
        )
        for i in range(
            len(one)-14,
            len(one)
        )
    )/14

    if not .0005<=a/c<=.008:
        return None,"ATR"

    avg = sum(
        x[5] for x in one[-21:-1]
    )/20

    if avg<=0 or v<avg*.85:
        return None,"VOLUME"

    if c<=o or h-l>3*a:
        return None,"CANDLE"

    pullback = (
        min(x[3] for x in one[-5:-1])
        <= e+a*.4

        and c>e

        and c>one[-2][2]
    )

    breakout = (
        c>max(x[2] for x in one[-9:-1])
        and v>=avg*1.15
    )

    if (
        not (pullback or breakout)
        or c-e>3*a
    ):

        return None,"SETUP"

    risk = max(
        c*.0035,
        a*1.8
    )

    if risk>c*.012:
        return None,"RISK"

    return {
        "time":t,
        "close":c,
        "atr":a,
        "distance":risk,
        "setup":(
            "PULLBACK"
            if pullback
            else "BREAKOUT"
        )
    },"SIGNAL"


def find_signal(symbol):
    return current_signal(
        candles(symbol,1),
        candles(symbol,5)
    )


# ============================================================
# NEW V3 BREAKOUT AND RETEST STRATEGY
# ============================================================

def retest_signals(
    five,
    fifteen,
    hours,
    volume_mult
):

    breaks = {}

    # Identify confirmed 15-minute breakouts.

    for i in range(12,len(fifteen)):

        t,o,h,l,c,v = fifteen[i]

        previous = fifteen[i-12:i]

        if t-previous[0][0] != 12*900:
            continue

        level = max(
            b[2] for b in previous
        )

        avg = sum(
            b[5] for b in previous
        )/12

        trend_ok = hours.get(
            (t+900)//3600*3600,
            False
        )

        if (

            trend_ok

            and avg>0

            and c>o

            and c>level*1.0003

            and v>=avg*volume_mult

        ):

            breaks[t+900] = level

    # Wait for a later 5-minute retest.

    out = {}
    setup = None

    for i in range(15,len(five)):

        t,o,h,l,c,v = five[i]

        at = t+300

        if t in breaks and setup is None:

            setup = {
                "at":t,
                "level":breaks[t],
                "low":None
            }

        if setup is None:
            continue

        level = setup["level"]

        # Setup expires after 30 minutes.

        if (
            t-setup["at"]>=1800

            or five[i-1][0]!=t-300

            or not hours.get(
                at//3600*3600,
                False
            )
        ):

            setup = None
            continue

        # Invalidate failed support.

        if (
            l<level*.9975
            or c<level*.999
        ):

            setup = None
            continue

        # Price must retest the broken resistance.

        if l<=level*1.0015:

            setup["low"] = (
                l
                if setup["low"] is None
                else min(setup["low"],l)
            )

        if setup["low"] is None:
            continue

        # Bullish confirmation.

        if not (

            c>o

            and c>level*1.0002

            and c>five[i-1][2]

            and c-o>=.35*(h-l)

            and c<=level*1.006

        ):

            continue

        a = sum(
            max(
                five[k][2]-five[k][3],

                abs(
                    five[k][2]-five[k-1][4]
                ),

                abs(
                    five[k][3]-five[k-1][4]
                )
            )
            for k in range(i-13,i+1)
        )/14

        stop = setup["low"]-.1*a

        risk = max(
            c*.0035,
            c-stop
        )

        if (
            .0005<=a/c<=.008
            and risk<=c*.012
        ):

            out[at] = (
                c,
                a,
                risk,
                stop,
                "BREAK_RETEST",
                level
            )

        # Only one signal per breakout.

        setup = None

    return out


# ============================================================
# PREVIOUS COOLDOWN15 BACKTEST MODEL
# ============================================================

def momentum_signals(
    entry,
    trend,
    entry_ind,
    trend_ind
):

    out = {}

    ef = entry_ind[20]

    tf,ts,tl = (
        trend_ind[p]
        for p in (20,50,200)
    )

    j = -1

    for i in range(60,len(entry)):

        t,o,h,l,c,v = entry[i]

        at = t+300

        while (
            j+1<len(trend)
            and trend[j+1][0]+900<=at
        ):

            j += 1

        if (
            j<59
            or at-(trend[j][0]+900)>=900
        ):

            continue

        if t-entry[i-21][0]!=21*300:
            continue

        e = ef[i]

        if (
            e is None
            or tf[j] is None
            or ts[j] is None
        ):

            continue

        if not (
            tf[j]>ts[j]
            and c>=ts[j]
        ):

            continue

        if not (

            tl[j] is not None

            and tf[j]>ts[j]>tl[j]

            and c>tf[j]

            and tf[j-1] is not None

            and tf[j]>tf[j-1]

        ):

            continue

        a = sum(
            max(
                entry[k][2]-entry[k][3],

                abs(
                    entry[k][2]-entry[k-1][4]
                ),

                abs(
                    entry[k][3]-entry[k-1][4]
                )
            )

            for k in range(i-13,i+1)
        )/14

        if not .0005<=a/c<=.008:
            continue

        avg = sum(
            x[5] for x in entry[i-20:i]
        )/20

        if avg<=0 or v<avg*1.15:
            continue

        if c<=o or h-l>3*a or c-e>3*a:
            continue

        recent = entry[i-4:i]

        pullback = (
            min(x[3] for x in recent)
            <= e+a*.4

            and c>e

            and c>entry[i-1][2]

            and any(
                x[4]<=e+a*.15
                for x in recent
            )

            and c-o>=.35*(h-l)
        )

        breakout = (
            c>max(
                x[2]
                for x in entry[i-8:i]
            )
            and v>=avg*1.15
            and c-o>=.50*(h-l)
        )

        if not (pullback or breakout):
            continue

        risk = max(
            c*.0035,
            a*1.8
        )

        stop = min(
            x[3] for x in entry[i-4:i+1]
        )-.1*a

        if risk<=c*.012:

            out[at] = (
                c,
                a,
                risk,
                stop,
                "PULLBACK" if pullback
                else "BREAKOUT"
            )

    return out


# ============================================================
# HISTORICAL DATA
# ============================================================

def download(symbol,start,end):
    rows = {}

    for a in range(
        start,
        end,
        1400*60
    ):

        b = min(
            end,
            a+1400*60
        )

        url = (
            "https://api.kucoin.com/api/v1/market/candles?"
            + urlencode({
                "symbol":symbol,
                "type":"1min",
                "startAt":a,
                "endAt":b
            })
        )

        for attempt in range(5):

            try:

                with urlopen(
                    url,
                    timeout=20
                ) as r:

                    data = json.load(r)

                if data.get("code")!="200000":

                    raise RuntimeError(
                        str(data)[:150]
                    )

                break

            except Exception:

                if attempt==4:
                    raise

                time.sleep(2**attempt)

        for x in data["data"]:

            t = int(x[0])

            if start<=t<end and t%60==0:

                o,c,h,l,v = map(
                    float,
                    x[1:6]
                )

                if (

                    all(
                        math.isfinite(z)
                        for z in (o,c,h,l,v)
                    )

                    and 0<l<=min(o,c)
                    <=max(o,c)<=h

                    and v>=0

                ):

                    rows[t] = (
                        t,o,h,l,c,v
                    )

        time.sleep(.15)

    coverage = (
        len(rows)
        / ((end-start)//60)
    )

    if coverage<.95:

        raise RuntimeError(
            f"{symbol}: "
            f"{coverage:.1%} data coverage"
        )

    print(
        f"{symbol}: {len(rows)} candles "
        f"({coverage:.1%})",
        flush=True
    )

    return rows


def aggregate(rows,minutes):

    if minutes==1:
        return sorted(rows.values())

    step = minutes*60
    result = []

    first = min(rows)//step*step
    last = max(rows)//step*step

    for t in range(
        first,last+1,step
    ):

        group = [
            rows.get(t+i*60)
            for i in range(minutes)
        ]

        if any(c is None for c in group):
            continue

        result.append((
            t,
            group[0][1],
            max(c[2] for c in group),
            min(c[3] for c in group),
            group[-1][4],
            sum(c[5] for c in group)
        ))

    return result


# ============================================================
# BACKTEST ENGINE
# ============================================================

def simulate(
    data,
    sigs,
    variant,
    label,
    start,
    end,
    stake,
    maxpos
):

    name,hold_min,ride,_,_ = variant

    positions = {}
    cooldown = {}
    trades = []

    symbols = list(data)

    def finish(sym,raw,t,reason):

        p = positions.pop(sym)

        px = raw*(1-COST)

        qty = stake/p["entry"]

        gross = qty*(
            px-p["entry"]
        )

        fees = FEE*(
            stake+qty*px
        )

        hi = max(p["high"],px)
        lo = min(p["low"],px)

        trades.append({
            "time":stamp(t),
            "symbol":sym,
            "setup":p["setup"],
            "entry_time":stamp(p["time"]),
            "exit_time":stamp(t),
            "entry":p["entry"],
            "exit":px,
            "stake":stake,
            "initial_stop":p["initial"],
            "final_stop":p["stop"],
            "highest":hi,
            "lowest":lo,
            "mfe_pct":100*(hi/p["entry"]-1),
            "mae_pct":100*(lo/p["entry"]-1),
            "duration_min":(t-p["time"])/60,
            "gross_pnl":gross,
            "fees":fees,
            "net_pnl":gross-fees,
            "reason":reason,
            "trail_active":p["active"],
            "variant":name,
            "period":label
        })

        cooldown[sym]=t+15*60

    for t in range(start,end,60):

        # Entries at the next candle open.

        for sym in symbols:

            if len(positions)>=maxpos:
                break

            if (
                sym in positions
                or t<cooldown.get(sym,0)
            ):

                continue

            bar=data[sym].get(t)
            sig=sigs[sym].get(t)

            if bar is None or sig is None:
                continue

            c,a,risk,swing,setup=sig[:5]

            entry=bar[1]*(1+COST)

            if len(sig)>5 and entry<=sig[5]:
                continue

            if abs(entry/c-1)>.0015:
                continue

            if swing is not None:

                if swing>=entry:
                    continue

                risk=max(
                    entry*.0035,
                    entry-swing
                )

            if not 0<risk<=entry*.012:
                continue

            positions[sym]={
                "entry":entry,
                "time":t,
                "initial":entry-risk,
                "stop":entry-risk,
                "high":entry,
                "low":entry,
                "atr":a,
                "active":False,
                "setup":setup
            }

        # Manage positions conservatively.

        for sym,p in list(positions.items()):

            bar=data[sym].get(t)

            if bar is None:
                continue

            _,o,h,l,c,_=bar

            bid_o,bid_h,bid_l,bid_c=(
                x*(1-HALF_SPREAD)
                for x in (o,h,l,c)
            )

            # Existing stop is checked first.

            if bid_l<=p["stop"]:

                fill=min(
                    bid_o,
                    p["stop"]
                )

                p["low"]=min(
                    p["low"],
                    fill
                )

                reason=(
                    "TRAIL_STOP"
                    if p["active"]
                    else "BREAK_EVEN"
                    if p["stop"]>p["initial"]
                    else "STOP_LOSS"
                )

                finish(
                    sym,
                    fill/(1-HALF_SPREAD),
                    t+60,
                    reason
                )

                continue

            p["high"]=max(
                p["high"],
                bid_h
            )

            p["low"]=min(
                p["low"],
                bid_l
            )

            # Let active trailing positions run.
            # Maximum holding time remains 24 hours.

            time_limit=(
                1440*60
                if ride and p["active"]
                else hold_min*60
            )

            if t+60-p["time"]>=time_limit:

                finish(
                    sym,
                    c,
                    t+60,
                    "TIME_EXIT"
                )

                continue

            risk=(
                p["entry"]-p["initial"]
            )

            be=(
                p["entry"]*(1+FEE)
                / ((1-FEE)*(1-SLIP))
            )

            if p["high"]>=p["entry"]+max(
                risk,
                p["entry"]*.0045
            ):

                p["stop"]=max(
                    p["stop"],
                    be+p["entry"]*.0003
                )

            if p["high"]>=p["entry"]+2*risk:

                p["active"]=True

            if p["active"]:

                p["stop"]=max(

                    p["stop"],

                    be+p["entry"]*.0025,

                    p["high"]-max(
                        p["atr"]*1.5,
                        p["entry"]*.0025
                    )
                )

            # New stop takes effect on next candle.

    for sym,p in list(positions.items()):

        t=end-60

        while (
            t>=p["time"]
            and t not in data[sym]
        ):

            t-=60

        finish(
            sym,
            data[sym][t][4],
            t+60,
            "END_OF_TEST"
        )

    trades.sort(
        key=lambda r:r["exit_time"]
    )

    n=len(trades)

    wins=[
        r["net_pnl"]
        for r in trades
        if r["net_pnl"]>0
    ]

    loss=-sum(
        r["net_pnl"]
        for r in trades
        if r["net_pnl"]<0
    )

    net=sum(
        r["net_pnl"]
        for r in trades
    )

    equity=0
    peak=0
    dd=0

    for r in trades:

        equity+=r["net_pnl"]

        peak=max(peak,equity)

        dd=max(dd,peak-equity)

    stats={
        "variant":name,
        "period":label,
        "trades":n,
        "wins":len(wins),
        "winrate":round(
            100*len(wins)/max(1,n),
            2
        ),
        "net_usdt":round(net,4),
        "fees":round(
            sum(r["fees"] for r in trades),
            4
        ),
        "profit_factor":(
            round(sum(wins)/loss,3)
            if loss
            else None
        ),
        "max_realized_drawdown":round(dd,4)
    }

    return stats,trades


# ============================================================
# BACKTEST COMPARISON
# ============================================================

def run_backtest(
    days,
    stake,
    symbols,
    maxpos
):

    if (

        not 10<=days<=60

        or not 1<=maxpos<=20

        or not math.isfinite(stake)

        or stake<=0

    ):

        raise ValueError(
            "Invalid backtest settings"
        )

    symbols=list(dict.fromkeys(symbols))

    if not symbols:
        raise ValueError("No coins")

    end=int(time.time())//900*900
    start=end-days*86400
    split=start+int(days*.67)*86400

    print(
        "BACKTEST V3 STARTED",
        flush=True
    )

    data={
        s:download(
            s,start-WARMUP,end
        )
        for s in symbols
    }

    if "BTC-USDT" in data:

        btc_rows=data["BTC-USDT"]

    else:

        btc_rows=download(
            "BTC-USDT",
            start-WARMUP,
            end
        )

    btc_hours=bullish_hours(
        aggregate(btc_rows,60)
    )

    del btc_rows

    cache={
        v[0]:{}
        for v in VARIANTS
    }

    for sym,rows in data.items():

        b={
            m:aggregate(rows,m)
            for m in (5,15,60)
        }

        ind={
            m:indicators(b[m])
            for m in (5,15)
        }

        hours=bullish_hours(b[60])

        momentum=momentum_signals(
            b[5],
            b[15],
            ind[5],
            ind[15]
        )

        normal=retest_signals(
            b[5],
            b[15],
            hours,
            1.10
        )

        strict=retest_signals(
            b[5],
            b[15],
            hours,
            1.35
        )

        for name,hold,ride,vol,market in VARIANTS:

            candidates=(
                momentum if vol==0
                else normal if vol==1.10
                else strict
            )

            if market:

                candidates={
                    t:s
                    for t,s in candidates.items()
                    if btc_hours.get(
                        t//3600*3600,
                        False
                    )
                }

            cache[name][sym]=candidates

        print(
            f"{sym}: "
            f"Momentum {len(momentum)} | "
            f"Retest {len(normal)} | "
            f"Strict {len(strict)}",
            flush=True
        )

    training=[]

    for v in VARIANTS:

        s,_=simulate(
            data,
            cache[v[0]],
            v,
            "train",
            start,
            split,
            stake,
            maxpos
        )

        training.append(s)

        print(
            "TRAIN",
            s,
            flush=True
        )

    eligible=[
        s for s in training
        if s["trades"]>=20
    ]

    chosen=(
        max(
            eligible,
            key=lambda s:s["net_usdt"]
        )
        if eligible
        else None
    )

    selected=(
        chosen["variant"]
        if chosen
        else "cooldown15"
    )

    validation=[]
    selected_trades=[]

    for v in VARIANTS:

        s,rows=simulate(
            data,
            cache[v[0]],
            v,
            "validation",
            split,
            end,
            stake,
            maxpos
        )

        validation.append(s)

        if v[0]==selected:

            selected_trades=rows

        print(
            "VALIDATION",
            s,
            flush=True
        )

    atomic_csv(
        BT_TRADES,
        selected_trades,
        BT_FIELDS
    )

    atomic_csv(
        BT_COMPARE,
        training+validation,
        list(training[0])
    )

    best=next(
        s for s in validation
        if s["variant"]==selected
    )

    result={
        "days":days,
        "stake":stake,
        "maxpos":maxpos,
        "coins":len(symbols),
        "selected_train":selected,
        "qualified":chosen is not None,
        "train_period":[stamp(start),stamp(split)],
        "validation_period":[stamp(split),stamp(end)],
        "validation_days":(end-split)//86400,
        "trades":best["trades"],
        "wins":best["wins"],
        "losses":best["trades"]-best["wins"],
        "winrate":best["winrate"],
        "net_usdt":best["net_usdt"],
        "net":best["net_usdt"],
        "fees":best["fees"],
        "profit_factor":best["profit_factor"],
        "max_realized_drawdown":best[
            "max_realized_drawdown"
        ],
        "comparison":[
            {
                "variant":a["variant"],
                "train_net":a["net_usdt"],
                "val_net":b["net_usdt"],
                "val_trades":b["trades"],
                "val_winrate":b["winrate"],
                "val_pf":b["profit_factor"],
                "val_dd":b["max_realized_drawdown"]
            }
            for a,b in zip(
                training,validation
            )
        ]
    }

    atomic_json(
        BT_RESULT,
        result
    )

    print(
        "BACKTEST COMPLETE",
        flush=True
    )

    print(
        json.dumps(result,indent=2),
        flush=True
    )


# ============================================================
# MOCK ENGINE
# ============================================================

class Engine:

    def __init__(self):

        self.on=False

        self.coins=DEFAULT_COINS.copy()

        self.stake=100.0
        self.maxpos=5

        self.positions={}
        self.cooldown={}
        self.last_signal={}
        self.scan={}

        self.chat_id=None

        self.stats={
            "trades":0,
            "wins":0,
            "losses":0,
            "net":0.0
        }

        self.load()

        ensure_log()

        closed={
            r.get("trade_id")
            for r in read_csv(MOCK)
            if r.get("trade_id")
        }

        for sym,p in list(
            self.positions.items()
        ):

            if p["trade_id"] in closed:

                del self.positions[sym]

        self.save()


    def load(self):

        if not STATE.exists():
            return

        data=json.loads(
            STATE.read_text(
                encoding="utf-8"
            )
        )

        self.coins=list(
            dict.fromkeys(
                normalize_symbol(s)
                for s in data.get(
                    "coins",
                    DEFAULT_COINS
                )
            )
        )

        self.stake=float(
            data.get("stake",100)
        )

        self.maxpos=int(
            data.get("maxpos",5)
        )

        self.chat_id=(
            int(data["chat_id"])
            if data.get("chat_id")
            else None
        )

        self.cooldown=data.get("cooldown",{})
        self.last_signal=data.get("last_signal",{})

        self.stats.update(
            data.get("stats",{})
        )

        if (

            not self.coins

            or not math.isfinite(self.stake)

            or self.stake<=0

            or not 1<=self.maxpos<=20

        ):

            raise RuntimeError(
                "Invalid saved settings"
            )

        for sym,old in data.get(
            "positions",{}
        ).items():

            p=dict(old)

            p.setdefault("symbol",sym)

            p.setdefault(
                "active",
                p.get("trail_active",False)
            )

            p.setdefault(
                "lowest",
                p["entry"]
            )

            p.setdefault(
                "highest",
                p["entry"]
            )

            p.setdefault(
                "qty",
                p["stake"]/p["entry"]
            )

            p.setdefault(
                "trade_id",
                f'{sym}-{p["opened"]}'
            )

            for key in (
                "entry","stake","qty",
                "initial_stop","stop",
                "opened","atr"
            ):

                if (
                    not math.isfinite(float(p[key]))
                    or float(p[key])<=0
                ):

                    raise RuntimeError(
                        "Invalid saved position: "+sym
                    )

            if p["initial_stop"]>=p["entry"]:

                raise RuntimeError(
                    "Invalid saved stop"
                )

            self.positions[sym]=p

        self.on=False


    def save(self):

        atomic_json(
            STATE,
            {
                "engine_on":self.on,
                "coins":self.coins,
                "stake":self.stake,
                "maxpos":self.maxpos,
                "positions":self.positions,
                "cooldown":self.cooldown,
                "last_signal":self.last_signal,
                "stats":self.stats,
                "chat_id":self.chat_id
            }
        )


    def status(self):

        s=self.stats
        n=s["trades"]

        wr=(
            100*s["wins"]/n
            if n else 0
        )

        return (
            f"🤖 {STRATEGY_NAME}\n\n"
            f"Mode: MOCK ONLY\n"
            f"Engine: {'ON' if self.on else 'OFF'}\n\n"
            f"Coins: {len(self.coins)}\n"
            f"Stake: {self.stake:.2f} USDT\n"
            f"Open: {len(self.positions)}/{self.maxpos}\n\n"
            f"Mock: Previous Momentum\n"
            f"Backtest: Breakout Retest V3\n"
            f"Trail: 2R\n\n"
            f"Trades: {n}\n"
            f"Wins: {s['wins']}\n"
            f"Losses: {s['losses']}\n"
            f"Winrate: {wr:.2f}%\n"
            f"Net PnL: {s['net']:+.4f} USDT\n\n"
            + "\n".join(
                f"{k}: {v}"
                for k,v in self.scan.items()
            )
        )


    def open(self,sym,s,bid,ask):

        if (

            not self.on

            or sym not in self.coins

            or sym in self.positions

            or len(self.positions)>=self.maxpos

        ):

            return None

        if (
            time.time()<self.cooldown.get(sym,0)
            or (ask-bid)/ask>.0008
        ):

            return None

        entry=ask*(1+SLIP)

        if abs(entry/s["close"]-1)>.0015:

            return None

        now=int(time.time())

        stop=entry-s["distance"]

        p={
            "symbol":sym,
            "setup":s["setup"],
            "entry":entry,
            "stake":self.stake,
            "qty":self.stake/entry,
            "initial_stop":stop,
            "stop":stop,
            "highest":entry,
            "lowest":entry,
            "active":False,
            "opened":now,
            "atr":s["atr"],
            "trade_id":f"{sym}-{time.time_ns()}"
        }

        self.positions[sym]=p

        self.save()

        return (
            f"🟢 ENTRY {sym}\n\n"
            f"Mode: MOCK\n"
            f"Setup: {s['setup']}\n"
            f"Stake: {p['stake']:.2f} USDT\n"
            f"Entry: {entry:.8g}\n"
            f"SL: {stop:.8g}\n"
            f"2R: {entry+2*(entry-stop):.8g}"
        )


    def close(self,sym,bid,reason):

        p=self.positions[sym]

        now=int(time.time())

        px=bid*(1-SLIP)

        gross=p["qty"]*(
            px-p["entry"]
        )

        fees=FEE*(
            p["stake"]+
            p["qty"]*px
        )

        net=gross-fees

        hi=max(p["highest"],px)

        lo=min(p["lowest"],px)

        row={
            "time":stamp(now),
            "symbol":sym,
            "setup":p.get("setup","UNKNOWN"),
            "entry_time":stamp(p["opened"]),
            "exit_time":stamp(now),
            "entry":p["entry"],
            "exit":px,
            "stake":p["stake"],
            "initial_stop":p["initial_stop"],
            "final_stop":p["stop"],
            "highest":hi,
            "lowest":lo,
            "mfe_pct":100*(hi/p["entry"]-1),
            "mae_pct":100*(lo/p["entry"]-1),
            "duration_min":(now-p["opened"])/60,
            "gross_pnl":gross,
            "fees":fees,
            "net_pnl":net,
            "reason":reason,
            "trail_active":p["active"],
            "trade_id":p["trade_id"]
        }

        append_trade(row)

        self.stats["trades"]+=1

        self.stats[
            "wins" if net>0 else "losses"
        ]+=1

        self.stats["net"]+=net

        del self.positions[sym]

        self.cooldown[sym]=now+300

        self.save()

        icon="🟢" if net>0 else "🔴"

        return (
            f"{icon} EXIT {sym}\n\n"
            f"Reason: {reason}\n"
            f"Entry: {p['entry']:.8g}\n"
            f"Exit: {px:.8g}\n\n"
            f"Gross: {gross:+.4f} USDT\n"
            f"Fees: {fees:.4f} USDT\n"
            f"Net PnL: {net:+.4f} USDT"
        )


    def manage(self,sym,bid):

        p=self.positions[sym]

        p["highest"]=max(
            p["highest"],bid
        )

        p["lowest"]=min(
            p["lowest"],bid
        )

        if bid<=p["stop"]:

            reason=(
                "TRAIL_STOP"
                if p["active"]
                else "BREAK_EVEN"
                if p["stop"]>p["initial_stop"]
                else "STOP_LOSS"
            )

            return self.close(
                sym,bid,reason
            )

        if time.time()-p["opened"]>=HOLD:

            return self.close(
                sym,bid,"TIME_EXIT"
            )

        risk=(
            p["entry"]-
            p["initial_stop"]
        )

        be=(
            p["entry"]*(1+FEE)
            / ((1-FEE)*(1-SLIP))
        )

        was=p["active"]

        if bid>=p["entry"]+max(
            risk,
            p["entry"]*.0045
        ):

            p["stop"]=max(
                p["stop"],
                be+p["entry"]*.0003
            )

        if bid>=p["entry"]+2*risk:

            p["active"]=True

        if p["active"]:

            p["stop"]=max(
                p["stop"],
                be+p["entry"]*.0025,
                p["highest"]-max(
                    p["atr"]*1.5,
                    p["entry"]*.0025
                )
            )

        self.save()

        if p["active"] and not was:

            return (
                f"🔔 {sym}\n"
                f"2R reached\n"
                f"Trailing: ON\n"
                f"SL: {p['stop']:.8g}"
            )

        return None


# ============================================================
# TELEGRAM
# ============================================================

def run():

    from telegram import ReplyKeyboardMarkup

    from telegram.ext import (
        Application,
        CommandHandler
    )

    try:

        from dotenv import load_dotenv
        load_dotenv()

    except ImportError:
        pass

    token=(
        os.getenv("TELEGRAM_TOKEN")
        or os.getenv("BOT_TOKEN")
        or os.getenv("TELEGRAM_BOT_TOKEN")
    )

    if not token:

        raise RuntimeError(
            "Missing Telegram token"
        )

    engine=Engine()

    process=None

    owner=(
        os.getenv("TELEGRAM_CHAT_ID")
        or os.getenv("CHAT_ID")
    )

    if owner:

        engine.chat_id=int(owner)

        engine.save()

    keyboard=ReplyKeyboardMarkup(
        [
            ["/status","/pnl","/open"],
            ["/engine_on","/engine_off"],
            ["/stake","/coins","/maxpos"],
            ["/trades","/stats","/reset"],
            [
                "/backtest",
                "/backtest_status",
                "/backtest_result"
            ],
            [
                "/export_trades",
                "/export_backtest",
                "/export_all"
            ]
        ],
        resize_keyboard=True
    )


    async def reply(update,text):

        for i in range(
            0,len(text),3800
        ):

            await update.effective_message.reply_text(
                text[i:i+3800],
                reply_markup=keyboard
            )


    async def notify(app,message):

        if message and engine.chat_id:

            try:

                await app.bot.send_message(
                    chat_id=engine.chat_id,
                    text=message
                )

            except Exception as ex:

                log.warning(
                    "Telegram send failed: %s",
                    type(ex).__name__
                )


    async def scan_loop(app):

        last={}

        while True:

            if engine.on:

                for sym in engine.coins.copy():

                    if (
                        not engine.on

                        or len(engine.positions)
                        >=engine.maxpos
                    ):

                        break

                    if (
                        sym in engine.positions

                        or time.time()
                        <engine.cooldown.get(sym,0)
                    ):

                        continue

                    minute=int(time.time())//60

                    if last.get(sym)==minute:
                        continue

                    last[sym]=minute

                    try:

                        s,reason=await asyncio.to_thread(
                            find_signal,
                            sym
                        )

                        engine.scan[sym]=reason

                        if (

                            not s

                            or engine.last_signal.get(sym)
                            ==s["time"]

                            or not engine.on

                        ):

                            continue

                        bid,ask=await asyncio.to_thread(
                            ticker,sym
                        )

                        if (

                            not engine.on

                            or time.time()-(s["time"]+60)>90

                        ):

                            continue

                        engine.last_signal[sym]=s["time"]

                        engine.save()

                        message=engine.open(
                            sym,s,bid,ask
                        )

                        await notify(
                            app,message
                        )

                    except Exception as ex:

                        engine.scan[sym]=(
                            "ERROR "
                            +type(ex).__name__
                        )

                        log.warning(
                            "Scan %s: %s",
                            sym,ex
                        )

            await asyncio.sleep(3)


    async def position_loop(app):

        while True:

            for sym,p in list(
                engine.positions.items()
            ):

                try:

                    bid,_=await asyncio.to_thread(
                        ticker,sym
                    )

                    if engine.positions.get(sym) is p:

                        message=engine.manage(
                            sym,bid
                        )

                        await notify(
                            app,message
                        )

                except Exception as ex:

                    log.warning(
                        "Manage %s: %s",
                        sym,ex
                    )

            await asyncio.sleep(5)


    async def post_init(app):

        app.bot_data["tasks"]=[

            asyncio.create_task(
                scan_loop(app)
            ),

            asyncio.create_task(
                position_loop(app)
            )

        ]


    async def post_stop(app):

        for task in app.bot_data.get(
            "tasks",[]
        ):

            task.cancel()

        await asyncio.gather(
            *app.bot_data.get("tasks",[]),
            return_exceptions=True
        )

        if process and process.poll() is None:

            process.terminate()


    def running():

        return (
            process is not None
            and process.poll() is None
        )


    async def export(update,paths):

        for path in paths:

            if (

                path in (
                    BT_TRADES,
                    BT_COMPARE,
                    BT_RESULT
                )

                and (
                    running()
                    or not BT_RESULT.exists()
                )

            ):

                await reply(
                    update,
                    "Backtest ännu inte färdigt."
                )

                continue

            if not path.exists():

                await reply(
                    update,
                    f"Saknar {path.name}"
                )

                continue

            with path.open("rb") as f:

                await update.effective_message.reply_document(
                    document=f,
                    filename=path.name
                )


    async def command(update,context):

        nonlocal process

        cmd=(
            update.effective_message.text
            .split()[0]
            .split("@")[0]
            .lower()[1:]
        )

        args=context.args

        if update.effective_chat.type!="private":
            return

        if (
            engine.chat_id is None
            and cmd=="start"
        ):

            engine.chat_id=update.effective_chat.id

            engine.save()

        if update.effective_chat.id!=engine.chat_id:

            await reply(
                update,
                "Åtkomst nekad."
            )

            return

        try:

            if cmd in (
                "start","status","pnl"
            ):

                await reply(
                    update,
                    engine.status()
                )


            elif cmd=="engine_on":

                if running():

                    return await reply(
                        update,
                        "Vänta tills backtestet är klart."
                    )

                engine.on=True

                engine.save()

                await reply(
                    update,
                    "✅ MOCK ENGINE ON"
                )


            elif cmd=="engine_off":

                engine.on=False

                engine.save()

                await reply(
                    update,
                    "⛔ ENGINE OFF\n"
                    "Öppna positioner övervakas."
                )


            elif cmd=="stake":

                if args:

                    value=float(
                        args[0].replace(",",".")
                    )

                    if (
                        not math.isfinite(value)

                        or not 1<=value<=100000
                    ):

                        raise ValueError(
                            "Använd /stake 100"
                        )

                    engine.stake=value

                    engine.save()

                await reply(
                    update,
                    f"Stake: {engine.stake:.2f} USDT\n"
                    "Ändra med /stake 100"
                )


            elif cmd=="maxpos":

                if args:

                    value=int(args[0])

                    if not 1<=value<=20:

                        raise ValueError(
                            "Använd /maxpos 5"
                        )

                    engine.maxpos=value

                    engine.save()

                await reply(
                    update,
                    f"Max trades: {engine.maxpos}\n"
                    "Ändra med /maxpos 5"
                )


            elif cmd=="coins":

                if args:

                    if engine.positions:

                        raise ValueError(
                            "Vänta tills öppna trades stängts."
                        )

                    vals=list(
                        dict.fromkeys(
                            normalize_symbol(x)
                            for x in args
                        )
                    )

                    if not 1<=len(vals)<=25:

                        raise ValueError(
                            "Välj 1-25 coins"
                        )

                    engine.coins=vals

                    engine.save()

                await reply(
                    update,
                    "🪙 Coins\n\n"
                    + "\n".join(engine.coins)
                    + "\n\n/coins BTC ETH SOL"
                )


            elif cmd=="open":

                lines=[]

                for sym,p in engine.positions.items():

                    lines.append(
                        f"{sym}\n"
                        f"Entry: {p['entry']:.8g}\n"
                        f"SL: {p['stop']:.8g}\n"
                        f"2R: "
                        f"{p['entry']+2*(p['entry']-p['initial_stop']):.8g}\n"
                        f"Trail: {'ON' if p['active'] else 'OFF'}"
                    )

                await reply(
                    update,
                    "\n\n".join(lines)
                    or "Inga öppna trades."
                )


            elif cmd=="trades":

                rows=read_csv(MOCK)[-10:]

                await reply(
                    update,
                    "\n".join(
                        f"{r['symbol']} "
                        f"{float(r['net_pnl']):+.4f} USDT "
                        f"| {r.get('reason','')}"
                        for r in reversed(rows)
                    )
                    or "Ingen historik."
                )


            elif cmd=="stats":

                path=(
                    BT_TRADES
                    if args and args[0]=="backtest"
                    else MOCK
                )

                if path==BT_TRADES and (
                    running()
                    or not BT_RESULT.exists()
                ):

                    raise ValueError(
                        "Backtest inte färdigt."
                    )

                rows=read_csv(path)

                m=metrics(rows)

                n=m["trades"]

                wr=(
                    100*m["wins"]/n
                    if n else 0
                )

                lines=[
                    f"📊 Statistik\n"
                    f"{path.name}\n\n"
                    f"Trades: {n}\n"
                    f"Winrate: {wr:.2f}%\n"
                    f"Netto: {m['net']:+.4f} USDT\n"
                ]

                for field in (
                    "symbol","setup","reason"
                ):

                    for k in sorted({
                        r.get(field) or "UNKNOWN"
                        for r in rows
                    }):

                        group=[
                            r for r in rows
                            if (
                                r.get(field)
                                or "UNKNOWN"
                            )==k
                        ]

                        g=metrics(group)

                        lines.append(
                            f"{k}: {g['trades']} trades "
                            f"| {g['net']:+.4f} USDT"
                        )

                await reply(
                    update,
                    "\n".join(lines)
                )


            elif cmd=="reset":

                if engine.positions:

                    raise ValueError(
                        "Kan inte nollställa med öppna trades."
                    )

                if args!=["confirm"]:

                    return await reply(
                        update,
                        "/reset confirm\n"
                        "CSV-historiken behålls."
                    )

                engine.stats={
                    "trades":0,
                    "wins":0,
                    "losses":0,
                    "net":0.0
                }

                engine.save()

                await reply(
                    update,
                    "Statistik nollställd."
                )


            elif cmd=="backtest":

                if running():

                    return await reply(
                        update,
                        "Backtest kör redan."
                    )

                days=(
                    int(args[0])
                    if args else 30
                )

                if not 10<=days<=60:

                    raise ValueError(
                        "Använd /backtest 30 (10-60 dagar)"
                    )

                script=Path(__file__).resolve()

                engine.on=False

                engine.save()

                BT_RESULT.unlink(
                    missing_ok=True
                )

                with BT_LOG.open(
                    "w",
                    encoding="utf-8"
                ) as out:

                    process=subprocess.Popen(
                        [
                            sys.executable,
                            "-u",
                            str(script),
                            "--backtest",
                            str(days),
                            str(engine.stake),
                            ",".join(engine.coins),
                            str(engine.maxpos)
                        ],
                        stdout=out,
                        stderr=subprocess.STDOUT
                    )

                await reply(
                    update,
                    "🚀 BACKTEST V3 STARTAT\n\n"
                    f"Days: {days}\n"
                    f"Coins: {len(engine.coins)}\n"
                    f"Stake: {engine.stake:.2f} USDT\n"
                    f"Max trades: {engine.maxpos}\n\n"
                    "6 strategier testas.\n"
                    "Breakout 15m\n"
                    "Retest 5m\n"
                    "Trend 1h\n\n"
                    "Mockentries pausade.\n"
                    "/backtest_status"
                )


            elif cmd=="backtest_status":

                if running():

                    state="🔄 BACKTEST KÖR"

                elif process and process.returncode:

                    state="❌ BACKTEST FEL"

                else:

                    state="BACKTEST KLAR/STOPPAD"

                tail=(
                    BT_LOG.read_text(
                        encoding="utf-8",
                        errors="replace"
                    )[-3300:]
                    if BT_LOG.exists()
                    else "Ingen logg."
                )

                await reply(
                    update,
                    state+"\n\n"+tail
                )


            elif cmd=="backtest_result":

                if (
                    running()
                    or not BT_RESULT.exists()
                ):

                    return await reply(
                        update,
                        "Inget färdigt resultat.\n"
                        "/backtest_status"
                    )

                d=json.loads(
                    BT_RESULT.read_text()
                )

                text=(
                    "📈 BACKTEST V3\n\n"
                    f"Vald på träning: "
                    f"{d.get('selected_train','-')}\n"
                    f"Validering: "
                    f"{d.get('validation_days','-')} dagar\n"
                )

                for r in d.get("comparison",[]):

                    text+=(
                        f"\n{r['variant']}\n"
                        f"Träning: "
                        f"{r['train_net']:+.2f} USDT\n"
                        f"Test: "
                        f"{r['val_net']:+.2f} USDT\n"
                        f"Trades: {r['val_trades']}\n"
                        f"Winrate: "
                        f"{r['val_winrate']:.2f}%\n"
                        f"PF: {r['val_pf']}\n"
                        f"DD: {r['val_dd']:.2f} USDT\n"
                    )

                await reply(
                    update,
                    text
                    + "\nIngen strategi aktiveras automatiskt."
                    + "\n\n/export_backtest"
                )


            elif cmd=="export_trades":

                await export(
                    update,[MOCK]
                )


            elif cmd=="export_backtest":

                await export(
                    update,
                    [
                        BT_TRADES,
                        BT_COMPARE,
                        BT_RESULT
                    ]
                )


            elif cmd=="export_all":

                await export(
                    update,
                    [
                        MOCK,
                        BT_TRADES,
                        BT_COMPARE,
                        BT_RESULT
                    ]
                )


        except (ValueError,TypeError) as ex:

            await reply(
                update,
                str(ex) or "Ogiltigt värde."
            )

        except Exception as ex:

            log.exception(
                "Command %s",cmd
            )

            await reply(
                update,
                "Fel: "
                +type(ex).__name__
                +"\nKontrollera loggen."
            )


    app=(
        Application
        .builder()
        .token(token)
        .post_init(post_init)
        .post_shutdown(post_stop)
        .build()
    )

    commands=[
        "start",
        "status",
        "pnl",
        "engine_on",
        "engine_off",
        "stake",
        "maxpos",
        "coins",
        "open",
        "trades",
        "stats",
        "reset",
        "backtest",
        "backtest_status",
        "backtest_result",
        "export_trades",
        "export_backtest",
        "export_all"
    ]

    for name in commands:

        app.add_handler(
            CommandHandler(
                name,
                command
            )
        )

    log.info(
        "Starting MP Breakout Retest V3"
    )

    app.run_polling()


# ============================================================
# START
# ============================================================

if __name__=="__main__":

    if (
        len(sys.argv)>1
        and sys.argv[1]=="--backtest"
    ):

        run_backtest(
            int(sys.argv[2]),
            float(sys.argv[3]),
            sys.argv[4].split(","),
            int(sys.argv[5])
        )

    else:

        run()
