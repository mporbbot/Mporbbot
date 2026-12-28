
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

from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen


# ============================================================
# MP TRENDLINE 30M V4.0
# MOCK ONLY
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("MP_V4")

STATE = Path("momentum_mock_state.json")
MOCK = Path("momentum_mock_trades.csv")

BT_LOG = Path("momentum_backtest.log")
RESULT = Path("momentum_backtest_results.json")
TRADES = Path("momentum_backtest_trades.csv")
SUMMARY = Path("momentum_backtest_comparison.csv")
SIGNAL_CSV = Path("momentum_backtest_signals.csv")

DEFAULT = [
    x + "-USDT"
    for x in "BTC ETH SOL XRP ADA DOGE LINK AVAX LTC DOT".split()
]

FEE = .001
SLIP = .0002
HALF_SPREAD = .0002
COST = SLIP + HALF_SPREAD

WARMUP = 6 * 86400
STEP = 1800

VARIANTS = [
    ("safety2_stop", 2, "stop"),
    ("safety2_close", 2, "close"),
    ("safety3_stop", 3, "stop"),
    ("safety3_close", 3, "close"),
]

FIELDS = (
    "time symbol setup entry_time exit_time entry exit stake "
    "initial_stop final_stop highest lowest mfe_pct mae_pct "
    "duration_min gross_pnl fees net_pnl reason trail_active "
    "variant period"
).split()

HEADERS = [
    x for x in FIELDS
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
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        w = csv.DictWriter(
            f,
            fieldnames=fields
        )

        w.writeheader()
        w.writerows(rows)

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
            "w",
            newline="",
            encoding="utf-8"
        ) as f:

            csv.writer(f).writerow(HEADERS)

        return

    with MOCK.open(
        newline="",
        encoding="utf-8-sig"
    ) as f:

        old = next(csv.reader(f), [])

    if old[:len(HEADERS)] == HEADERS:
        return

    if not {"symbol", "net_pnl"}.issubset(old):
        raise RuntimeError("Unknown mock CSV schema")

    rows = read_csv(MOCK)

    fields = HEADERS + [
        h for h in old
        if h not in HEADERS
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
        newline="",
        encoding="utf-8"
    ) as f:

        fields = next(csv.reader(f))

    with MOCK.open(
        "a",
        newline="",
        encoding="utf-8"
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

    return dict(
        trades=len(vals),
        wins=wins,
        losses=len(vals)-wins,
        net=sum(vals)
    )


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
# KUCOIN PUBLIC DATA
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
        "1hour"
        if minutes == 60
        else f"{minutes}min"
    )

    raw = public(
        "/api/v1/market/candles",
        dict(
            symbol=symbol,
            type=timeframe,
            startAt=end-step*112,
            endAt=end
        )
    )

    result = {}

    for x in raw:

        t = int(x[0])

        o, c, h, l, v = map(
            float,
            x[1:6]
        )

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
        {"symbol":symbol}
    )

    bid = float(d["bestBid"])
    ask = float(d["bestAsk"])

    if not (
        math.isfinite(bid)
        and math.isfinite(ask)
        and 0 < bid <= ask
    ):

        raise RuntimeError("Invalid bid/ask")

    return bid, ask


def download(symbol, start, end):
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

                if data.get("code") != "200000":
                    raise RuntimeError(
                        str(data)[:150]
                    )

                break

            except Exception:

                if attempt == 4:
                    raise

                time.sleep(
                    2**attempt
                )

        for x in data["data"]:

            t = int(x[0])

            if start <= t < end and t % 60 == 0:

                o,c,h,l,v = map(
                    float,
                    x[1:6]
                )

                if (
                    all(
                        math.isfinite(z)
                        for z in (o,c,h,l,v)
                    )
                    and 0 < l <= min(o,c)
                    <= max(o,c) <= h
                    and v >= 0
                ):

                    rows[t] = (
                        t,o,h,l,c,v
                    )

        time.sleep(.15)

    coverage = len(rows) / (
        (end-start)//60
    )

    if coverage < .95:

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


def aggregate(rows, minutes):
    if minutes == 1:
        return sorted(rows.values())

    step = minutes*60

    result = []

    first = min(rows)//step*step
    last = max(rows)//step*step

    for t in range(
        first,
        last+1,
        step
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
# V4 TRENDLINE STRATEGY
# ============================================================

def atr30(bars, i):
    if i < 14:
        return None

    return sum(
        max(
            bars[k][2]-bars[k][3],

            abs(
                bars[k][2]-bars[k-1][4]
            ),

            abs(
                bars[k][3]-bars[k-1][4]
            )
        )
        for k in range(i-13,i+1)
    ) / 14


def line_at(line, t):

    return (
        line[1]
        + line[2]*(t-line[0])
    )


# ============================================================
# CONFIRMED SWING HIGHS AND SWING LOWS
# ============================================================

def confirmed_pivots(
    bars,
    i,
    highs,
    lows
):

    # Two candles on the right must have closed.

    if i < 4:
        return

    j = i-2

    if bars[i][0]-bars[i-4][0] != 4*STEP:
        return

    b = bars[j]

    neighbors = [
        bars[k]
        for k in (
            j-2,
            j-1,
            j+1,
            j+2
        )
    ]

    if b[2] > max(
        x[2] for x in neighbors
    ):

        highs.append(
            (j,b[0],b[2])
        )

    if b[3] < min(
        x[3] for x in neighbors
    ):

        lows.append(
            (j,b[0],b[3])
        )


# ============================================================
# FIND VALID TRENDLINE
# ============================================================

def fit_line(
    bars,
    pivots,
    i,
    kind,
    required,
    tol,
    earliest=0
):

    points = [
        p for p in pivots
        if max(i-240,earliest)
        <= p[0] <= i
    ][-18:]

    if len(points) < required:
        return None

    best = None
    best_score = None

    for aidx,a in enumerate(
        points[:-1]
    ):

        for b in points[aidx+1:]:

            # Minimum distance between anchor points.

            if (
                b[0]-a[0] < 4
                or i-b[0] > 96
            ):

                continue

            slope = (
                b[2]-a[2]
            ) / (
                b[1]-a[1]
            )

            # Falling resistance.

            if kind == "high" and slope >= 0:
                continue

            # Rising safety line.

            if kind == "low" and slope <= 0:
                continue

            line = (
                a[1],
                a[2],
                slope
            )

            touches = [
                p for p in points

                if p[0] >= a[0]

                and abs(
                    p[2]-line_at(line,p[1])
                ) <= tol
            ]

            count = len(touches)

            if count < required:
                continue

            # The entire line must hold.

            valid = True

            for k in range(
                a[0],
                i+1
            ):

                t,o,h,l,c,v = bars[k]

                if (
                    k > a[0]
                    and t-bars[k-1][0] != STEP
                ):

                    valid = False
                    break

                level = line_at(
                    line,
                    t
                )

                if (

                    (
                        kind == "high"
                        and h > level+tol
                    )

                    or

                    (
                        kind == "low"
                        and l < level-tol
                    )

                ):

                    valid = False
                    break

            if not valid:
                continue

            score = (
                count,
                touches[-1][0],
                b[0]-a[0]
            )

            if (
                best_score is None
                or score > best_score
            ):

                best = line
                best_score = score

    return best


# ============================================================
# BREAKOUT + RETEST + SAFETY LINE
# ============================================================

def trendline_signals(bars):

    highs = []
    lows = []

    out = {
        2:{},
        3:{}
    }

    armed = None

    counts = {
        "breakouts":0,
        "failed_break":0,
        "no_safety_2_checks":0,
        "no_safety_3_checks":0,
        "signal2":0,
        "signal3":0
    }

    for i,bar in enumerate(bars):

        t,o,h,l,c,v = bar

        at = t+STEP

        a = atr30(bars,i)

        if i < 30 or a is None:

            confirmed_pivots(
                bars,i,highs,lows
            )

            continue

        tol = max(
            c*.001,
            a*.35
        )

        # Invalidate failed breakout.

        if armed is not None:

            level = line_at(
                armed["res"],
                t
            )

            if (

                i-armed["i"] > 48

                or c < level-tol

                or bars[i-1][0]+STEP != t

            ):

                counts["failed_break"] += 1

                armed = None

        # Find falling resistance BEFORE breakout.

        if armed is None:

            prev_atr = atr30(
                bars,
                i-1
            )

            prev_tol = max(
                bars[i-1][4]*.001,
                prev_atr*.35
            )

            res = fit_line(
                bars,
                highs,
                i-1,
                "high",
                3,
                prev_tol
            )

            if res is not None:

                prev = bars[i-1]

                if (

                    bars[i-1][0]+STEP == t

                    and c > o

                    and prev[4] <= (
                        line_at(
                            res,
                            prev[0]
                        ) + prev_tol
                    )

                    and c > (
                        line_at(res,t)+tol
                    )

                ):

                    armed = {
                        "i":i,
                        "res":res,
                        "used":set()
                    }

                    counts["breakouts"] += 1

        # New pivots are not known until this candle closes.

        confirmed_pivots(
            bars,i,highs,lows
        )

        if (
            armed is None
            or i-armed["i"] < 2
        ):

            continue

        # Compare two or three safety-line touches.

        for n in (2,3):

            if n in armed["used"]:
                continue

            safety = fit_line(
                bars,
                lows,
                i,
                "low",
                n,
                tol,
                max(
                    0,
                    armed["i"]-72
                )
            )

            # NO SAFETY LINE = NO TRADE.

            if safety is None:

                counts[
                    f"no_safety_{n}_checks"
                ] += 1

                continue

            level = line_at(
                safety,
                t
            )

            # Multi-candle retest against safety line.

            touched = any(

                abs(
                    bars[k][3]
                    - line_at(
                        safety,
                        bars[k][0]
                    )
                ) <= tol

                for k in range(
                    max(
                        armed["i"]+1,
                        i-2
                    ),
                    i+1
                )
            )

            # Bullish confirmation.

            if not (

                touched

                and c > o

                and c > bars[i-1][4]

                and c > level

                and c > line_at(
                    armed["res"],
                    t
                )

            ):

                continue

            # Stop slightly below safety line.

            buffer = max(
                c*.0005,
                a*.10
            )

            stop = (
                line_at(safety,at)
                - buffer
            )

            risk = (
                c-stop
            ) / c

            # No trade if entry is too far from safety line.

            if not .003 <= risk <= .025:
                continue

            out[n][at] = (
                c,
                safety,
                buffer
            )

            armed["used"].add(n)

            counts[
                f"signal{n}"
            ] += 1

        if (
            armed is not None
            and len(armed["used"]) == 2
        ):

            armed = None

    return out, counts


# ============================================================
# V4 BACKTEST ENGINE
# ============================================================

def simulate(
    data,
    signals,
    variant,
    label,
    start,
    end,
    stake,
    maxpos
):

    name,n,mode = variant

    positions = {}
    trades = []
    cooldown = {}

    symbols = list(data)

    complete = {

        s: {
            b[0]+STEP
            for b in aggregate(
                data[s],
                30
            )
        }

        for s in symbols
    }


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

        hi = max(
            p["high"],
            px
        )

        lo = min(
            p["low"],
            px
        )

        trades.append({
            "time":stamp(t),
            "symbol":sym,
            "setup":"TRENDLINE",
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
            "trail_active":False,
            "variant":name,
            "period":label
        })

        cooldown[sym] = t+1800


    for t in range(
        start,
        end,
        60
    ):

        # Execute confirmed 30m close exits.

        for sym,p in list(
            positions.items()
        ):

            bar = data[sym].get(t)

            if (
                p["pending"]
                and bar is not None
            ):

                finish(
                    sym,
                    bar[1],
                    t,
                    "SAFETY_CLOSE"
                )

        # Entries at next available candle open.

        for sym in symbols:

            if len(positions) >= maxpos:
                break

            if (

                sym in positions

                or t < cooldown.get(sym,0)

            ):

                continue

            bar = data[sym].get(t)

            sig = signals[sym][n].get(t)

            if bar is None or sig is None:
                continue

            c,line,buffer = sig

            entry = bar[1]*(1+COST)

            stop = (
                line_at(line,t)-buffer
            )

            if (

                abs(entry/c-1) > .003

                or not .003 <= (
                    entry-stop
                )/entry <= .025

            ):

                continue

            positions[sym] = {
                "entry":entry,
                "time":t,
                "line":line,
                "buffer":buffer,
                "initial":stop,
                "stop":stop,
                "high":entry,
                "low":entry,
                "pending":False
            }

        # Manage safety-line positions.

        for sym,p in list(
            positions.items()
        ):

            bar = data[sym].get(t)

            if bar is None:
                continue

            _,o,h,l,c,_ = bar

            # Move stop UP along the original safety line.

            p["stop"] = max(

                p["stop"],

                line_at(
                    p["line"],
                    t
                ) - p["buffer"]

            )

            # MODEL A: immediate stop.

            if (

                mode == "stop"

                and l*(1-HALF_SPREAD)
                <= p["stop"]

            ):

                fill = min(
                    o*(1-HALF_SPREAD),
                    p["stop"]
                )

                p["low"] = min(
                    p["low"],
                    fill
                )

                finish(
                    sym,
                    fill/(1-HALF_SPREAD),
                    t+60,
                    "SAFETY_STOP"
                )

                continue

            p["high"] = max(
                p["high"],
                h*(1-HALF_SPREAD)
            )

            p["low"] = min(
                p["low"],
                l*(1-HALF_SPREAD)
            )

            # MODEL B: 30m candle close below safety line.

            if (

                mode == "close"

                and t+60 in complete[sym]

            ):

                closing_stop = max(

                    p["stop"],

                    line_at(
                        p["line"],
                        t+60
                    ) - p["buffer"]

                )

                if c*(1-HALF_SPREAD) <= closing_stop:

                    p["stop"] = closing_stop

                    p["pending"] = True

    # Close remaining positions only because test ends.

    for sym,p in list(
        positions.items()
    ):

        t = end-60

        while (

            t >= p["time"]

            and t not in data[sym]

        ):

            t -= 60

        finish(
            sym,
            data[sym][t][4],
            t+60,
            "END_OF_TEST"
        )

    trades.sort(
        key=lambda r:r["exit_time"]
    )

    ntr = len(trades)

    wins = [
        r["net_pnl"]
        for r in trades
        if r["net_pnl"] > 0
    ]

    loss = -sum(
        r["net_pnl"]
        for r in trades
        if r["net_pnl"] < 0
    )

    net = sum(
        r["net_pnl"]
        for r in trades
    )

    equity = 0.0
    peak = 0.0
    dd = 0.0

    for r in trades:

        equity += r["net_pnl"]

        peak = max(
            peak,
            equity
        )

        dd = max(
            dd,
            peak-equity
        )

    stats = dict(
        variant=name,
        period=label,
        trades=ntr,
        wins=len(wins),

        winrate=round(
            100*len(wins)/max(1,ntr),
            2
        ),

        net_usdt=round(net,4),

        fees=round(
            sum(r["fees"] for r in trades),
            4
        ),

        profit_factor=(
            round(sum(wins)/loss,3)
            if loss
            else None
        ),

        max_realized_drawdown=round(dd,4)
    )

    return stats,trades


# ============================================================
# RUN BACKTEST
# ============================================================

def run_backtest(
    days,
    stake,
    symbols,
    maxpos
):

    if (

        not 10 <= days <= 60

        or not 1 <= maxpos <= 20

        or not math.isfinite(stake)

        or stake <= 0

    ):

        raise ValueError(
            "Invalid backtest settings"
        )

    symbols = list(
        dict.fromkeys(symbols)
    )

    if not symbols:
        raise ValueError("No coins")

    end = int(time.time())//STEP*STEP

    start = end-days*86400

    split = start+int(days*.67)*86400

    print(
        "MP TRENDLINE V4 BACKTEST",
        flush=True
    )

    data = {
        s:download(
            s,
            start-WARMUP,
            end
        )
        for s in symbols
    }

    signals = {}
    diagnostics = {}
    forward = []

    for sym,rows in data.items():

        signals[sym],diagnostics[sym] = (
            trendline_signals(
                aggregate(rows,30)
            )
        )

        print(
            sym,
            diagnostics[sym],
            flush=True
        )

        # Signal quality diagnostics independent of exit.

        for n,ss in signals[sym].items():

            for t,(c,line,buffer) in ss.items():

                if (

                    not start <= t < end

                    or t not in rows

                ):

                    continue

                entry = rows[t][1]*(1+COST)

                stop = (
                    line_at(line,t)-buffer
                )

                if (

                    abs(entry/c-1) > .003

                    or not .003 <= (
                        entry-stop
                    )/entry <= .025

                ):

                    continue

                row = dict(
                    symbol=sym,
                    time=stamp(t),
                    touches=n,

                    period=(
                        "train"
                        if t<split
                        else "validation"
                    ),

                    entry=entry,
                    stop=stop
                )

                boundary = (
                    split if t<split
                    else end
                )

                for m in (15,30,60,120):

                    b = (
                        rows.get(t+(m-1)*60)

                        if t+m*60 <= boundary

                        else None
                    )

                    row[f"net_{m}m_pct"] = (

                        100 * (
                            (
                                b[4]*(1-COST)/entry
                            )*(1-FEE)-1-FEE
                        )

                        if b

                        else ""
                    )

                forward.append(row)

    train = []
    validation = []
    selected_rows = []

    for v in VARIANTS:

        s,_ = simulate(
            data,
            signals,
            v,
            "train",
            start,
            split,
            stake,
            maxpos
        )

        train.append(s)

        print(
            "TRAIN",
            s,
            flush=True
        )

    eligible = [
        s for s in train
        if s["trades"] >= 20
    ]

    chosen = (
        max(
            eligible,
            key=lambda s:s["net_usdt"]
        )

        if eligible

        else None
    )

    selected = (
        chosen["variant"]
        if chosen
        else None
    )

    for v in VARIANTS:

        s,rs = simulate(
            data,
            signals,
            v,
            "validation",
            split,
            end,
            stake,
            maxpos
        )

        validation.append(s)

        selected_rows.extend(rs)

        print(
            "VALIDATION",
            s,
            flush=True
        )

    atomic_csv(
        TRADES,
        selected_rows,
        FIELDS
    )

    atomic_csv(
        SUMMARY,
        train+validation,
        list(train[0])
    )

    atomic_csv(
        SIGNAL_CSV,
        forward,
        (
            "symbol time touches period entry stop "
            "net_15m_pct net_30m_pct "
            "net_60m_pct net_120m_pct"
        ).split()
    )

    result = dict(

        version="V4",

        days=days,

        stake=stake,

        maxpos=maxpos,

        coins=len(symbols),

        selected_train=(
            selected
            or "Ingen modell med minst 20 trades"
        ),

        qualified=chosen is not None,

        train_period=[
            stamp(start),
            stamp(split)
        ],

        validation_period=[
            stamp(split),
            stamp(end)
        ],

        validation_days=(
            end-split
        )//86400,

        diagnostics=diagnostics,

        comparison=[

            dict(

                variant=a["variant"],

                train_net=a["net_usdt"],

                val_net=b["net_usdt"],

                val_trades=b["trades"],

                val_winrate=b["winrate"],

                val_pf=b["profit_factor"],

                val_dd=b["max_realized_drawdown"]

            )

            for a,b in zip(
                train,
                validation
            )
        ]
    )

    atomic_json(
        RESULT,
        result
    )

    print(
        "BACKTEST COMPLETE",
        flush=True
    )

    print(
        json.dumps(
            result,
            indent=2
        ),
        flush=True
    )


# ============================================================
# EXISTING MOMENTUM MOCK ENGINE
# New V4 strategy is evaluated in backtest only.
# ============================================================

def ema(vals,n):

    if len(vals)<n:
        return None

    x = sum(vals[:n])/n

    for v in vals[n:]:

        x += (v-x)*2/(n+1)

    return x


def signal(one,five):

    if len(one)<60 or len(five)<60:
        return None,"WARMUP"

    t,o,h,l,c,v = one[-1]

    if (
        t+60<time.time()-90
        or five[-1][0]+300<time.time()-390
    ):
        return None,"STALE"

    if t-one[-21][0]!=1200:
        return None,"GAP"

    close5 = [x[4] for x in five]

    fast = ema(close5,20)
    slow = ema(close5,50)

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

    pull = (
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
        not (pull or breakout)
        or c-e>3*a
    ):

        return None,"SETUP"

    risk = max(
        c*.0035,
        a*1.8
    )

    if risk>c*.012:
        return None,"RISK"

    return dict(
        time=t,
        close=c,
        atr=a,
        distance=risk,
        setup="PULLBACK" if pull else "BREAKOUT"
    ),"SIGNAL"


def find_signal(symbol):

    return signal(
        candles(symbol,1),
        candles(symbol,5)
    )


class Engine:

    def __init__(self):

        self.on = False

        self.coins = DEFAULT.copy()
        self.stake = 100.0
        self.maxpos = 5

        self.positions = {}
        self.cooldown = {}
        self.last_signal = {}
        self.scan = {}

        self.chat_id = None

        self.stats = dict(
            trades=0,
            wins=0,
            losses=0,
            net=0.0
        )

        self.load()

        ensure_log()

        closed = {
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

        d = json.loads(
            STATE.read_text(
                encoding="utf-8"
            )
        )

        self.coins = list(
            dict.fromkeys(
                normalize_symbol(s)
                for s in d.get(
                    "coins",
                    DEFAULT
                )
            )
        )

        self.stake = float(
            d.get("stake",100)
        )

        self.maxpos = int(
            d.get("maxpos",5)
        )

        self.chat_id = (
            int(d["chat_id"])
            if d.get("chat_id")
            else None
        )

        self.cooldown = d.get(
            "cooldown",{}
        )

        self.last_signal = d.get(
            "last_signal",{}
        )

        self.stats.update(
            d.get("stats",{})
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

        for sym,old in d.get(
            "positions",{}
        ).items():

            p = dict(old)

            p.setdefault(
                "symbol",sym
            )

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

                "entry",
                "stake",
                "qty",
                "initial_stop",
                "stop",
                "opened",
                "atr"

            ):

                if (

                    not math.isfinite(float(p[key]))

                    or float(p[key])<=0

                ):

                    raise RuntimeError(
                        "Invalid saved position: "
                        + sym
                    )

            if p["initial_stop"]>=p["entry"]:

                raise RuntimeError(
                    "Invalid saved stop"
                )

            self.positions[sym] = p

        self.on = False


    def save(self):

        atomic_json(
            STATE,
            dict(
                engine_on=self.on,
                coins=self.coins,
                stake=self.stake,
                maxpos=self.maxpos,
                positions=self.positions,
                cooldown=self.cooldown,
                last_signal=self.last_signal,
                stats=self.stats,
                chat_id=self.chat_id
            )
        )


    def status(self):

        s = self.stats
        n = s["trades"]

        return (

            "🤖 MP TRENDLINE 30M V4\n\n"

            "Mode: MOCK ONLY\n"

            f'Engine: {"ON" if self.on else "OFF"}\n'

            f"Coins: {len(self.coins)}\n"

            f"Stake: {self.stake:.2f} USDT\n"

            f"Open: {len(self.positions)}/{self.maxpos}\n\n"

            "Mock: tidigare Momentum\n"

            "Backtest: Trendline 30m\n"

            "Safety line: 2 eller 3 bottnar\n\n"

            f"Trades: {n}\n"

            f'Wins: {s["wins"]}\n'

            f'Winrate: {100*s["wins"]/n if n else 0:.2f}%\n'

            f'Netto: {s["net"]:+.4f} USDT\n\n'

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

        p=dict(
            symbol=sym,
            setup=s["setup"],
            entry=entry,
            stake=self.stake,
            qty=self.stake/entry,
            initial_stop=stop,
            stop=stop,
            highest=entry,
            lowest=entry,
            active=False,
            opened=now,
            atr=s["atr"],
            trade_id=f"{sym}-{time.time_ns()}"
        )

        self.positions[sym]=p

        self.save()

        return (

            f"🟢 ENTRY {sym} | MOCK\n"

            f'{s["setup"]}\n'

            f'Stake: {p["stake"]:.2f} USDT\n'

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
            p["stake"]
            + p["qty"]*px
        )

        net=gross-fees

        hi=max(
            p["highest"],
            px
        )

        lo=min(
            p["lowest"],
            px
        )

        row=dict(
            time=stamp(now),
            symbol=sym,
            setup=p.get("setup","UNKNOWN"),
            entry_time=stamp(p["opened"]),
            exit_time=stamp(now),
            entry=p["entry"],
            exit=px,
            stake=p["stake"],
            initial_stop=p["initial_stop"],
            final_stop=p["stop"],
            highest=hi,
            lowest=lo,
            mfe_pct=100*(hi/p["entry"]-1),
            mae_pct=100*(lo/p["entry"]-1),
            duration_min=(now-p["opened"])/60,
            gross_pnl=gross,
            fees=fees,
            net_pnl=net,
            reason=reason,
            trail_active=p["active"],
            trade_id=p["trade_id"]
        )

        append_trade(row)

        self.stats["trades"]+=1

        self.stats[
            "wins" if net>0 else "losses"
        ]+=1

        self.stats["net"]+=net

        del self.positions[sym]

        self.cooldown[sym]=now+300

        self.save()

        return (

            f'{"🟢" if net>0 else "🔴"} EXIT {sym}\n'

            f"{reason}\n"

            f'Entry: {p["entry"]:.8g}\n'

            f"Exit: {px:.8g}\n"

            f"Gross: {gross:+.4f}\n"

            f"Fees: {fees:.4f}\n"

            f"Netto: {net:+.4f} USDT"

        )


    def manage(self,sym,bid):

        p=self.positions[sym]

        p["highest"]=max(
            p["highest"],
            bid
        )

        p["lowest"]=min(
            p["lowest"],
            bid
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

        if time.time()-p["opened"]>=3600:

            return self.close(
                sym,bid,"TIME_EXIT"
            )

        risk=(
            p["entry"]-p["initial_stop"]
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
                f"🔔 {sym}: 2R nått.\n"
                f'SL: {p["stop"]:.8g}'
            )

        return None


# ============================================================
# TELEGRAM BOT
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
            "Missing TELEGRAM_TOKEN"
        )

    e=Engine()

    proc=None

    owner=(
        os.getenv("TELEGRAM_CHAT_ID")
        or os.getenv("CHAT_ID")
    )

    if owner:

        e.chat_id=int(owner)

        e.save()

    keys=ReplyKeyboardMarkup(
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


    async def reply(u,text):

        for i in range(
            0,
            len(text),
            3800
        ):

            await u.effective_message.reply_text(
                text[i:i+3800],
                reply_markup=keys
            )


    async def notify(app,msg):

        if msg and e.chat_id:

            try:

                await app.bot.send_message(
                    chat_id=e.chat_id,
                    text=msg
                )

            except Exception as ex:

                log.warning(
                    "Telegram send failed: %s",
                    type(ex).__name__
                )


    async def scan_loop(app):

        last={}

        while True:

            if e.on:

                for sym in e.coins.copy():

                    if (

                        not e.on

                        or len(e.positions)>=e.maxpos

                    ):

                        break

                    if (

                        sym in e.positions

                        or time.time()<e.cooldown.get(sym,0)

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

                        e.scan[sym]=reason

                        if (

                            not s

                            or e.last_signal.get(sym)==s["time"]

                            or not e.on

                        ):

                            continue

                        bid,ask=await asyncio.to_thread(
                            ticker,
                            sym
                        )

                        if (

                            not e.on

                            or time.time()-(s["time"]+60)>90

                        ):

                            continue

                        e.last_signal[sym]=s["time"]

                        e.save()

                        await notify(
                            app,
                            e.open(
                                sym,s,bid,ask
                            )
                        )

                    except Exception as ex:

                        e.scan[sym]=(
                            "ERROR "
                            +type(ex).__name__
                        )

                        log.warning(
                            "Scan %s: %s",
                            sym,
                            ex
                        )

            await asyncio.sleep(3)


    async def position_loop(app):

        while True:

            for sym,p in list(
                e.positions.items()
            ):

                try:

                    bid,_=await asyncio.to_thread(
                        ticker,
                        sym
                    )

                    if e.positions.get(sym) is p:

                        await notify(
                            app,
                            e.manage(sym,bid)
                        )

                except Exception as ex:

                    log.warning(
                        "Manage %s: %s",
                        sym,
                        ex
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

        for t in app.bot_data.get(
            "tasks",[]
        ):

            t.cancel()

        await asyncio.gather(
            *app.bot_data.get("tasks",[]),
            return_exceptions=True
        )

        if proc and proc.poll() is None:

            proc.terminate()


    def running():

        return (

            proc is not None

            and proc.poll() is None

        )


    async def export(u,paths):

        for path in paths:

            if (

                path in (
                    TRADES,
                    SUMMARY,
                    RESULT,
                    SIGNAL_CSV
                )

                and (
                    running()
                    or not RESULT.exists()
                )

            ):

                await reply(
                    u,
                    "Backtest ännu inte färdigt."
                )

                continue

            if not path.exists():

                await reply(
                    u,
                    f"Saknar {path.name}"
                )

                continue

            with path.open("rb") as f:

                await u.effective_message.reply_document(
                    document=f,
                    filename=path.name
                )


    async def command(u,ctx):

        nonlocal proc

        cmd=(
            u.effective_message.text
            .split()[0]
            .split("@")[0]
            .lower()[1:]
        )

        args=ctx.args

        if u.effective_chat.type!="private":
            return

        if e.chat_id is None and cmd=="start":

            e.chat_id=u.effective_chat.id

            e.save()

        if u.effective_chat.id!=e.chat_id:

            await reply(
                u,
                "Åtkomst nekad."
            )

            return

        try:

            if cmd in (
                "start","status","pnl"
            ):

                await reply(
                    u,
                    e.status()
                )


            elif cmd=="engine_on":

                if running():

                    return await reply(
                        u,
                        "Vänta tills backtestet är klart."
                    )

                e.on=True

                e.save()

                await reply(
                    u,
                    "MOCK ENGINE ON\n"
                    "Tidigare Momentum, inte V4."
                )


            elif cmd=="engine_off":

                e.on=False

                e.save()

                await reply(
                    u,
                    "ENGINE OFF\n"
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

                    e.stake=value

                    e.save()

                await reply(
                    u,
                    f"Stake: {e.stake:.2f} USDT\n"
                    "/stake 100"
                )


            elif cmd=="maxpos":

                if args:

                    value=int(args[0])

                    if not 1<=value<=20:

                        raise ValueError(
                            "Använd /maxpos 5"
                        )

                    e.maxpos=value

                    e.save()

                await reply(
                    u,
                    f"Max trades: {e.maxpos}\n"
                    "/maxpos 5"
                )


            elif cmd=="coins":

                if args:

                    if e.positions:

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

                    e.coins=vals

                    e.save()

                await reply(

                    u,

                    "Coins:\n"

                    + "\n".join(e.coins)

                    + "\n\n/coins BTC ETH SOL"

                )


            elif cmd=="open":

                lines=[

                    f"{sym}\n"

                    f'Entry: {p["entry"]:.8g}\n'

                    f'SL: {p["stop"]:.8g}\n'

                    f'Trail: {"ON" if p["active"] else "OFF"}'

                    for sym,p in e.positions.items()

                ]

                await reply(
                    u,
                    "\n\n".join(lines)
                    or "Inga öppna trades."
                )


            elif cmd=="trades":

                rows=read_csv(MOCK)[-10:]

                await reply(
                    u,
                    "\n".join(

                        f'{r["symbol"]} '

                        f'{float(r["net_pnl"]):+.4f} USDT '

                        f'| {r.get("reason","")}'

                        for r in reversed(rows)

                    )

                    or "Ingen historik."
                )


            elif cmd=="stats":

                path=(

                    TRADES

                    if args and args[0]=="backtest"

                    else MOCK

                )

                if path==TRADES and (

                    running()

                    or not RESULT.exists()

                ):

                    raise ValueError(
                        "Backtest inte färdigt."
                    )

                rows=read_csv(path)

                if path==TRADES:

                    lines=[]

                    for v in sorted({

                        r.get("variant") or "UNKNOWN"

                        for r in rows

                    }):

                        g=metrics([

                            r for r in rows

                            if r.get("variant")==v

                        ])

                        lines.append(

                            f'{v}: {g["trades"]} trades '

                            f'| {g["net"]:+.4f} USDT'

                        )

                    return await reply(

                        u,

                        "\n".join(lines)

                        or "Inga trades."

                    )

                m=metrics(rows)

                n=m["trades"]

                lines=[

                    f"Trades: {n}\n"

                    f'Winrate: {100*m["wins"]/n if n else 0:.2f}%\n'

                    f'Netto: {m["net"]:+.4f} USDT'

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

                            f'{k}: {g["trades"]} '

                            f'| {g["net"]:+.4f} USDT'

                        )

                await reply(
                    u,
                    "\n".join(lines)
                )


            elif cmd=="reset":

                if e.positions:

                    raise ValueError(
                        "Kan inte nollställa med öppna trades."
                    )

                if args!=["confirm"]:

                    return await reply(
                        u,
                        "/reset confirm\n"
                        "CSV-historiken behålls."
                    )

                e.stats=dict(
                    trades=0,
                    wins=0,
                    losses=0,
                    net=0.0
                )

                e.save()

                await reply(
                    u,
                    "Statistik nollställd."
                )


            # BACKTEST V4

            elif cmd=="backtest":

                if running():

                    return await reply(
                        u,
                        "Backtest kör redan."
                    )

                days=int(
                    args[0]
                ) if args else 30

                if not 10<=days<=60:

                    raise ValueError(
                        "Använd /backtest 30 (10-60 dagar)"
                    )

                script=Path(
                    __file__
                ).resolve()

                e.on=False

                e.save()

                RESULT.unlink(
                    missing_ok=True
                )

                with BT_LOG.open(
                    "w",
                    encoding="utf-8"
                ) as out:

                    proc=subprocess.Popen(
                        [
                            sys.executable,
                            "-u",
                            str(script),
                            "--backtest",
                            str(days),
                            str(e.stake),
                            ",".join(e.coins),
                            str(e.maxpos)
                        ],
                        stdout=out,
                        stderr=subprocess.STDOUT
                    )

                await reply(

                    u,

                    "🚀 MP TRENDLINE 30M V4\n\n"

                    f"Days: {days}\n"

                    f"Coins: {len(e.coins)}\n"

                    f"Stake: {e.stake:.2f} USDT\n"

                    f"Max trades: {e.maxpos}\n\n"

                    "4 modeller testas.\n"

                    "Ingen fast TP.\n"

                    "Ingen time exit.\n"

                    "Ingen procent-trailing.\n\n"

                    "Säkerhetslinjen styr.\n"

                    "/backtest_status"

                )


            elif cmd=="backtest_status":

                state=(

                    "BACKTEST KÖR"

                    if running()

                    else "BACKTEST FEL"

                    if proc and proc.returncode

                    else "BACKTEST KLAR/STOPPAD"

                )

                tail=(

                    BT_LOG.read_text(
                        encoding="utf-8",
                        errors="replace"
                    )[-3300:]

                    if BT_LOG.exists()

                    else "Ingen logg."

                )

                await reply(
                    u,
                    state+"\n\n"+tail
                )


            elif cmd=="backtest_result":

                if (

                    running()

                    or not RESULT.exists()

                ):

                    return await reply(
                        u,
                        "Inget färdigt resultat.\n"
                        "/backtest_status"
                    )

                d=json.loads(
                    RESULT.read_text()
                )

                if d.get("version")!="V4":

                    return await reply(
                        u,
                        "Kör ett nytt /backtest 30 för V4."
                    )

                text=(

                    "📈 TRENDLINE V4\n\n"

                    f"Vald på träning: "
                    f"{d.get('selected_train','-')}\n"

                    f"Validering: "
                    f"{d.get('validation_days','-')} dagar\n"

                )

                for r in d.get(
                    "comparison",[]
                ):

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

                        f"DD: {r['val_dd']:.2f}\n"

                    )

                await reply(

                    u,

                    text

                    + "\nIngen strategi aktiveras automatiskt."

                    + "\n\n/export_backtest"

                )


            elif cmd=="export_trades":

                await export(
                    u,[MOCK]
                )


            elif cmd=="export_backtest":

                await export(
                    u,
                    [
                        TRADES,
                        SUMMARY,
                        RESULT,
                        SIGNAL_CSV
                    ]
                )


            elif cmd=="export_all":

                await export(
                    u,
                    [
                        MOCK,
                        TRADES,
                        SUMMARY,
                        RESULT,
                        SIGNAL_CSV
                    ]
                )


        except (ValueError,TypeError) as ex:

            await reply(
                u,
                str(ex) or "Ogiltigt värde."
            )


        except Exception as ex:

            log.exception(
                "Command %s",
                cmd
            )

            await reply(
                u,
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

    for name in (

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

    ):

        app.add_handler(
            CommandHandler(
                name,
                command
            )
        )

    log.info(
        "Starting MP Trendline V4"
    )

    app.run_polling()


# ============================================================
# START PROGRAM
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
