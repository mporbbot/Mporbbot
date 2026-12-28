
import os
import csv
import json
import time
import math
import asyncio
import logging
import subprocess
import sys
import io

from pathlib import Path
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from bisect import bisect_right

import requests
from telegram import ReplyKeyboardMarkup
from telegram.ext import Application, CommandHandler


logging.basicConfig(level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("momentum_mock")

BASE = "https://api.kucoin.com"

STATE = Path("momentum_mock_state.json")
LOG = Path("momentum_mock_trades.csv")

BT_LOG = Path("momentum_backtest.log")
BT_RESULT = Path("momentum_backtest_results.json")
BT_TRADES = Path("momentum_backtest_trades.csv")
BT_PROCESS = None

PERIOD = {
    "1min": 60,
    "5min": 300,
}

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

HEADERS = [
    "time",
    "symbol",
    "setup",
    "entry_time",
    "exit_time",
    "entry",
    "exit",
    "stake",
    "initial_stop",
    "final_stop",
    "highest",
    "lowest",
    "mfe_pct",
    "mae_pct",
    "duration_min",
    "gross_pnl",
    "fees",
    "net_pnl",
    "reason",
    "trail_active",
]

KEYBOARD = ReplyKeyboardMarkup(
    [
        ["/status", "/pnl", "/stats"],
        ["/engine_on", "/engine_off", "/open"],
        ["/stake", "/coins", "/maxpos"],
        ["/trades", "/reset"],
        ["/backtest", "/backtest_status"],
        ["/backtest_result", "/export_backtest"],
        ["/export_trades", "/export_all"],
    ],
    resize_keyboard=True,
)


def stamp(ts=None):
    if ts is None:
        ts = time.time()

    return datetime.fromtimestamp(
        ts, timezone.utc
    ).isoformat()


def ema(values, period):
    if len(values) < period:
        return None

    value = sum(values[:period]) / period

    for x in values[period:]:
        value += (
            x - value
        ) * 2 / (period + 1)

    return value


def read_rows(path):
    if not path.exists():
        return []

    with path.open(
        encoding="utf-8",
        newline=""
    ) as f:
        return list(csv.DictReader(f))


def write_rows(path, rows):
    temp = path.with_suffix(".tmp")

    with temp.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=HEADERS,
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(rows)

    temp.replace(path)


def ensure_csv(path):
    if not path.exists() or path.stat().st_size == 0:
        write_rows(path, [])
        return

    with path.open(
        encoding="utf-8",
        newline=""
    ) as f:

        old_headers = next(csv.reader(f), [])

    # Behåll äldre affärer när CSV-formatet uppdateras.
    if old_headers != HEADERS:
        rows = read_rows(path)

        for row in rows:
            if not row.get("setup"):
                row["setup"] = "UNKNOWN"

        write_rows(path, rows)


@dataclass
class Position:
    symbol: str
    entry: float
    qty: float
    stake: float
    initial_stop: float
    stop: float
    highest: float
    active: bool
    opened: int
    atr: float
    setup: str
    lowest: float = None


def trade_result(
    p,
    exit_price,
    exit_ts,
    fee,
    reason
):
    gross = p.qty * (
        exit_price - p.entry
    )

    fees = fee * (
        p.stake + p.qty * exit_price
    )

    net = gross - fees

    highest = max(p.highest, exit_price)

    lowest = (
        min(p.lowest, exit_price)
        if p.lowest is not None
        else None
    )

    return {
        "time": stamp(exit_ts),
        "symbol": p.symbol,
        "setup": p.setup,
        "entry_time": stamp(p.opened),
        "exit_time": stamp(exit_ts),
        "entry": round(p.entry, 12),
        "exit": round(exit_price, 12),
        "stake": p.stake,
        "initial_stop": p.initial_stop,
        "final_stop": p.stop,
        "highest": highest,
        "lowest": lowest,
        "mfe_pct": (
            highest / p.entry - 1
        ) * 100,
        "mae_pct": (
            (lowest / p.entry - 1) * 100
            if lowest is not None
            else None
        ),
        "duration_min": (
            exit_ts - p.opened
        ) / 60,
        "gross_pnl": gross,
        "fees": fees,
        "net_pnl": net,
        "reason": reason,
        "trail_active": p.active,
    }


def summarize(rows):
    results = []

    for row in rows:
        try:
            value = float(row["net_pnl"])

            if math.isfinite(value):
                results.append(value)

        except (ValueError, KeyError, TypeError):
            continue

    wins = [x for x in results if x > 0]
    losses = [x for x in results if x < 0]

    total = sum(results)
    gross_wins = sum(wins)
    gross_losses = abs(sum(losses))

    equity = 0.0
    peak = 0.0
    max_dd = 0.0

    for x in results:
        equity += x
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)

    return {
        "trades": len(results),
        "wins": len(wins),
        "losses": len(losses),
        "winrate": (
            100 * len(wins) / len(results)
            if results else 0
        ),
        "net": total,
        "avg_win": (
            gross_wins / len(wins)
            if wins else 0
        ),
        "avg_loss": (
            gross_losses / len(losses)
            if losses else 0
        ),
        "avg_trade": (
            total / len(results)
            if results else 0
        ),
        "profit_factor": (
            gross_wins / gross_losses
            if gross_losses > 0
            else None
        ),
        "max_drawdown": max_dd,
    }


def grouped_stats(rows, key):
    groups = {}

    for row in rows:
        name = row.get(key) or "UNKNOWN"
        groups.setdefault(name, []).append(row)

    return {
        name: summarize(group)
        for name, group in groups.items()
    }


class Bot:

    def __init__(self, load_state=True):

        self.session = requests.Session()

        self.engine_on = False
        self.coins = DEFAULT_COINS.copy()
        self.stake = 100.0
        self.maxpos = 5

        self.fee = 0.001
        self.slippage = 0.0002

        self.positions = {}
        self.last_signal = {}
        self.cooldown = {}
        self.scan = {}
        self._candle_cache = {}

        self.chat_id = None

        self.stats = {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "net": 0.0,
        }

        if load_state:
            self.load()

    def load(self):

        if not STATE.exists():
            return

        try:
            d = json.loads(
                STATE.read_text(encoding="utf-8")
            )

            # Inga nya entries automatiskt efter omstart.
            self.engine_on = False

            self.coins = d.get(
                "coins", self.coins
            )

            self.stake = float(
                d.get("stake", self.stake)
            )

            self.maxpos = int(
                d.get("maxpos", self.maxpos)
            )

            self.positions = {
                s: Position(**p)
                for s, p in d.get(
                    "positions", {}
                ).items()
            }

            self.last_signal = d.get(
                "last_signal", {}
            )

            self.cooldown = d.get(
                "cooldown", {}
            )

            self.stats = d.get(
                "stats", self.stats
            )

            self.chat_id = d.get("chat_id")

        except Exception:
            self.engine_on = False
            log.exception("State load error")

    def save(self):

        data = {
            "engine_on": self.engine_on,
            "coins": self.coins,
            "stake": self.stake,
            "maxpos": self.maxpos,
            "positions": {
                s: asdict(p)
                for s, p in self.positions.items()
            },
            "last_signal": self.last_signal,
            "cooldown": self.cooldown,
            "stats": self.stats,
            "chat_id": self.chat_id,
        }

        temp = STATE.with_suffix(".tmp")

        temp.write_text(
            json.dumps(data, indent=2),
            encoding="utf-8",
        )

        temp.replace(STATE)

    def get(self, endpoint, params):

        r = self.session.get(
            BASE + endpoint,
            params=params,
            timeout=12,
        )

        r.raise_for_status()
        d = r.json()

        if (
            d.get("code") != "200000"
            or d.get("data") is None
        ):
            raise RuntimeError(str(d)[:200])

        return d["data"]

    def candles(self, symbol, tf, count):

        end = int(time.time())
        key = (symbol, tf, count)

        cached = self._candle_cache.get(key)

        if (
            cached is not None
            and cached[0] == end // PERIOD[tf]
        ):
            return cached[1]

        raw = self.get(
            "/api/v1/market/candles",
            {
                "symbol": symbol,
                "type": tf,
                "startAt": end - PERIOD[tf] * (count + 12),
                "endAt": end,
            },
        )

        rows = []

        for c in reversed(raw):

            t = int(c[0])

            if t + PERIOD[tf] > end:
                continue

            rows.append({
                "time": t,
                "open": float(c[1]),
                "close": float(c[2]),
                "high": float(c[3]),
                "low": float(c[4]),
                "volume": float(c[5]),
            })

        result = rows[-count:]

        self._candle_cache[key] = (
            end // PERIOD[tf],
            result,
        )

        return result

    def ticker(self, symbol):

        d = self.get(
            "/api/v1/market/orderbook/level1",
            {"symbol": symbol},
        )

        last = float(d.get("price") or 0)
        bid = float(d.get("bestBid") or last)
        ask = float(d.get("bestAsk") or last)

        if (
            not all(math.isfinite(x) for x in (last, bid, ask))
            or min(last, bid, ask) <= 0
        ):
            raise RuntimeError("Invalid ticker")

        return last, bid, ask

    def signal(self, symbol):

        one = self.candles(
            symbol, "1min", 100
        )

        five = self.candles(
            symbol, "5min", 100
        )

        if (
            not one
            or one[-1]["time"] + 60 < time.time() - 90
        ):
            self.scan[symbol] = "STALE"
            return None

        if (
            self.last_signal.get(symbol)
            == one[-1]["time"]
        ):
            return None

        sig, reason = self.signal_from_history(
            one, five
        )

        self.scan[symbol] = reason

        return sig

    @staticmethod
    def signal_from_history(one, five):

        # Samma strategi som tidigare.
        if len(one) < 60 or len(five) < 60:
            return None, "WARMUP"

        c = one[-1]
        prev = one[-2]
        price = c["close"]

        closes = [
            x["close"] for x in five
        ]

        fast = ema(closes, 20)
        slow = ema(closes, 50)

        if not fast > slow or price < slow:
            return None, "TREND"

        e = ema(
            [x["close"] for x in one],
            20,
        )

        atr = sum(
            max(
                one[i]["high"] - one[i]["low"],
                abs(
                    one[i]["high"]
                    - one[i - 1]["close"]
                ),
                abs(
                    one[i]["low"]
                    - one[i - 1]["close"]
                ),
            )
            for i in range(
                len(one) - 14,
                len(one),
            )
        ) / 14

        if not 0.0005 <= atr / price <= 0.008:
            return None, "ATR"

        avg = sum(
            x["volume"]
            for x in one[-21:-1]
        ) / 20

        if (
            avg <= 0
            or c["volume"] < avg * 0.85
        ):
            return None, "VOLUME"

        if (
            c["close"] <= c["open"]
            or c["high"] - c["low"] > 3 * atr
        ):
            return None, "CANDLE"

        pullback = (
            min(
                x["low"]
                for x in one[-5:-1]
            ) <= e + atr * 0.4
            and price > e
            and price > prev["high"]
        )

        breakout = (
            price > max(
                x["high"]
                for x in one[-9:-1]
            )
            and c["volume"] >= avg * 1.15
        )

        if (
            not (pullback or breakout)
            or price - e > 3 * atr
        ):
            return None, "SETUP"

        distance = max(
            price * 0.0035,
            atr * 1.8,
        )

        if distance > price * 0.012:
            return None, "RISK"

        return {
            "close": price,
            "atr": atr,
            "distance": distance,
            "time": c["time"],
            "setup": (
                "PULLBACK"
                if pullback
                else "BREAKOUT"
            ),
        }, "SIGNAL"

    def new_position(
        self,
        symbol,
        signal,
        entry,
        opened,
        stake,
    ):

        stop = entry - signal["distance"]

        return Position(
            symbol=symbol,
            entry=entry,
            qty=stake / entry,
            stake=stake,
            initial_stop=stop,
            stop=stop,
            highest=entry,
            active=False,
            opened=opened,
            atr=signal["atr"],
            setup=signal["setup"],
            lowest=entry,
        )

    def tighten(self, p, high):

        p.highest = max(
            p.highest, high
        )

        risk = p.entry - p.initial_stop

        be = (
            p.entry * (1 + self.fee)
            / (
                (1 - self.fee)
                * (1 - self.slippage)
            )
        )

        if high >= p.entry + max(
            risk, p.entry * 0.0045
        ):
            p.stop = max(
                p.stop,
                be + p.entry * 0.0003,
            )

        if high >= p.entry + 2 * risk:
            p.active = True

        if p.active:
            p.stop = max(
                p.stop,
                be + p.entry * 0.0025,
                p.highest - max(
                    p.atr * 1.5,
                    p.entry * 0.0025,
                ),
            )

    def close(self, symbol, reason, bid):

        p = self.positions[symbol]

        exit_price = bid * (
            1 - self.slippage
        )

        row = trade_result(
            p,
            exit_price,
            int(time.time()),
            self.fee,
            reason,
        )

        ensure_csv(LOG)

        with LOG.open(
            "a",
            newline="",
            encoding="utf-8"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=HEADERS,
            )

            writer.writerow(row)

        net = row["net_pnl"]

        self.stats["trades"] += 1

        self.stats[
            "wins" if net > 0 else "losses"
        ] += 1

        self.stats["net"] += net

        self.cooldown[symbol] = (
            int(time.time()) + 300
        )

        del self.positions[symbol]
        self.save()

        emoji = "✅" if net > 0 else "❌"

        return (
            f"{emoji} EXIT {symbol} | MOCK\n\n"
            f"Setup: {p.setup}\n"
            f"Entry: {p.entry:.6f}\n"
            f"Exit: {exit_price:.6f}\n"
            f"Avgifter: {row['fees']:.4f} USDT\n"
            f"Netto: {net:+.4f} USDT\n"
            f"Max uppgång: {row['mfe_pct']:.2f}%\n"
            f"Orsak: {reason}"
        )

    def step(self):

        messages = []

        # Hantera befintliga trades även när
        # nya entries har stängts av.
        for symbol in list(self.positions):

            try:
                p = self.positions[symbol]

                _, bid, _ = self.ticker(symbol)

                if p.lowest is not None:
                    p.lowest = min(
                        p.lowest, bid
                    )

                if (
                    bid <= p.stop
                    or time.time() - p.opened >= 3600
                ):

                    if bid <= p.stop:
                        reason = (
                            "TRAIL_STOP"
                            if p.active
                            else "BREAK_EVEN"
                            if p.stop >= p.entry
                            else "STOP_LOSS"
                        )
                    else:
                        reason = "TIME_EXIT"

                    messages.append(
                        self.close(
                            symbol, reason, bid
                        )
                    )

                else:
                    was_active = p.active
                    self.tighten(p, bid)
                    self.save()

                    if p.active and not was_active:
                        messages.append(
                            f"🟡 TRAILING AKTIVERAD\n\n"
                            f"{symbol}\n"
                            f"2R uppnått\n"
                            f"Ny SL: {p.stop:.6f}"
                        )

            except Exception:
                log.exception(
                    "Position error: %s", symbol
                )

        if not self.engine_on:
            return messages

        for symbol in self.coins:

            if len(self.positions) >= self.maxpos:
                break

            if (
                symbol in self.positions
                or time.time() < self.cooldown.get(symbol, 0)
            ):
                continue

            try:
                s = self.signal(symbol)

                if not s:
                    continue

                self.last_signal[symbol] = s["time"]
                self.save()

                _, bid, ask = self.ticker(symbol)

                if (
                    (ask - bid) / ask > 0.0008
                    or ask < bid
                ):
                    self.scan[symbol] = "SPREAD"
                    continue

                entry = ask * (
                    1 + self.slippage
                )

                if abs(
                    entry / s["close"] - 1
                ) > 0.0015:

                    self.scan[symbol] = "PRICE_MOVED"
                    continue

                p = self.new_position(
                    symbol,
                    s,
                    entry,
                    int(time.time()),
                    self.stake,
                )

                self.positions[symbol] = p
                self.save()

                messages.append(
                    f"🟢 ENTRY {symbol} | MOCK\n\n"
                    f"Setup: {p.setup}\n"
                    f"Stake: {p.stake:.2f} USDT\n"
                    f"Entry: {entry:.6f}\n"
                    f"SL: {p.stop:.6f}\n"
                    f"2R: {entry + 2 * (entry - p.stop):.6f}\n"
                    "Trailing: Ej aktiv"
                )

            except Exception:
                log.exception(
                    "Signal error: %s", symbol
                )

        return messages

    def status(self):

        n = self.stats["trades"]
        w = self.stats["wins"]

        winrate = (
            100 * w / n
            if n else 0
        )

        scan_text = "\n".join(
            f"{k}: {v}"
            for k, v in self.scan.items()
        )

        return (
            "📊 MOMENTUM LONG | MOCK\n\n"
            f"Engine: {'ON' if self.engine_on else 'OFF'}\n"
            f"Coins: {len(self.coins)}\n"
            f"Stake: {self.stake:.2f} USDT\n"
            f"Open: {len(self.positions)}/{self.maxpos}\n\n"
            f"Trades: {n}\n"
            f"Wins: {w}\n"
            f"Winrate: {winrate:.2f}%\n"
            f"Netto: {self.stats['net']:+.4f} USDT\n\n"
            f"{scan_text}"
        )


ENGINE = None
ENGINE_LOCK = None


# ==========================================
# TELEGRAM
# ==========================================

async def start(update, context):

    ENGINE.chat_id = update.effective_chat.id
    ENGINE.save()

    await update.message.reply_text(
        "🤖 MOMENTUM LONG MOCK\n\n"
        "Chat ID sparat.\n"
        "CSV-export är tillgänglig.\n\n"
        + ENGINE.status(),
        reply_markup=KEYBOARD,
    )


async def status(update, context):

    await update.message.reply_text(
        ENGINE.status(),
        reply_markup=KEYBOARD,
    )


async def on(update, context):

    ENGINE.engine_on = True
    ENGINE.save()

    await update.message.reply_text(
        "✅ MOCK ENGINE ON",
        reply_markup=KEYBOARD,
    )


async def off(update, context):

    ENGINE.engine_on = False
    ENGINE.save()

    await update.message.reply_text(
        "⛔ ENGINE OFF\n"
        "Inga nya trades öppnas.\n"
        "Öppna trades övervakas fortfarande.",
        reply_markup=KEYBOARD,
    )


async def stake(update, context):

    if context.args:

        try:
            value = float(context.args[0])

            if (
                not math.isfinite(value)
                or not 1 <= value <= 100000
            ):
                raise ValueError()

            ENGINE.stake = value
            ENGINE.save()

        except ValueError:
            return await update.message.reply_text(
                "Använd /stake 100"
            )

    await update.message.reply_text(
        f"Stake: {ENGINE.stake:.2f} USDT",
        reply_markup=KEYBOARD,
    )


async def coins(update, context):

    if context.args:

        if ENGINE.positions:
            return await update.message.reply_text(
                "Vänta tills positionerna är stängda."
            )

        symbols = [
            x.upper()
            for x in context.args
        ]

        if (
            len(symbols) > 25
            or any(
                not s.endswith("-USDT")
                or len(s) > 25
                for s in symbols
            )
        ):
            return await update.message.reply_text(
                "Använd /coins ETH-USDT BTC-USDT"
            )

        ENGINE.coins = list(
            dict.fromkeys(symbols)
        )

        ENGINE.save()

    await update.message.reply_text(
        "🪙 Aktiva coins\n\n"
        + "\n".join(ENGINE.coins),
        reply_markup=KEYBOARD,
    )


async def maxpos(update, context):

    if context.args:

        try:
            value = int(context.args[0])

            if not 1 <= value <= 20:
                raise ValueError()

            ENGINE.maxpos = value
            ENGINE.save()

        except ValueError:
            return await update.message.reply_text(
                "Använd /maxpos 5"
            )

    await update.message.reply_text(
        f"Max öppna trades: {ENGINE.maxpos}",
        reply_markup=KEYBOARD,
    )


async def opened(update, context):

    if not ENGINE.positions:

        return await update.message.reply_text(
            "Inga öppna mocktrades.",
            reply_markup=KEYBOARD,
        )

    parts = []

    for symbol, p in ENGINE.positions.items():

        parts.append(
            f"{symbol}\n"
            f"Setup: {p.setup}\n"
            f"Entry: {p.entry:.6f}\n"
            f"SL: {p.stop:.6f}\n"
            f"2R: {p.entry + 2 * (p.entry - p.initial_stop):.6f}\n"
            f"Trailing: {'ON' if p.active else 'OFF'}"
        )

    await update.message.reply_text(
        "\n\n".join(parts)[:3900],
        reply_markup=KEYBOARD,
    )


async def pnl(update, context):

    await update.message.reply_text(
        ENGINE.status(),
        reply_markup=KEYBOARD,
    )


async def trades(update, context):

    rows = read_rows(LOG)[-10:]

    if not rows:

        return await update.message.reply_text(
            "Inga avslutade trades.",
            reply_markup=KEYBOARD,
        )

    parts = []

    for row in reversed(rows):

        parts.append(
            f"{row['symbol']}\n"
            f"Setup: {row.get('setup') or 'UNKNOWN'}\n"
            f"Netto: {float(row['net_pnl']):+.4f} USDT\n"
            f"Orsak: {row['reason']}"
        )

    await update.message.reply_text(
        "\n\n".join(parts)[:3900],
        reply_markup=KEYBOARD,
    )


async def reset(update, context):

    if ENGINE.positions:
        return await update.message.reply_text(
            "Kan inte nollställa med öppna trades."
        )

    if context.args != ["confirm"]:

        return await update.message.reply_text(
            "Skriv /reset confirm för att nollställa "
            "statistiken. CSV-historiken behålls."
        )

    ENGINE.stats = {
        "trades": 0,
        "wins": 0,
        "losses": 0,
        "net": 0.0,
    }

    ENGINE.save()

    await update.message.reply_text(
        "Statistik nollställd.",
        reply_markup=KEYBOARD,
    )


# ==========================================
# DETALJERAD STATISTIK
# ==========================================

async def stats_cmd(update, context):

    path = LOG
    title = "MOCKSTATISTIK"

    if context.args and context.args[0].lower() == "backtest":
        path = BT_TRADES
        title = "BACKTESTSTATISTIK"

    rows = read_rows(path)

    if not rows:
        return await update.message.reply_text(
            "Ingen statistik ännu."
        )

    total = summarize(rows)

    parts = [
        f"📊 {title}",
        "Hela CSV-historiken\n",
        f"Trades: {total['trades']}",
        f"Winrate: {total['winrate']:.2f}%",
        f"Netto: {total['net']:+.4f} USDT",
        f"Snittvinst: {total['avg_win']:.4f}",
        f"Snittförlust: {total['avg_loss']:.4f}",
        f"Netto/trade: {total['avg_trade']:+.4f}",
    ]

    pf = total["profit_factor"]

    if pf is not None:
        parts.append(
            f"Profit factor: {pf:.2f}"
        )

    parts.append("\nENTRYTYPER")

    for name, s in grouped_stats(
        rows, "setup"
    ).items():

        parts.append(
            f"{name}: {s['trades']} trades | "
            f"{s['winrate']:.1f}% | "
            f"{s['net']:+.2f} USDT"
        )

    parts.append("\nCOINS")

    groups = grouped_stats(
        rows, "symbol"
    )

    for name, s in sorted(
        groups.items(),
        key=lambda item: item[1]["net"],
        reverse=True,
    ):

        parts.append(
            f"{name}: {s['trades']} trades | "
            f"{s['winrate']:.1f}% | "
            f"{s['net']:+.2f} USDT"
        )

    parts.append("\nEXITORSaker")

    for name, s in grouped_stats(
        rows, "reason"
    ).items():

        parts.append(
            f"{name}: {s['trades']} | "
            f"{s['net']:+.2f} USDT"
        )

    message = "\n".join(parts)

    for i in range(0, len(message), 3900):

        await update.message.reply_text(
            message[i:i + 3900],
            reply_markup=KEYBOARD,
        )


# ==========================================
# CSV-EXPORT DIREKT TILL TELEGRAM
# ==========================================

async def send_csv(update, context, path):

    if not path.exists():

        return await update.message.reply_text(
            f"Ingen fil hittad: {path.name}"
        )

    if (
        path == BT_TRADES
        and BT_PROCESS is not None
        and BT_PROCESS.poll() is None
    ):

        return await update.message.reply_text(
            "Backtest kör fortfarande. Vänta tills "
            "det är klart innan du exporterar."
        )

    try:
        # Läs en kopia så filen inte behöver
        # hållas öppen medan Telegram skickar den.
        data = io.BytesIO(
            path.read_bytes()
        )

        data.name = path.name

        await context.bot.send_document(
            chat_id=update.effective_chat.id,
            document=data,
            filename=path.name,
            caption=f"📁 {path.name}",
            read_timeout=60,
            write_timeout=60,
        )

    except Exception:

        log.exception("CSV export error")

        await update.message.reply_text(
            "Kunde inte skicka CSV-filen."
        )


async def export_backtest(update, context):

    await send_csv(
        update,
        context,
        BT_TRADES,
    )


async def export_trades(update, context):

    await send_csv(
        update,
        context,
        LOG,
    )


async def export_all(update, context):

    await export_backtest(
        update, context
    )

    await export_trades(
        update, context
    )


# ==========================================
# BACKTEST VIA TELEGRAM
# ==========================================

async def backtest(update, context):

    global BT_PROCESS

    if (
        BT_PROCESS is not None
        and BT_PROCESS.poll() is None
    ):
        return await update.message.reply_text(
            "Backtest kör redan."
        )

    try:
        days = (
            int(context.args[0])
            if context.args else 30
        )

        if not 2 <= days <= 60:
            raise ValueError()

    except ValueError:
        return await update.message.reply_text(
            "Använd /backtest 30"
        )

    BT_RESULT.unlink(missing_ok=True)

    try:
        with BT_LOG.open(
            "w",
            encoding="utf-8"
        ) as out:

            BT_PROCESS = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    "--backtest",
                    str(days),
                    str(ENGINE.stake),
                    ",".join(ENGINE.coins),
                    str(ENGINE.maxpos),
                ],
                stdout=out,
                stderr=subprocess.STDOUT,
            )

    except Exception:

        log.exception("Backtest start error")

        return await update.message.reply_text(
            "Kunde inte starta backtest."
        )

    await update.message.reply_text(
        "📈 BACKTEST STARTAT\n\n"
        f"Dagar: {days}\n"
        f"Coins: {len(ENGINE.coins)}\n"
        f"Stake: {ENGINE.stake:.2f} USDT\n"
        f"Max trades: {ENGINE.maxpos}\n\n"
        "/backtest_status\n"
        "/backtest_result\n"
        "/export_backtest",
        reply_markup=KEYBOARD,
    )


async def backtest_status(update, context):

    if BT_PROCESS is not None:

        code = BT_PROCESS.poll()

        if code is None:
            header = "BACKTEST KÖR"
        elif code == 0:
            header = "BACKTEST KLART"
        else:
            header = f"BACKTEST MISSLYCKADES ({code})"

    elif BT_RESULT.exists():
        header = "BACKTEST KLART"
    else:
        header = "INGET AKTIVT BACKTEST"

    tail = (
        BT_LOG.read_text(
            encoding="utf-8",
            errors="replace"
        )[-3200:]
        if BT_LOG.exists()
        else "Ingen logg ännu."
    )

    await update.message.reply_text(
        header + "\n\n" + tail,
        reply_markup=KEYBOARD,
    )


async def backtest_result(update, context):

    if (
        BT_PROCESS is not None
        and BT_PROCESS.poll() is None
    ):

        return await update.message.reply_text(
            "Backtest kör fortfarande."
        )

    if not BT_RESULT.exists():

        return await update.message.reply_text(
            "Inget färdigt resultat. "
            "Se /backtest_status."
        )

    try:

        d = json.loads(
            BT_RESULT.read_text(
                encoding="utf-8"
            )
        )

        await update.message.reply_text(
            "📊 BACKTEST RESULTAT\n\n"
            + json.dumps(
                d,
                ensure_ascii=False,
                indent=2,
            )[:3200]
            + "\n\n/export_backtest"
            + "\n/stats backtest",
            reply_markup=KEYBOARD,
        )

    except Exception:

        await update.message.reply_text(
            "Kunde inte läsa resultatet."
        )


# ==========================================
# HISTORISKA DATA
# ==========================================

def historical(
    bot,
    symbol,
    tf,
    start,
    end,
):

    step = PERIOD[tf]
    rows = {}

    for cursor in range(
        start,
        end,
        step * 1400,
    ):

        raw = bot.get(
            "/api/v1/market/candles",
            {
                "symbol": symbol,
                "type": tf,
                "startAt": cursor,
                "endAt": min(
                    end,
                    cursor + step * 1400,
                ),
            },
        )

        for c in raw:

            t = int(c[0])

            if start <= t and t + step <= end:

                rows[t] = {
                    "time": t,
                    "open": float(c[1]),
                    "close": float(c[2]),
                    "high": float(c[3]),
                    "low": float(c[4]),
                    "volume": float(c[5]),
                }

        time.sleep(0.15)

    return sorted(
        rows.values(),
        key=lambda x: x["time"],
    )


# ==========================================
# BACKTESTMOTOR
# ==========================================

def run_backtest(
    days,
    stake,
    symbols,
    maxpos,
):

    if (
        not 2 <= days <= 60
        or not math.isfinite(stake)
        or stake <= 0
        or not 1 <= maxpos <= 20
    ):
        raise ValueError("Invalid backtest settings")

    # Läs inte mockbotens sparade positioner.
    bot = Bot(load_state=False)

    end = int(time.time()) // 300 * 300
    start_time = end - days * 86400

    events = {}
    data = {}
    trades = []
    positions = {}
    cooldown = {}

    BT_RESULT.unlink(missing_ok=True)

    for symbol in symbols:

        print(
            f"Hämtar historik: {symbol}",
            flush=True,
        )

        one = historical(
            bot,
            symbol,
            "1min",
            start_time - 7200,
            end,
        )

        five = historical(
            bot,
            symbol,
            "5min",
            start_time - 36000,
            end,
        )

        if (
            len(one) < days * 1440 * 0.95
            or len(five) < days * 288 * 0.95
        ):

            raise RuntimeError(
                "Incomplete data: " + symbol
            )

        data[symbol] = (
            one,
            five,
            [
                x["time"] + 300
                for x in five
            ],
        )

        for i, candle in enumerate(one):

            if candle["time"] >= start_time:

                events.setdefault(
                    candle["time"], []
                ).append((symbol, i))

        print(
            symbol,
            "1m:", len(one),
            "5m:", len(five),
            flush=True,
        )

    def finish(symbol, p, px, t, reason):

        # Samma kostnadsmodell som tidigare:
        # 0,02% slippage + 0,02% halvspread per sida.
        px *= 1 - 0.0004

        row = trade_result(
            p,
            px,
            t,
            bot.fee,
            reason,
        )

        trades.append(row)

        del positions[symbol]

        cooldown[symbol] = t + 360

    for t, batch in sorted(events.items()):

        # Öppna på nästa candles öppningspris.
        for symbol, i in batch:

            if len(positions) >= maxpos:
                break

            if (
                symbol in positions
                or t < cooldown.get(symbol, 0)
                or i < 100
            ):
                continue

            one, five, ht = data[symbol]

            candle = one[i]

            if one[i - 1]["time"] != t - 60:
                continue

            h = bisect_right(ht, t)

            signal, _ = bot.signal_from_history(
                one[i - 100:i],
                five[max(0, h - 100):h],
            )

            if not signal:
                continue

            entry = candle["open"] * 1.0004

            if abs(
                entry / signal["close"] - 1
            ) > 0.0015:
                continue

            positions[symbol] = (
                bot.new_position(
                    symbol,
                    signal,
                    entry,
                    t,
                    stake,
                )
            )

        # Kontrollera stop före flytt av trailing.
        for symbol, i in batch:

            if symbol not in positions:
                continue

            p = positions[symbol]

            candle = data[symbol][0][i]

            if candle["low"] <= p.stop:

                if p.active:
                    reason = "TRAIL_STOP"
                elif p.stop >= p.entry:
                    reason = "BREAK_EVEN"
                else:
                    reason = "STOP_LOSS"

                # Vi vet inte exakt vilken kurs som
                # uppnåddes före exit inom candlen.
                finish(
                    symbol,
                    p,
                    min(candle["open"], p.stop),
                    t,
                    reason,
                )

            elif t - p.opened >= 3600:

                p.lowest = min(
                    p.lowest,
                    candle["low"] * 0.9998,
                )

                p.highest = max(
                    p.highest,
                    candle["high"] * 0.9998,
                )

                finish(
                    symbol,
                    p,
                    candle["close"],
                    t,
                    "TIME_EXIT",
                )

            else:

                p.lowest = min(
                    p.lowest,
                    candle["low"] * 0.9998,
                )

                bot.tighten(
                    p,
                    candle["high"] * 0.9998,
                )

    for symbol, p in list(
        positions.items()
    ):

        finish(
            symbol,
            p,
            data[symbol][0][-1]["close"],
            end,
            "END_OF_TEST",
        )

    total = summarize(trades)

    result = {
        "days": days,
        "coins": symbols,
        "stake": stake,
        "maxpos": maxpos,
        "trades": total["trades"],
        "wins": total["wins"],
        "losses": total["losses"],
        "winrate": round(total["winrate"], 2),
        "net_usdt": round(total["net"], 4),
        "avg_win": round(total["avg_win"], 4),
        "avg_loss": round(total["avg_loss"], 4),
        "avg_trade": round(total["avg_trade"], 4),
        "profit_factor": (
            round(total["profit_factor"], 4)
            if total["profit_factor"] is not None
            else None
        ),
        "max_realized_drawdown": round(
            total["max_drawdown"], 4
        ),
        "trades_per_day": round(
            len(trades) / days, 2
        ),
        "total_fees": round(
            sum(x["fees"] for x in trades),
            4,
        ),
        "gross_after_execution_costs": round(
            sum(x["gross_pnl"] for x in trades),
            4,
        ),
        "setup_stats": {
            name: {
                "trades": s["trades"],
                "winrate": round(s["winrate"], 2),
                "net": round(s["net"], 4),
            }
            for name, s in grouped_stats(
                trades, "setup"
            ).items()
        },
    }

    write_rows(BT_TRADES, trades)

    temp = BT_RESULT.with_suffix(".tmp")

    temp.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    temp.replace(BT_RESULT)

    print(
        json.dumps(result, indent=2),
        flush=True,
    )


# ==========================================
# ENGINE LOOP
# ==========================================

async def loop(app):

    await asyncio.sleep(3)

    while True:

        try:

            async with ENGINE_LOCK:

                messages = (
                    await asyncio.to_thread(
                        ENGINE.step
                    )
                )

                chat_id = ENGINE.chat_id

            if chat_id:

                for message in messages:

                    try:

                        await app.bot.send_message(
                            chat_id=chat_id,
                            text=message,
                        )

                    except Exception:
                        log.exception(
                            "Telegram notification error"
                        )

        except Exception:
            log.exception("Engine loop error")

        await asyncio.sleep(10)


async def post_init(app):

    global ENGINE_LOCK
    ENGINE_LOCK = asyncio.Lock()

    app.bot_data["engine_task"] = (
        asyncio.create_task(loop(app))
    )


async def post_stop(app):

    task = app.bot_data.get("engine_task")

    if task:

        task.cancel()

        try:
            await task
        except asyncio.CancelledError:
            pass


# ==========================================
# ÅTKOMSTSKONTROLL
# ==========================================

def guarded(handler, name):

    async def wrapped(update, context):

        if (
            update.effective_chat is None
            or update.message is None
        ):
            return

        if update.effective_chat.type != "private":
            return

        async with ENGINE_LOCK:

            chat_id = update.effective_chat.id

            # Om CHAT_ID är angivet i DigitalOcean
            # är endast den chatten behörig.
            owner = os.getenv("CHAT_ID")

            if owner:
                allowed = str(chat_id) == str(owner)

            elif ENGINE.chat_id is not None:
                allowed = (
                    str(chat_id)
                    == str(ENGINE.chat_id)
                )

            else:
                # Första /start registrerar ägaren
                # om inget CHAT_ID har konfigurerats.
                allowed = name == "start"

            if not allowed:

                await update.message.reply_text(
                    "Ingen behörighet."
                )

                return

            await handler(update, context)

    return wrapped


# ==========================================
# START
# ==========================================

def main():

    global ENGINE

    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    token = (
        os.getenv("TELEGRAM_TOKEN")
        or os.getenv("BOT_TOKEN")
    )

    if not token:

        raise RuntimeError(
            "Missing TELEGRAM_TOKEN"
        )

    ENGINE = Bot()

    app = (
        Application.builder()
        .token(token)
        .post_init(post_init)
        .post_stop(post_stop)
        .build()
    )

    handlers = [
        ("start", start),
        ("status", status),
        ("engine_on", on),
        ("engine_off", off),
        ("stake", stake),
        ("coins", coins),
        ("maxpos", maxpos),
        ("open", opened),
        ("pnl", pnl),
        ("trades", trades),
        ("reset", reset),
        ("stats", stats_cmd),
        ("backtest", backtest),
        ("backtest_status", backtest_status),
        ("backtest_result", backtest_result),
        ("export_backtest", export_backtest),
        ("export_trades", export_trades),
        ("export_all", export_all),
    ]

    for name, function in handlers:

        app.add_handler(
            CommandHandler(
                name,
                guarded(function, name),
            )
        )

    log.info(
        "MOMENTUM LONG MOCK + CSV EXPORT"
    )

    app.run_polling()


if __name__ == "__main__":

    if (
        len(sys.argv) > 1
        and sys.argv[1] == "--backtest"
    ):

        run_backtest(
            int(sys.argv[2]),
            float(sys.argv[3]),
            sys.argv[4].split(","),
            int(sys.argv[5]),
        )

    else:
        main()
