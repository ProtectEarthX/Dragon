"""Does the Copy Trade Finder pick wallets that make money for the people who copy them?

A walk-forward backtest on real trades:

1. Pull each candidate wallet's individual buys and sells (GMGN official API,
   ``/v1/user/wallet_activity``) going back about two months.
2. For each test date T, rebuild the wallet's profile from **only** the trades
   before T and score it with ``copytrade.scoreWallet``. Nothing after T is used.
3. Replay a follower copying the wallet's buys from T to T + horizon: enter
   ``latencySeconds`` after each real buy at the candle price then
   (``/v1/market/token_kline``), pay slippage, the bot fee and gas, sell the same
   share of the position when the wallet sells, and mark anything still held at
   the end as sold.
4. Compare the after-fee copy ROI of COPY, WATCH and SKIP wallets with copying
   every candidate (the baseline), and measure the rank correlation between
   the scores and the copy ROI with bootstrap confidence intervals.
5. Tune the verdict thresholds on the older test dates and report them on the
   newest date, which the tuning never saw. The tuned values are only written
   to ``Dragon/data/copytrade_calibration.json`` when they pass on that date.

Every API response is cached under ``--cache`` so a run can be replayed offline
(``--offline``) and the cached files double as test fixtures.

    python -m Dragon.copybacktest --chain sol --wallets 60
"""

import argparse
import bisect
import hashlib
import itertools
import json
import math
import os
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from Dragon.copytrade import (
    CALIBRATION_FILE, CHAIN_FOLDERS, Settings, WalletProfile, applyActivity, profileFromOfficial,
    scoreWallet,
)
from Dragon.net import GmgnApiError, ensureDir, log, officialApi, toFloat

DAY = 86400
EXIT_LOOKBACK = 6 * 3600   # a token with no trade for this long before the exit is treated as dead
RESOLUTION_SECONDS = {"1s": 1, "30s": 30, "1m": 60, "5m": 300, "15m": 900, "1h": 3600}


# --------------------------------------------------------------------------
# Trades
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Trade:
    token: str
    ts: float
    side: str            # "buy" or "sell"
    usd: float           # USD value of the trade
    amount: float        # token quantity
    price: float         # USD per token at the time of the trade
    gasUsd: float = 0.0
    txHash: str = ""
    mcap: Optional[float] = None


def tradesFromActivity(rows: Iterable[Dict[str, Any]]) -> List[Trade]:
    """Buys and sells from wallet_activity rows, oldest first. Transfers are not trades."""
    seen = set()
    trades = []
    for row in rows or []:
        side = str(row.get("event_type") or row.get("type") or "").lower()
        if side not in ("buy", "sell"):
            continue
        token = row.get("token") or {}
        address = token.get("address") or row.get("token_address")
        ts = toFloat(row.get("timestamp"))
        amount = toFloat(row.get("token_amount"))
        usd = toFloat(row.get("cost_usd"))
        price = toFloat(row.get("price_usd"))
        if price is None and usd and amount:
            price = usd / amount
        if usd is None and price and amount:
            usd = price * amount
        if not address or ts is None or not amount or not price or usd is None:
            continue
        key = (row.get("tx_hash"), address, side, amount)
        if row.get("tx_hash") and key in seen:
            continue
        seen.add(key)
        supply = toFloat(token.get("total_supply"))
        trades.append(Trade(address, ts, side, usd, amount, price,
                            toFloat(row.get("gas_usd")) or 0.0, str(row.get("tx_hash") or ""),
                            price * supply if supply else None))
    trades.sort(key=lambda t: (t.ts, t.side != "buy"))
    return trades


def profileFromTrades(wallet: str, trades: Sequence[Trade], asOf: float,
                      rows: Optional[Iterable[Dict[str, Any]]] = None,
                      static: Optional[WalletProfile] = None) -> WalletProfile:
    """What the wallet's 30d profile looked like at ``asOf``, from trades before it only.

    Mirrors GMGN's definitions: realised profit on average cost, ROI = realised
    profit / money spent on tokens that were sold, win rate = share of sold
    tokens with a profit. Tags and created-token counts come from ``static``
    (today's values: they rarely change, but it is the one place a little of
    the future leaks in).
    """
    start30, start7 = asOf - 30 * DAY, asOf - 7 * DAY
    held = defaultdict(float)        # tokens held, over all history
    cost = defaultdict(float)        # cost basis of what is held
    opened: Dict[str, float] = {}
    tokenCost = defaultdict(float)   # 30d: cost of what was sold, per token
    tokenProfit = defaultdict(float)
    tokenProfit7 = defaultdict(float)
    holds, buyUsd = [], []
    buys = sells = 0
    realized30 = realized7 = 0.0
    bought30 = set()

    for t in trades:
        if t.ts >= asOf:
            break
        inWindow = t.ts >= start30
        if t.side == "buy":
            if held[t.token] <= 1e-12:
                opened[t.token] = t.ts
            held[t.token] += t.amount
            cost[t.token] += t.usd
            if inWindow:
                buys += 1
                buyUsd.append(t.usd)
                bought30.add(t.token)
            continue
        # A sell. If the buy is older than the history we have, its cost is unknown.
        if held[t.token] <= 1e-12:
            continue
        share = min(1.0, t.amount / held[t.token])
        basis = cost[t.token] * share
        profit = t.usd - basis
        held[t.token] -= held[t.token] * share
        cost[t.token] -= basis
        if inWindow:
            sells += 1
            realized30 += profit
            tokenCost[t.token] += basis
            tokenProfit[t.token] += profit
            holds.append(t.ts - opened.get(t.token, t.ts))
            if t.ts >= start7:
                realized7 += profit
                tokenProfit7[t.token] += profit

    closed = [tok for tok in tokenCost if tokenCost[tok] > 0]
    spent = sum(tokenCost[tok] for tok in closed)
    rois = [tokenProfit[tok] / tokenCost[tok] for tok in closed]
    profile = WalletProfile(
        wallet=wallet,
        realized30d=realized30,
        realized7d=realized7,
        roi30d=(realized30 / spent) if spent else None,
        winrate30d=(sum(1 for tok in closed if tokenProfit[tok] > 0) / len(closed)) if closed else None,
        winrate7d=(sum(1 for v in tokenProfit7.values() if v > 0) / len(tokenProfit7)) if tokenProfit7 else None,
        buys30d=float(buys),
        sells30d=float(sells),
        tokens30d=float(len(bought30)),
        avgHoldSeconds=(sum(holds) / len(holds)) if holds else None,
        avgBuyUsd=(sum(buyUsd) / len(buyUsd)) if buyUsd else None,
        bigWins=float(sum(1 for r in rois if r >= 1.0)),
        bigLosses=float(sum(1 for r in rois if r <= -0.5)),
    )
    if static is not None:
        profile.tags = list(static.tags)
        profile.createdTokens = static.createdTokens
        profile.name = static.name
    if rows is not None:
        applyActivity(profile, [r for r in rows if start30 <= (toFloat(r.get("timestamp")) or 0) < asOf])
    return profile


# --------------------------------------------------------------------------
# Prices
# --------------------------------------------------------------------------

class PriceSeries:
    """Token price at any second, from candles plus the wallet's own fills.

    The wallet's fill price is the best-known price at its timestamp, so a
    price inside the same candle is interpolated from that fill toward the
    candle close. Elsewhere it runs from the candle open to its close. With 1m
    candles a 3s delay is approximate; ``--resolution 1s`` (GMGN Pro) is exact.
    """

    def __init__(self, candles: Iterable[Dict[str, Any]], step: int, maxGap: int = EXIT_LOOKBACK):
        parsed = []
        for c in candles or []:
            t, o, cl = toFloat(c.get("time")), toFloat(c.get("open")), toFloat(c.get("close"))
            if t is None or o is None or cl is None:
                continue
            if t > 1e11:  # milliseconds
                t /= 1000.0
            parsed.append((t, o, cl, toFloat(c.get("high")) or max(o, cl), toFloat(c.get("low")) or min(o, cl)))
        parsed.sort()
        self.times = [p[0] for p in parsed]
        self.candles = parsed
        self.step = step
        self.maxGap = maxGap

    def __bool__(self) -> bool:
        return bool(self.candles)

    def at(self, ts: float, anchor: Optional[Tuple[float, float]] = None) -> Optional[float]:
        i = bisect.bisect_right(self.times, ts) - 1
        if i < 0:
            return None
        start, o, close, _, _ = self.candles[i]
        end = start + self.step
        if ts >= end:  # no trades in the candle that would contain ts: price unchanged since
            return close if ts - end <= self.maxGap else None
        if anchor and start <= anchor[0] <= ts and end > anchor[0]:
            t0, p0 = anchor
            return p0 + (close - p0) * (ts - t0) / max(end - t0, 1e-9)
        return o + (close - o) * (ts - start) / self.step


# --------------------------------------------------------------------------
# The copy simulation
# --------------------------------------------------------------------------

@dataclass
class CopyResult:
    invested: float = 0.0
    returned: float = 0.0
    positions: int = 0
    wins: int = 0
    missingPrice: int = 0   # wallet buys we could not price, so did not copy
    rois: List[float] = field(default_factory=list)

    @property
    def pnl(self) -> float:
        return self.returned - self.invested

    @property
    def roi(self) -> Optional[float]:
        return self.pnl / self.invested if self.invested > 0 else None


def simulateCopy(trades: Sequence[Trade], prices: Dict[str, PriceSeries], settings: Settings,
                 start: float, end: float, exitBy: float, stakeUsd: float = 100.0) -> CopyResult:
    """Copy every buy the wallet makes in [start, end) with a fixed stake.

    The follower acts ``latencySeconds`` after the wallet, buys at that price
    plus slippage and sells at that price minus slippage, pays the bot fee on
    both sides and ``txFeeUsd`` per transaction, and sells the same share of
    the position as the wallet does. Whatever is still held at ``exitBy`` is
    sold then.
    """
    lag, slip, fee, gas = settings.latencySeconds, settings.slippage, settings.botFee, settings.txFeeUsd
    walletHeld = defaultdict(float)
    mine: Dict[str, List[float]] = {}   # token -> [tokens held, usd invested]
    positionReturned: Dict[str, float] = defaultdict(float)
    result = CopyResult()

    def sell(token: str, share: float, ts: float, anchor=None) -> bool:
        series = prices.get(token)
        price = series.at(ts + lag, anchor) if series else None
        if price is None:
            return False
        held, invested = mine[token]
        amount = held * share
        proceeds = amount * price * (1 - slip) * (1 - fee) - gas
        mine[token] = [held - amount, invested]
        result.returned += proceeds
        positionReturned[token] += proceeds
        return True

    for t in trades:
        if t.ts >= exitBy:
            break
        if t.side == "buy":
            walletHeld[t.token] += t.amount
            if not (start <= t.ts < end):
                continue
            series = prices.get(t.token)
            price = series.at(t.ts + lag, (t.ts, t.price)) if series else None
            if not price:
                result.missingPrice += 1
                continue
            spend = stakeUsd * (1 - fee) - gas
            got = max(spend, 0.0) / (price * (1 + slip))
            if t.token not in mine:
                mine[t.token] = [0.0, 0.0]
                result.positions += 1
            mine[t.token][0] += got
            mine[t.token][1] += stakeUsd
            result.invested += stakeUsd
            continue
        before = walletHeld[t.token]
        walletHeld[t.token] = max(0.0, before - t.amount)
        if t.token in mine and mine[t.token][0] > 0:
            share = 1.0 if before <= 0 else min(1.0, t.amount / before)
            sell(t.token, share, t.ts, (t.ts, t.price))

    for token, (held, _) in list(mine.items()):
        if held > 0:
            # With no trade in the last EXIT_LOOKBACK there is no price: the token counts as worthless.
            sell(token, 1.0, exitBy - lag)
    for token, (_, invested) in mine.items():
        roi = positionReturned[token] / invested - 1 if invested else 0.0
        result.rois.append(roi)
        result.wins += roi > 0
    return result


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------

def ranks(values: Sequence[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def pearson(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    n = len(x)
    if n < 3:
        return None
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else None


def spearman(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    return pearson(ranks(x), ranks(y))


def bootstrap(items: Sequence[Any], statistic: Callable[[Sequence[Any]], Optional[float]],
              samples: int = 2000, seed: int = 7, level: float = 0.95) -> Tuple[Optional[float], Optional[float]]:
    """Percentile bootstrap CI of ``statistic`` over resamples of ``items``."""
    if len(items) < 5:
        return (None, None)
    rng = random.Random(seed)
    values = []
    for _ in range(samples):
        value = statistic([items[rng.randrange(len(items))] for _ in items])
        if value is not None and not math.isnan(value):
            values.append(value)
    if len(values) < samples // 2:
        return (None, None)
    values.sort()
    lo = values[int((1 - level) / 2 * len(values))]
    hi = values[min(len(values) - 1, int((1 + level) / 2 * len(values)))]
    return (lo, hi)


def pooledRoi(records: Sequence[Dict[str, Any]]) -> Optional[float]:
    invested = sum(r["invested"] for r in records)
    return sum(r["pnl"] for r in records) / invested if invested > 0 else None


# --------------------------------------------------------------------------
# Data, with a cache that doubles as fixtures
# --------------------------------------------------------------------------

class DataSource:
    def __init__(self, chain: str, cacheDir: str, offline: bool = False, resolution: str = "1m"):
        self.chain = chain
        self.cacheDir = ensureDir(cacheDir)
        self.offline = offline
        self.resolution = resolution
        self.step = RESOLUTION_SECONDS[resolution]
        self.api = None if offline else officialApi()
        if not offline and not self.api:
            raise SystemExit("The backtest needs GMGN_API_KEY in .env (free key at https://gmgn.ai/ai).")

    def cached(self, kind: str, key: Dict[str, Any], fetch: Callable[[], Any]) -> Any:
        digest = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
        path = os.path.join(self.cacheDir, f"{kind}_{digest}.json")
        if os.path.exists(path):
            with open(path) as fileObj:
                return json.load(fileObj)["response"]
        if self.offline:
            return None
        response = fetch()
        with open(path, "w") as fileObj:
            json.dump({"request": key, "response": response}, fileObj)
        return response

    def latest(self, kind: str) -> Any:
        """The newest cached response of a kind, for offline replays on a later day."""
        paths = [os.path.join(self.cacheDir, n) for n in os.listdir(self.cacheDir) if n.startswith(kind + "_")]
        if not paths:
            return None
        with open(max(paths, key=os.path.getmtime)) as fileObj:
            return json.load(fileObj)["response"]

    def candidates(self, limit: int) -> List[str]:
        """Wallets in GMGN's smart money and KOL feeds: the naive list to beat."""
        wallets = []
        for kind in ("smartmoney", "kol"):
            def fetch(kind=kind):
                method = self.api.smartMoneyTrades if kind == "smartmoney" else self.api.kolTrades
                return method(self.chain, 200)
            if self.offline:
                rows = self.latest(f"feed_{kind}") or []
            else:
                rows = self.cached(f"feed_{kind}", {"chain": self.chain, "day": int(time.time() // DAY)}, fetch) or []
            for row in rows:
                maker = row.get("maker") or (row.get("maker_info") or {}).get("address")
                if maker:
                    wallets.append(maker)
        return list(dict.fromkeys(wallets))[:limit]

    def activity(self, wallet: str, since: float, maxPages: int) -> List[Dict[str, Any]]:
        key = {"chain": self.chain, "wallet": wallet, "since": int(since // DAY), "pages": maxPages}
        return self.cached("activity", key, lambda: self.api.walletActivityPages(
            self.chain, wallet, since=since, maxPages=maxPages)) or []

    def stats(self, wallet: str) -> Dict[str, Any]:
        return self.cached("stats30d", {"chain": self.chain, "wallet": wallet},
                           lambda: self.api.walletStats(self.chain, wallet, "30d")) or {}

    def candles(self, token: str, start: float, end: float) -> List[Dict[str, Any]]:
        # Rounded so overlapping requests from different wallets share a cache entry.
        span = max(self.step * 400, 3600)
        start = int(start // span * span)
        out = []
        while start < end:
            stop = start + span
            key = {"chain": self.chain, "token": token, "res": self.resolution, "from": start, "to": stop}
            out.extend(self.cached("kline", key, lambda s=start, e=stop: self.api.tokenKline(
                self.chain, token, self.resolution, s, e)) or [])
            start = stop
        return out


def priceWindows(trades: Sequence[Trade], windows: Sequence[Tuple[float, float, float]],
                 lag: float, pad: float = 120) -> Dict[str, List[Tuple[float, float]]]:
    """The time ranges per token that the simulation will need prices for."""
    need = defaultdict(list)
    copied = defaultdict(set)
    for start, end, exitBy in windows:
        for t in trades:
            if t.side == "buy" and start <= t.ts < end:
                copied[t.token].add((start, end, exitBy))
    for t in trades:
        for start, end, exitBy in copied.get(t.token, ()):
            if start <= t.ts < exitBy:
                need[t.token].append((t.ts - pad, t.ts + lag + pad))
    for token, ws in copied.items():
        for _, _, exitBy in ws:
            need[token].append((exitBy - EXIT_LOOKBACK, exitBy + pad))
    merged = {}
    for token, ranges in need.items():
        ranges.sort()
        out = [list(ranges[0])]
        for a, b in ranges[1:]:
            if a <= out[-1][1]:
                out[-1][1] = max(out[-1][1], b)
            else:
                out.append([a, b])
        merged[token] = [tuple(r) for r in out]
    return merged


# --------------------------------------------------------------------------
# The backtest
# --------------------------------------------------------------------------

@dataclass
class Config:
    chain: str = "sol"
    wallets: int = 60
    windows: int = 4          # test dates; the newest is held out
    stride: int = 7           # days between test dates
    horizon: int = 7          # days of buys copied after each test date
    exitGrace: int = 7        # extra days to follow the exits of those buys
    maxPages: int = 30        # 100 trades per page
    resolution: str = "1m"
    stakeUsd: float = 100.0
    minWallets: int = 5       # fewest COPY wallets a tuned setting may pick per date
    seed: int = 7


def testDates(now: float, cfg: Config) -> List[Tuple[float, float, float]]:
    """(T, end of copied buys, exit deadline), newest first."""
    out = []
    for k in range(cfg.windows):
        T = now - (cfg.exitGrace + cfg.horizon + k * cfg.stride) * DAY
        out.append((T, T + cfg.horizon * DAY, T + (cfg.horizon + cfg.exitGrace) * DAY))
    return out


def prepare(walletData: Dict[str, Dict[str, Any]], dates, settings: Settings,
            stakeUsd: float) -> List[Tuple[str, int, float, WalletProfile, CopyResult]]:
    """The profile at T and the copy result after it, per (wallet, test date).

    The copy result depends on latency, slippage and fees but not on the
    verdict thresholds, so tuning the thresholds only needs ``score``.
    """
    out = []
    for wallet, data in walletData.items():
        trades, rows, static, prices = data["trades"], data["rows"], data["static"], data["prices"]
        for index, (T, end, exitBy) in enumerate(dates):
            if not trades or trades[0].ts > T - 30 * DAY:
                continue  # history does not reach back far enough to judge the wallet at T
            profile = profileFromTrades(wallet, trades, T, rows, static)
            out.append((wallet, index, T, profile,
                        simulateCopy(trades, prices, settings, T, end, exitBy, stakeUsd)))
    return out


def scoreAll(prepared, settings: Settings) -> List[Dict[str, Any]]:
    records = []
    for wallet, index, T, profile, copy in prepared:
        result = scoreWallet(profile, settings)
        records.append({
            "wallet": wallet, "date": index, "T": int(T), "verdict": result["verdict"],
            "score": result["score"], "track": result["trackScore"], "copy": result["copyScore"],
            "estCopyRoi": result["estCopyRoi"], "reasons": result["reasons"],
            "invested": copy.invested, "pnl": copy.pnl, "roi": copy.roi,
            "positions": copy.positions, "wins": copy.wins, "missingPrice": copy.missingPrice,
            "profile": {"realized30d": profile.realized30d, "roi30d": profile.roi30d,
                        "winrate30d": profile.winrate30d, "tokens30d": profile.tokens30d,
                        "avgHoldSeconds": profile.avgHoldSeconds},
        })
    return records


def summarise(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    traded = [r for r in records if r["invested"] > 0]
    out: Dict[str, Any] = {"wallets": len(records), "walletsWithCopies": len(traded), "groups": {}}
    for name, group in (("ALL (baseline)", traded),
                        ("COPY", [r for r in traded if r["verdict"] == "COPY"]),
                        ("WATCH", [r for r in traded if r["verdict"] == "WATCH"]),
                        ("SKIP", [r for r in traded if r["verdict"] == "SKIP"])):
        out["groups"][name] = {
            "wallets": len(group),
            "positions": sum(r["positions"] for r in group),
            "pooledRoi": pooledRoi(group),
            "pooledRoiCI": bootstrap(group, pooledRoi),
            "medianRoi": sorted(r["roi"] for r in group)[len(group) // 2] if group else None,
        }
    for key in ("copy", "track", "score", "estCopyRoi"):
        pairs = [(r[key], r["roi"]) for r in traded if r[key] is not None]
        stat = lambda ps: spearman([a for a, _ in ps], [b for _, b in ps])  # noqa: E731
        out[f"spearman_{key}"] = stat(pairs) if pairs else None
        out[f"spearman_{key}_CI"] = bootstrap(pairs, stat) if pairs else (None, None)
    return out


def verdictCheck(summary: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """The pass criterion, on held-out data."""
    g = summary["groups"]
    copy, base = g["COPY"], g["ALL (baseline)"]
    problems = []
    if copy["wallets"] < 3 or copy["pooledRoi"] is None:
        problems.append(f"only {copy['wallets']} COPY wallets made trades to copy, too few to judge")
    else:
        for other in ("ALL (baseline)", "WATCH", "SKIP"):
            if g[other]["pooledRoi"] is not None and copy["pooledRoi"] <= g[other]["pooledRoi"]:
                problems.append(f"COPY copy-ROI {copy['pooledRoi']:.1%} does not beat {other} "
                                f"{g[other]['pooledRoi']:.1%}")
        lo = copy["pooledRoiCI"][0]
        if base["pooledRoi"] is not None and (lo is None or lo <= base["pooledRoi"]):
            problems.append("the COPY group's 95% CI overlaps the baseline")
    lo = summary["spearman_copy_CI"][0]
    if lo is None or lo <= 0:
        problems.append("Spearman(copy score, copy ROI) 95% CI is not above zero "
                        f"(rho={_f(summary['spearman_copy'])}, CI={_ci(summary['spearman_copy_CI'])})")
    return (not problems, problems)


GRID = {
    "trackCutoff": [45.0, 55.0, 65.0],
    "copyCutoff": [45.0, 55.0, 65.0],
    "minTrades": [5, 8, 15],
    "minHoldSeconds": [30.0, 60.0, 300.0],
}


def calibrate(prepared, dateCount: int, base: Settings, cfg: Config) -> Tuple[Settings, List[Dict[str, Any]]]:
    """Pick the thresholds that gave COPY wallets the best copy ROI on the older dates.

    Only verdicts change with these thresholds, never the copy results, so
    each wallet is simulated once and only rescored per setting.
    """
    tried = []
    best, bestValue = base, None
    for values in itertools.product(*GRID.values()):
        settings = replace(base, **dict(zip(GRID.keys(), values)))
        records = [r for r in scoreAll(prepared, settings) if r["invested"] > 0]
        copies = [r for r in records if r["verdict"] == "COPY"]
        perDate = defaultdict(int)
        for r in copies:
            perDate[r["date"]] += 1
        value = pooledRoi(copies)
        ok = value is not None and all(perDate[d] >= cfg.minWallets for d in range(dateCount))
        tried.append({"settings": dict(zip(GRID.keys(), values)), "copyRoi": value,
                      "copyWallets": len(copies), "eligible": ok})
        if ok and (bestValue is None or value > bestValue):
            best, bestValue = settings, value
    return best, tried


def collect(source: DataSource, cfg: Config, wallets: List[str], dates, settings: Settings):
    since = min(T for T, _, _ in dates) - 31 * DAY
    walletData = {}
    coverage = {"wallets": len(wallets), "noHistory": 0, "tooShort": 0, "tokens": 0, "tokensNoCandles": 0}
    for i, wallet in enumerate(wallets, 1):
        try:
            rows = source.activity(wallet, since, cfg.maxPages)
            static = source.stats(wallet)
        except GmgnApiError as error:
            log(f"{wallet}: {error}")
            coverage["noHistory"] += 1
            continue
        trades = tradesFromActivity(rows)
        if not trades:
            coverage["noHistory"] += 1
            continue
        if trades[0].ts > since + DAY:
            coverage["tooShort"] += 1  # still used for the dates its history covers
        staticProfile = profileFromOfficial(wallet, {}, static) if static else None
        prices = {}
        for token, ranges in priceWindows(trades, [(T, e, x) for T, e, x in dates], settings.latencySeconds).items():
            coverage["tokens"] += 1
            candles = []
            try:
                for a, b in ranges:
                    candles.extend(source.candles(token, a, b))
            except GmgnApiError as error:
                log(f"candles for {token}: {error}")
            series = PriceSeries(candles, source.step)
            if series:
                prices[token] = series
            else:
                coverage["tokensNoCandles"] += 1
        walletData[wallet] = {"trades": trades, "rows": rows, "static": staticProfile, "prices": prices}
        if i % 10 == 0:
            log(f"Loaded {i}/{len(wallets)} wallets.")
    return walletData, coverage


def sanityCheck(walletData, now: float) -> Dict[str, Any]:
    """Our trade-by-trade 30d profit against GMGN's own number, for the latest 30 days.

    If these disagree, the trade parsing is wrong and nothing else here can be trusted.
    """
    ours, theirs = [], []
    for wallet, data in walletData.items():
        static = data["static"]
        if static is None or static.realized30d is None:
            continue
        if not data["trades"] or data["trades"][0].ts > now - 30 * DAY:
            continue
        ours.append(profileFromTrades(wallet, data["trades"], now).realized30d)
        theirs.append(static.realized30d)
    return {"wallets": len(ours), "spearman": spearman(ours, theirs) if len(ours) >= 3 else None,
            "pearson": pearson(ours, theirs)}


def run(cfg: Config, cacheDir: str, offline: bool = False, walletFile: Optional[str] = None,
        now: Optional[float] = None) -> Dict[str, Any]:
    source = DataSource(cfg.chain, cacheDir, offline, cfg.resolution)
    base = Settings()  # judge the hand-set defaults, not a previous calibration
    now = now or time.time()
    dates = testDates(now, cfg)
    if walletFile:
        with open(walletFile) as fileObj:
            wallets = [w.strip() for w in fileObj if w.strip()][:cfg.wallets]
    else:
        wallets = source.candidates(cfg.wallets)
    log(f"Backtesting {len(wallets)} wallets over {len(dates)} test dates...")
    walletData, coverage = collect(source, cfg, wallets, dates, base)

    held = prepare(walletData, dates[:1], base, cfg.stakeUsd)
    older = prepare(walletData, dates[1:], base, cfg.stakeUsd)
    report: Dict[str, Any] = {"config": cfg.__dict__, "now": now, "coverage": coverage,
                              "sanity": sanityCheck(walletData, now),
                              "dates": [time.strftime("%Y-%m-%d", time.gmtime(T)) for T, _, _ in dates]}
    report["defaults"] = {"settings": base.asDict(),
                          "heldOut": summarise(scoreAll(held, base)),
                          "older": summarise(scoreAll(older, base))}
    tuned, tried = calibrate(older, len(dates) - 1, base, cfg) if older else (base, [])
    heldOutTuned = summarise(scoreAll(held, tuned))
    passed, problems = verdictCheck(heldOutTuned)
    report["tuned"] = {"settings": {k: getattr(tuned, k) for k in GRID}, "heldOut": heldOutTuned,
                       "passed": passed, "problems": problems,
                       "grid": sorted(tried, key=lambda t: -(t["copyRoi"] or -9))[:10]}
    report["defaultsPass"] = verdictCheck(report["defaults"]["heldOut"])

    folder = ensureDir(os.path.join("Dragon", "data", CHAIN_FOLDERS[cfg.chain], "CopyTrade"))
    stamp = time.strftime("%Y%m%d-%H%M", time.gmtime(now))
    jsonPath = os.path.join(folder, f"backtest_{stamp}.json")
    with open(jsonPath, "w") as fileObj:
        json.dump(report, fileObj, indent=2, default=str)
    mdPath = os.path.join(folder, f"backtest_{stamp}.md")
    with open(mdPath, "w") as fileObj:
        fileObj.write(markdown(report))
    log(f"Saved the backtest to {mdPath}")

    if passed:
        with open(CALIBRATION_FILE, "w") as fileObj:
            json.dump({"settings": report["tuned"]["settings"], "chain": cfg.chain,
                       "from": jsonPath}, fileObj, indent=2)
        log(f"Tuned settings passed on held-out data; saved to {CALIBRATION_FILE}.")
    else:
        log("Tuned settings did NOT pass on held-out data, so nothing was saved: " + "; ".join(problems))
    print(markdown(report))
    return report


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

def _f(value, pct=False) -> str:
    if value is None:
        return "n/a"
    return f"{value:.1%}" if pct else f"{value:.2f}"


def _ci(ci, pct=False) -> str:
    return f"[{_f(ci[0], pct)}, {_f(ci[1], pct)}]" if ci and ci[0] is not None else "n/a"


def summaryTable(summary: Dict[str, Any]) -> str:
    lines = ["| Group | Wallets | Positions | Pooled copy ROI | 95% CI | Median wallet ROI |",
             "|---|---|---|---|---|---|"]
    for name, g in summary["groups"].items():
        lines.append(f"| {name} | {g['wallets']} | {g['positions']} | {_f(g['pooledRoi'], True)} | "
                     f"{_ci(g['pooledRoiCI'], True)} | {_f(g['medianRoi'], True)} |")
    lines.append("")
    for key, label in (("copy", "copyability score"), ("track", "track score"),
                       ("score", "overall score"), ("estCopyRoi", "est. copy ROI")):
        lines.append(f"- Spearman({label}, copy ROI) = {_f(summary[f'spearman_{key}'])} "
                     f"(95% CI {_ci(summary[f'spearman_{key}_CI'])})")
    return "\n".join(lines)


def markdown(report: Dict[str, Any]) -> str:
    cfg, cov, sanity = report["config"], report["coverage"], report["sanity"]
    tuned = report["tuned"]
    out = [
        f"# Copy Trade Finder backtest ({cfg['chain']})",
        "",
        f"Test dates (newest is held out): {', '.join(report['dates'])}. Each copies buys for "
        f"{cfg['horizon']} days and follows exits for {cfg['exitGrace']} more, ${cfg['stakeUsd']:.0f} per buy, "
        f"{cfg['resolution']} candles.",
        "",
        f"Coverage: {cov['wallets']} wallets, {cov['noHistory']} with no trades, {cov['tooShort']} with "
        f"short history; {cov['tokens']} tokens, {cov['tokensNoCandles']} without candles.",
        "",
        f"Sanity check, our 30d profit vs GMGN's: Spearman {_f(sanity['spearman'])} over "
        f"{sanity['wallets']} wallets (should be close to 1).",
        "",
        "## Held-out date, hand-set defaults",
        "",
        summaryTable(report["defaults"]["heldOut"]),
        "",
        f"Pass: {'yes' if report['defaultsPass'][0] else 'no'}. " + "; ".join(report["defaultsPass"][1]),
        "",
        "## Held-out date, thresholds tuned on the older dates",
        "",
        "Tuned: " + ", ".join(f"{k}={v:g}" for k, v in tuned["settings"].items()),
        "",
        summaryTable(tuned["heldOut"]),
        "",
        f"Pass: {'yes' if tuned['passed'] else 'no'}. " + "; ".join(tuned["problems"]),
        "",
        "## Older dates, hand-set defaults (in-sample for tuning)",
        "",
        summaryTable(report["defaults"]["older"]),
        "",
    ]
    return "\n".join(out)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--chain", default="sol", choices=sorted(CHAIN_FOLDERS))
    parser.add_argument("--wallets", type=int, default=60, help="candidate wallets to test")
    parser.add_argument("--wallet-file", help="test these wallets instead of GMGN's smart money feed")
    parser.add_argument("--windows", type=int, default=4)
    parser.add_argument("--stride", type=int, default=7)
    parser.add_argument("--horizon", type=int, default=7)
    parser.add_argument("--exit-grace", type=int, default=7)
    parser.add_argument("--max-pages", type=int, default=30)
    parser.add_argument("--resolution", default="1m", choices=sorted(RESOLUTION_SECONDS))
    parser.add_argument("--stake", type=float, default=100.0)
    parser.add_argument("--cache", default=os.path.join("Dragon", "data", "backtest_cache"))
    parser.add_argument("--offline", action="store_true", help="use only cached responses")
    parser.add_argument("--now", type=float, help="Unix time to treat as now (replaying a cache)")
    args = parser.parse_args(argv)
    cfg = Config(chain=args.chain, wallets=args.wallets, windows=args.windows, stride=args.stride,
                 horizon=args.horizon, exitGrace=args.exit_grace, maxPages=args.max_pages,
                 resolution=args.resolution, stakeUsd=args.stake)
    run(cfg, args.cache, args.offline, args.wallet_file, args.now)


if __name__ == "__main__":
    main()
