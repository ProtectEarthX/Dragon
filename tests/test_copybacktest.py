"""Tests for the copy-trade backtest: the simulation, the statistics and a full offline run."""

import json
import math
import os
import random
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hypothesis import given, settings as hsettings, strategies as st  # noqa: E402

from test_dragon import Base  # noqa: E402

from Dragon import copybacktest as bt  # noqa: E402
from Dragon.copytrade import Settings, WalletProfile, scoreWallet, shrinkRoi, wilsonLower  # noqa: E402

FREE = Settings(latencySeconds=0, slippage=0, botFee=0, txFeeUsd=0)
TOKEN_A = "TokenAaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
TOKEN_B = "TokenBbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"


def row(side, ts, price, amount, token=TOKEN_A, tx=None, **extra):
    data = {"event_type": side, "timestamp": ts, "price_usd": str(price), "token_amount": str(amount),
            "cost_usd": str(price * amount), "token": {"address": token, "total_supply": "1000000000"},
            "tx_hash": tx or f"{side}{ts}{token[:6]}"}
    data.update(extra)
    return data


def flat(prices, step=60):
    """Candles whose open and close are the given prices, one per step from t=0."""
    return [{"time": i * step, "open": p, "close": p, "high": p, "low": p} for i, p in enumerate(prices)]


class TradeParsingTests(unittest.TestCase):
    def test_transfers_and_duplicates_are_dropped_and_order_is_oldest_first(self):
        rows = [row("sell", 200, 2, 10), row("buy", 100, 1, 10), row("buy", 100, 1, 10),
                {"event_type": "transferIn", "timestamp": 50, "token": {"address": TOKEN_A}},
                {"type": "buy", "timestamp": 150, "token": {"address": TOKEN_B}, "token_amount": "5",
                 "cost_usd": "10"}]
        trades = bt.tradesFromActivity(rows)
        self.assertEqual([(t.side, t.ts) for t in trades], [("buy", 100), ("buy", 150), ("sell", 200)])
        self.assertEqual(trades[1].price, 2.0, "price falls back to cost / amount")


class ProfileTests(unittest.TestCase):
    def test_average_cost_profit_roi_and_win_rate(self):
        day = bt.DAY
        trades = bt.tradesFromActivity([
            row("buy", day, 1.0, 100), row("buy", 2 * day, 2.0, 100),       # A: cost $300 for 200
            row("sell", 3 * day, 3.0, 100),                                     # sells half: basis $150, +$150
            row("buy", 4 * day, 1.0, 100, TOKEN_B), row("sell", 4 * day + 600, 0.25, 100, TOKEN_B),  # -$75
        ])
        p = bt.profileFromTrades("w", trades, asOf=10 * day)
        self.assertAlmostEqual(p.realized30d, 75.0)
        self.assertAlmostEqual(p.roi30d, 75.0 / 250.0)
        self.assertEqual(p.winrate30d, 0.5)
        self.assertEqual(p.tokens30d, 2)
        self.assertEqual(p.buys30d, 3)
        self.assertEqual(p.bigLosses, 1)
        self.assertAlmostEqual(p.avgHoldSeconds, (2 * day + 600) / 2)

    def test_sell_of_a_buy_older_than_the_history_is_ignored(self):
        trades = bt.tradesFromActivity([row("sell", 100, 5.0, 10)])
        self.assertEqual(bt.profileFromTrades("w", trades, 1000).realized30d, 0.0)

    @hsettings(max_examples=60, deadline=None)
    @given(st.lists(st.tuples(st.sampled_from(["buy", "sell"]), st.integers(0, 60 * bt.DAY),
                              st.floats(0.001, 100), st.floats(1, 1000)), max_size=40),
           st.integers(1, 60 * bt.DAY))
    def test_no_lookahead(self, events, asOf):
        """Nothing at or after asOf may change the profile at asOf."""
        rows = [row(side, ts, price, amount, tx=f"t{i}") for i, (side, ts, price, amount) in enumerate(events)]
        trades = bt.tradesFromActivity(rows)
        past = [t for t in trades if t.ts < asOf]
        self.assertEqual(bt.profileFromTrades("w", trades, asOf), bt.profileFromTrades("w", past, asOf))


class PriceTests(unittest.TestCase):
    def test_interpolates_from_the_wallet_fill_toward_the_candle_close(self):
        series = bt.PriceSeries([{"time": 960, "open": 1.0, "close": 1.2}], 60)
        self.assertAlmostEqual(series.at(1003, (1000, 1.0)), 1.0 + 0.2 * 3 / 20)
        self.assertAlmostEqual(series.at(990), 1.1)

    def test_gap_uses_last_close_until_it_is_stale(self):
        series = bt.PriceSeries([{"time": 0, "open": 1, "close": 2}], 60)
        self.assertEqual(series.at(600), 2)
        self.assertIsNone(series.at(bt.EXIT_LOOKBACK + 61))
        self.assertIsNone(series.at(-1))

    def test_millisecond_timestamps(self):
        self.assertEqual(bt.PriceSeries([{"time": 1_790_000_000_000, "open": 3, "close": 3}], 60).at(1_790_000_010), 3)


class SimulationTests(unittest.TestCase):
    def test_hand_computed_round_trip(self):
        s = Settings(latencySeconds=3, slippage=0.03, botFee=0.01, txFeeUsd=0.3)
        trades = bt.tradesFromActivity([row("buy", 1000, 1.0, 50), row("sell", 2000, 2.0, 50)])
        prices = {TOKEN_A: bt.PriceSeries([{"time": 960, "open": 1.0, "close": 1.2},
                                           {"time": 1980, "open": 2.0, "close": 2.0}], 60)}
        result = bt.simulateCopy(trades, prices, s, 0, 1500, 5000, stakeUsd=100)
        entry = 1.0 + 0.2 * 3 / 20
        tokens = (100 * 0.99 - 0.3) / (entry * 1.03)
        proceeds = tokens * 2.0 * 0.97 * 0.99 - 0.3
        self.assertAlmostEqual(result.invested, 100)
        self.assertAlmostEqual(result.returned, proceeds)
        self.assertEqual((result.positions, result.wins), (1, 1))

    def test_partial_sells_are_mirrored_and_the_rest_is_sold_at_the_end(self):
        trades = bt.tradesFromActivity([row("buy", 0, 1.0, 100), row("sell", 60, 2.0, 25)])
        prices = {TOKEN_A: bt.PriceSeries(flat([1.0, 2.0, 4.0]), 60)}
        result = bt.simulateCopy(trades, prices, FREE, 0, 100, 150, stakeUsd=100)
        # 100 tokens: a quarter sold at $2, the rest at $4 when the test ends.
        self.assertAlmostEqual(result.returned, 25 * 2 + 75 * 4)

    def test_buys_outside_the_window_are_not_copied_and_unpriced_tokens_are_counted(self):
        trades = bt.tradesFromActivity([row("buy", 0, 1.0, 10), row("buy", 500, 1.0, 10, TOKEN_B)])
        result = bt.simulateCopy(trades, {}, FREE, 100, 1000, 2000)
        self.assertEqual((result.invested, result.missingPrice), (0, 1))

    def test_dead_token_is_worth_nothing(self):
        trades = bt.tradesFromActivity([row("buy", 0, 1.0, 10)])
        prices = {TOKEN_A: bt.PriceSeries(flat([1.0]), 60)}
        result = bt.simulateCopy(trades, prices, FREE, 0, 10, bt.EXIT_LOOKBACK + 3600)
        self.assertEqual(result.roi, -1.0)

    @hsettings(max_examples=60, deadline=None)
    @given(st.lists(st.floats(0.01, 100), min_size=3, max_size=30), st.data())
    def test_free_instant_copy_matches_the_wallet(self, path, data):
        """No delay, no costs, flat candles: the follower's ROI equals the wallet's on a round trip."""
        sellAt = data.draw(st.integers(1, len(path) - 1))
        trades = bt.tradesFromActivity([row("buy", 0, path[0], 10), row("sell", sellAt * 60, path[sellAt], 10)])
        prices = {TOKEN_A: bt.PriceSeries(flat(path), 60)}
        result = bt.simulateCopy(trades, prices, FREE, 0, 1, len(path) * 60)
        self.assertAlmostEqual(result.roi, path[sellAt] / path[0] - 1, places=6)

    @hsettings(max_examples=40, deadline=None)
    @given(st.lists(st.floats(0.01, 100), min_size=3, max_size=20), st.floats(0, 0.2), st.floats(0, 0.2))
    def test_higher_costs_never_help(self, path, low, extra):
        trades = bt.tradesFromActivity([row("buy", 0, path[0], 10), row("sell", 60, path[1], 10)])
        prices = {TOKEN_A: bt.PriceSeries(flat(path), 60)}
        cheap = bt.simulateCopy(trades, prices, Settings(latencySeconds=0, slippage=low, botFee=0.01), 0, 1, 600)
        dear = bt.simulateCopy(trades, prices, Settings(latencySeconds=0, slippage=low + extra, botFee=0.01),
                               0, 1, 600)
        self.assertLessEqual(dear.pnl, cheap.pnl + 1e-9)


class StatisticsTests(unittest.TestCase):
    def test_spearman(self):
        self.assertAlmostEqual(bt.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(bt.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        self.assertAlmostEqual(bt.spearman([1, 2, 3, 4, 5], [2, 1, 4, 3, 5]), 0.8)
        self.assertEqual(bt.ranks([5, 1, 5]), [2.5, 1, 2.5])

    def test_bootstrap_ci_covers_the_mean(self):
        rng = random.Random(1)
        values = [rng.gauss(1.0, 1.0) for _ in range(200)]
        lo, hi = bt.bootstrap(values, lambda v: sum(v) / len(v), samples=500)
        self.assertLess(lo, 1.0)
        self.assertGreater(hi, 1.0)
        self.assertLess(hi - lo, 0.5)
        self.assertEqual(bt.bootstrap([1, 2], lambda v: 0), (None, None))


class ScoreProperties(unittest.TestCase):
    @given(st.floats(0, 1), st.integers(1, 500))
    def test_wilson_bound_is_below_the_rate_and_tightens_with_more_trades(self, rate, n):
        low = wilsonLower(rate, n)
        self.assertGreaterEqual(low, 0.0)
        self.assertLessEqual(low, rate + 1e-9)
        self.assertGreaterEqual(wilsonLower(rate, n * 4) + 1e-9, low)

    def test_wilson_ranks_a_long_record_above_a_lucky_streak(self):
        self.assertGreater(wilsonLower(48 / 80, 80), wilsonLower(5 / 6, 6))

    @given(st.floats(-1, 5), st.integers(0, 500))
    def test_shrink_moves_toward_zero(self, roi, n):
        shrunk = shrinkRoi(roi, n)
        self.assertLessEqual(abs(shrunk), abs(roi) + 1e-12)
        self.assertEqual(math.copysign(1, shrunk) if shrunk else 0, math.copysign(1, roi) if shrunk else 0)

    @hsettings(max_examples=200, deadline=None)
    @given(st.builds(
        WalletProfile, wallet=st.just("w"),
        realized30d=st.none() | st.floats(-1e6, 1e6), realized7d=st.none() | st.floats(-1e6, 1e6),
        roi30d=st.none() | st.floats(-1, 50), winrate30d=st.none() | st.floats(0, 1),
        winrate7d=st.none() | st.floats(0, 1), buys30d=st.none() | st.floats(0, 1e5),
        tokens30d=st.none() | st.floats(0, 1e4), avgHoldSeconds=st.none() | st.floats(0, 1e7),
        avgBuyUsd=st.none() | st.floats(0.01, 1e6), bigLosses=st.none() | st.floats(0, 1e3),
        fastFlipRate=st.none() | st.floats(0, 1), earlyEntryRate=st.none() | st.floats(0, 1)))
    def test_scores_stay_between_0_and_100(self, profile):
        result = scoreWallet(profile)
        for key in ("score", "trackScore", "copyScore"):
            if result[key] is not None:
                self.assertTrue(0 <= result[key] <= 100, (key, result[key]))
        self.assertIn(result["verdict"], ("COPY", "WATCH", "SKIP"))

    @given(st.floats(0.3, 0.8), st.integers(10, 200))
    def test_more_winning_never_lowers_the_track_score(self, rate, n):
        def track(r):
            return scoreWallet(WalletProfile(wallet="w", realized30d=5000, roi30d=0.5,
                                             winrate30d=r, tokens30d=n))["trackScore"]
        self.assertGreaterEqual(track(min(1.0, rate + 0.1)), track(rate))


class FakeApi:
    """A small synthetic market: some wallets buy before rises and hold, some buy tops, some flip."""

    def __init__(self, now):
        self.now = now
        self.calls = 0
        rng = random.Random(3)
        self.wallets = {f"Wallet{i:02d}" + "x" * 36: kind for i, kind in
                        enumerate(["skilled"] * 8 + ["unlucky"] * 8 + ["flipper"] * 4)}
        self.candles = {}
        self.activity = {}
        start = now - 80 * bt.DAY
        for wallet, kind in self.wallets.items():
            rows = []
            for k in range(70):
                ts = start + k * bt.DAY + rng.randint(0, 3600)
                token = f"Tok{wallet[6:8]}{k:03d}" + "y" * 30
                p0 = rng.uniform(0.001, 0.01)
                factor = {"skilled": rng.uniform(1.3, 2.5), "unlucky": rng.uniform(0.3, 0.9),
                          "flipper": rng.uniform(0.95, 1.08)}[kind]
                hold = 2 if kind == "flipper" else 4 * 3600
                path = [p0 * (1 + (factor - 1) * min(1, i * 60 / hold)) for i in range(int(hold / 60) + 30)]
                base = int(ts // 60 * 60)
                self.candles[token] = [{"time": base + 60 * i, "open": path[max(i - 1, 0)], "close": p,
                                        "high": p, "low": p} for i, p in enumerate(path)]
                sellPrice = path[min(len(path) - 1, int(hold // 60))]
                rows.append(row("buy", ts, p0, 200_000, token))
                rows.append(row("sell", ts + hold, sellPrice, 200_000, token))
            self.activity[wallet] = sorted(rows, key=lambda r: -r["timestamp"])

    def walletActivityPages(self, chain, wallet, since=0, maxPages=30, limit=100):
        self.calls += 1
        return self.activity[wallet]

    def walletStats(self, chain, wallet, period="7d"):
        self.calls += 1
        return {"realized_profit": "1000", "common": {"tags": ["smart_degen"]}}

    def tokenKline(self, chain, token, resolution, start, end):
        self.calls += 1
        return [c for c in self.candles.get(token, []) if start <= c["time"] < end]

    def smartMoneyTrades(self, chain, limit=200):
        return [{"maker": w} for w in list(self.wallets)[:12]]

    def kolTrades(self, chain, limit=200):
        return [{"maker": w} for w in list(self.wallets)[12:]]


class EndToEndTests(Base):
    def test_backtest_runs_separates_skill_and_replays_offline(self):
        now = 1_790_000_000
        api = FakeApi(now)
        cfg = bt.Config(wallets=50, windows=3, minWallets=2)
        with mock.patch.object(bt, "officialApi", lambda: api):
            report = bt.run(cfg, "cache", now=now)
        groups = report["defaults"]["heldOut"]["groups"]
        self.assertEqual(report["coverage"]["noHistory"], 0)
        self.assertGreater(groups["COPY"]["wallets"], 0)
        self.assertGreater(groups["COPY"]["pooledRoi"], groups["ALL (baseline)"]["pooledRoi"])
        self.assertGreater(groups["ALL (baseline)"]["pooledRoi"], groups["SKIP"]["pooledRoi"])
        self.assertGreater(report["defaults"]["heldOut"]["spearman_copy"], 0.3)
        self.assertTrue(os.path.exists(bt.CALIBRATION_FILE) == report["tuned"]["passed"])

        calls = api.calls
        with mock.patch.object(bt, "officialApi", lambda: None):
            replay = bt.run(cfg, "cache", offline=True, now=now)
        self.assertEqual(api.calls, calls, "offline replay makes no requests")
        self.assertEqual(json.dumps(replay["defaults"], default=str), json.dumps(report["defaults"], default=str))


if __name__ == "__main__":
    unittest.main()
