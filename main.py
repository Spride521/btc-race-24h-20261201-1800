"""Selective trend-following bot for make.fun btc-race-24h-20261201-1800.

Trades cbBTC vs USDC on 1-minute bars, long only, one position at a time.
Enters only on a breakout in the direction of an established trend, exits on a
protective stop, a trailing exit, a trend-break exit or a time limit. No trade
count pressure in this race (guardrail is >= 1 trade), so it is selective:
fewer, higher-conviction trades with larger targets. A late-window fallback
takes one reduced-size trend entry after hour 21 if no trade has filled yet,
so the race window cannot end with zero trades.

Protocol: agent-fun/bars-replay/v1 via the kit SDK shim (vendor/makefun_bars.py).
Deterministic: no clock, no network, no randomness; all state is built from the
bars the harness sends. Prices are raw integers at price_scale 5, quantities at
qty_scale 8, USDC at quote_scale 6.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

SYMBOL = "CBBTC"

# Tunable parameters. The sweep harness overrides this dict per run.
# Chosen configuration (verified on the frozen 24h dev window, see
# verify-btc-24h/results.md): pullback entries in an established uptrend with
# patient exits. Dev: +$15.96 net, 4 round trips, max drawdown 0.47%.
PARAMS = {
    "fast": 30,            # fast EMA length (bars)
    "slow": 120,           # slow EMA length (bars)
    "slow_rise": 30,       # slow EMA must be rising over this many bars
    "breakout_n": 60,      # breakout lookback (unused in pullback mode)
    "breakout_bps": 10,    # breakout clearance in bps (unused in pullback mode)
    "atr_n": 45,           # true-range window for the volatility filter
    "atr_min_bps": 4,      # ATR must be at least this (bps of price)
    "atr_max_bps": 20,     # ... and at most this (bps of price)
    "size_frac": 0.50,     # fraction of equity per buy
    "stop_pct": 0.015,     # protective stop below the entry fill price
    "trail_arm": 0.010,    # gain at which the trailing exit arms
    "trail_pct": 0.010,    # trail distance below the highest close since entry
    "target_pct": None,    # if set, a fixed profit target (replaces the trailing exit)
    "ma_confirm": 6,       # slow EMA must be declining over this many bars (MA exit)
    "ma_exit": "slow",      # which EMA the trend-break exit watches ("fast" or "slow")
    "entry_mode": "pullback",  # "breakout" or "pullback" (buy the dip in an uptrend)
    "time_limit": 720,     # bars without enough progress -> exit
    "min_progress": 0.004, # progress (gain vs entry) the time limit requires
    "cooldown": 60,        # bars to wait after an exit before a new entry
    "daily_loss_halt": 0.03,  # halt new entries after this realised loss (fraction of start)
    "max_consec_losers": 3,   # ... or this many consecutive losing trades
    "dd_breaker": 0.10,    # halt + liquidate at this marked drawdown
    "slip_bps": 150,       # max slippage for normal orders
    "guard_slip_bps": 500,  # max slippage for the drawdown-breaker liquidation
    "fallback_bar": 1260,   # earliest bar (hour 21) the late-window fallback may fire
    "fallback_size_frac": 0.25,  # fallback buys at reduced size
    "fallback_atr_min_bps": 2,   # fallback needs some movement, not a trendless flat
}

START_CASH = 1_000_000_000  # quote units ($1,000 at quote_scale 6)

# In-memory trade log for diagnostics (no I/O, deterministic). Each entry is a
# dict: {"type": "buy"|"sell", "seq", "price", ...}. Empty in normal use; the
# sweep harness reads it after a run.
_EVENTS = []


class _Run:
    """Per-run strategy state, rebuilt from the bars the harness sends."""

    def __init__(self, params):
        p = params
        self.p = p
        self.closes = []      # raw closes, one per bar
        self.highs = []       # raw highs
        self.lows = []        # raw lows
        self.fast_ema = []    # fast EMA value per bar (float, seeded at first close)
        self.slow_ema = []    # slow EMA value per bar
        self.tr = []          # true range per bar (raw units)
        self.pending = None   # client_id of the order awaiting its fill
        self.pending_seq = -1  # batch seq the pending order was decided on
        self.in_position = False
        self.entry_price = 0  # fill price of the open position (raw units)
        self.entry_notional = 0  # cash spent on the open position (quote units)
        self.entry_seq = -1
        self.peak_close = 0   # highest close since entry
        self.peak_equity = START_CASH
        self.realised = 0     # realised PnL this run (quote units)
        self.consec_losers = 0
        self.last_exit_seq = -10 ** 9
        self.halted = False
        self.trades = 0
        self.pending_reason = None  # exit reason attached to the pending sell
        self.trail_armed = False  # set once the trailing exit's gain threshold is reached
        self.last_bar_t = -1      # ms timestamp of the last bar processed (dedup)
        self.pending_is_fallback = False  # the pending buy is a fallback entry

    def _ema(self, prev, value, n):
        k = 2.0 / (n + 1)
        return value * k + prev * (1.0 - k)

    def update_indicators(self, bar):
        o = int(bar["o"])
        h = int(bar["h"])
        low = int(bar["l"])
        c = int(bar["c"])
        self.closes.append(c)
        self.highs.append(h)
        self.lows.append(low)
        if len(self.closes) == 1:
            self.fast_ema.append(float(c))
            self.slow_ema.append(float(c))
            self.tr.append(h - low)
        else:
            prev_c = self.closes[-2]
            self.fast_ema.append(self._ema(self.fast_ema[-1], c, self.p["fast"]))
            self.slow_ema.append(self._ema(self.slow_ema[-1], c, self.p["slow"]))
            self.tr.append(max(h - low, abs(h - prev_c), abs(low - prev_c)))

    def atr_bps(self):
        n = self.p["atr_n"]
        if len(self.tr) < n:
            return None
        atr = sum(self.tr[-n:]) / n
        c = self.closes[-1]
        return atr / c * 10000.0

    def _trend_ok(self):
        """Established uptrend: fast EMA above slow EMA, slow EMA rising."""
        p = self.p
        n = len(self.closes)
        if n < max(p["slow"], p["slow_rise"] + 1, p["atr_n"]):
            return False
        i = n - 1
        if not (self.fast_ema[i] > self.slow_ema[i]):
            return False
        if not (self.slow_ema[i] > self.slow_ema[i - p["slow_rise"]]):
            return False
        return True

    def entry_signal(self):
        p = self.p
        n = len(self.closes)
        if n < max(p["slow"], p["breakout_n"] + 1, p["atr_n"]):
            return False
        if not self._trend_ok():
            return False
        i = n - 1
        atr = self.atr_bps()
        if atr is None or not (p["atr_min_bps"] <= atr <= p["atr_max_bps"]):
            return False
        c = self.closes[i]
        if p["entry_mode"] == "pullback":
            # price dipped to the fast EMA within the last 5 bars, now back above it
            touched = False
            for j in range(0, 5):
                if self.lows[i - j] <= self.fast_ema[i - j] * 1.001:
                    touched = True
                    break
            if not touched:
                return False
            if not (c > self.fast_ema[i]):
                return False
            return True
        hh = max(self.highs[i - p["breakout_n"]:i])
        if not (c > hh * (1.0 + p["breakout_bps"] / 10000.0)):
            return False
        return True

    def fallback_signal(self, state):
        """Late-window guardrail fallback: no trade has filled yet, hour 21 or
        later, and a live uptrend with some movement. Relaxes the pullback /
        ATR-band entry requirements but keeps the trend filter, so it never
        fires on a flat or falling market. Reduced size; the normal exits
        still apply. Never fires on a window where the normal signal already
        traded (on dev the first trade fills well before hour 21)."""
        p = self.p
        if self.trades != 0:
            return False
        if state.seq < p.get("fallback_bar", 1260):
            return False
        if not self._trend_ok():
            return False
        atr = self.atr_bps()
        if atr is None or atr < p.get("fallback_atr_min_bps", 2):
            return False
        return True

    def exit_reason(self, state):
        """Which exit fires now, or None. Only called while in position."""
        p = self.p
        c = self.closes[-1]
        entry = self.entry_price
        if c <= entry * (1.0 - p["stop_pct"]):
            return "stop"
        if p.get("target_pct") is not None:
            if c >= entry * (1.0 + p["target_pct"]):
                return "target"
        elif self.trail_armed and c <= self.peak_close * (1.0 - p["trail_pct"]):
            return "trail"
        i = len(self.closes) - 1
        ma = self.fast_ema if p.get("ma_exit", "fast") == "fast" else self.slow_ema
        if c < ma[i] and ma[i] < ma[i - p["ma_confirm"]]:
            return "ma"
        held = state.seq - self.entry_seq
        if held >= p["time_limit"] and (c / entry - 1.0) < p["min_progress"]:
            return "time"
        return None


_S = None


def _ensure(state):
    global _S
    if _S is None:
        _S = _Run(PARAMS)


def on_hello(state):
    # A new run: reset all per-run state (the harness runs one process per
    # execution, but a second run in the same interpreter must not inherit
    # indicators, halt state or diagnostics from the first).
    global _S
    _S = _Run(PARAMS)
    _EVENTS.clear()


def on_batch(state, batch):
    global _S
    # Run boundary in the same interpreter (no hello received, e.g. a test
    # harness driving batches directly): the first batch of a fresh run must
    # not inherit the previous run's bars.
    if state.seq == 0 and _S is not None and len(_S.closes) > 0:
        _S = _Run(PARAMS)
        _EVENTS.clear()
    _ensure(state)
    p = _S.p
    # --- 1. process this batch's fills (resolves last batch's orders) ---
    for f in batch.get("fills", []):
        if _S.pending is not None and f.get("client_id") == _S.pending:
            _S.pending = None
            _S.pending_seq = -1
            if f.get("status") == "filled":
                if f.get("side") == "buy":
                    _S.in_position = True
                    _S.entry_price = int(f["price"])
                    _S.entry_notional = int(f["notional_quote_units"])
                    _S.trail_armed = False
                    # NOTE: fill_bar is a millisecond timestamp in the real
                    # harness, not a bar index. Use this batch's seq (the bar
                    # index the fill is reported on) for all bar arithmetic.
                    _S.entry_seq = state.seq
                    _S.peak_close = int(f["price"])
                    _S.trades += 1
                    _EVENTS.append({"type": "buy", "seq": state.seq,
                                    "price": int(f["price"]),
                                    "fallback": _S.pending_is_fallback,
                                    "notional_usd": int(f["notional_quote_units"]) / 1e6})
                    _S.pending_is_fallback = False
                else:  # sell filled: position closed
                    proceeds = int(f["notional_quote_units"])
                    realised = proceeds - _S.entry_notional
                    _EVENTS.append({"type": "sell", "seq": state.seq,
                                    "price": int(f["price"]),
                                    "reason": _S.pending_reason,
                                    "hold_bars": state.seq - _S.entry_seq,
                                    "pnl_usd": realised / 1e6})
                    _S.pending_reason = None
                    _S.realised += realised
                    if realised < 0:
                        _S.consec_losers += 1
                    else:
                        _S.consec_losers = 0
                    _S.in_position = False
                    _S.trail_armed = False
                    _S.last_exit_seq = state.seq
                    if _S.realised <= -p["daily_loss_halt"] * START_CASH:
                        _S.halted = True
                    if _S.consec_losers >= p["max_consec_losers"]:
                        _S.halted = True
    # A fill is always delivered in the next batch; a pending order older than
    # a few batches is lost (never happens under the contract). Clear it so
    # the bot cannot get stuck, and let the account reconciliation below
    # repair the position state.
    if _S.pending is not None and state.seq - _S.pending_seq > 3:
        _S.pending = None
        _S.pending_reason = None
        _S.pending_is_fallback = False
        _S.pending_seq = -1
        _EVENTS.append({"type": "stale_pending", "seq": state.seq})
    # The account is authoritative; reconcile both ways. A fill is always
    # delivered in the next batch, so these paths should never trigger, but a
    # bot that disagrees with its account must not get stuck: it would block
    # entries forever (believing it holds a position it does not) or leave a
    # real position unmanaged.
    held_now = state.positions.get(SYMBOL)
    if _S.in_position and (held_now is None or held_now.qty == 0):
        # position gone with no matching sell fill: close out internally
        _S.in_position = False
        _S.pending = None
        _S.pending_reason = None
        _S.pending_seq = -1
        _S.trail_armed = False
        _S.last_exit_seq = state.seq
        _EVENTS.append({"type": "orphan_close", "seq": state.seq})
    elif not _S.in_position and held_now is not None and held_now.qty > 0 and _S.pending is None:
        # unexpected position: adopt it from the account (cost basis is fees
        # included, matching the fill accounting). Derive the entry price from
        # cost / qty at the hello scales.
        sym = state.symbols.get(SYMBOL)
        if sym is not None:
            entry_price = held_now.cost * 10 ** (int(sym["qty_scale"]) + int(sym["price_scale"])) // (held_now.qty * 10 ** int(state.hello["capital"]["quote_scale"]))
        else:
            entry_price = 0
        if entry_price <= 0:
            entry_price = state.close(SYMBOL) or 0
        _S.in_position = True
        _S.entry_notional = held_now.cost
        _S.entry_price = entry_price
        _S.entry_seq = state.seq
        c_now = state.close(SYMBOL)
        _S.peak_close = max(entry_price, c_now) if c_now else entry_price
        _S.trail_armed = False
        _EVENTS.append({"type": "adopt", "seq": state.seq,
                        "qty": held_now.qty, "cost_usd": held_now.cost / 1e6})
    # --- 2. equity peak / drawdown breaker ---
    eq = state.equity
    if eq > _S.peak_equity:
        _S.peak_equity = eq
    if _S.peak_equity > 0 and (float(_S.peak_equity - eq) / _S.peak_equity) >= p["dd_breaker"]:
        _S.halted = True
        # never submit a second sell while one is already pending: the pending
        # order's fill is delivered in the next batch
        if _S.in_position and _S.pending is None:
            held = state.positions.get(SYMBOL)
            if held is not None and held.qty > 0:
                _S.pending = "g%d" % state.seq
                _S.pending_seq = state.seq
                _S.pending_reason = "guard"
                return [{"side": "sell", "symbol": SYMBOL, "qty": held.qty,
                         "client_id": _S.pending,
                         "max_slippage_bps": p["guard_slip_bps"]}]
        return []
    # --- 3. fresh bar? update indicators (also during warmup, orders suppressed) ---
    bar = None
    for b in batch.get("bars", []):
        if b.get("symbol") == SYMBOL:
            bar = b
            break
    if bar is None:
        return []  # no fresh bar: never decide on stale data
    if int(bar["t"]) <= _S.last_bar_t:
        return []  # duplicate or out-of-order bar: never advance indicators twice
    _S.last_bar_t = int(bar["t"])
    _S.update_indicators(bar)
    if state.warming_up:
        return []
    if _S.in_position:
        _S.peak_close = max(_S.peak_close, _S.closes[-1])
        # Arm the trailing exit persistently: once the gain threshold is
        # reached the trail stays armed even if the price falls back below it.
        if _S.closes[-1] >= _S.entry_price * (1.0 + p["trail_arm"]):
            _S.trail_armed = True
        reason = _S.exit_reason(state)
        if reason is not None and _S.pending is None:
            held = state.positions.get(SYMBOL)
            if held is not None and held.qty > 0:
                _S.pending = "s%d" % state.seq
                _S.pending_seq = state.seq
                _S.pending_reason = reason
                return [{"side": "sell", "symbol": SYMBOL, "qty": held.qty,
                         "client_id": _S.pending,
                         "max_slippage_bps": p["slip_bps"]}]
        return []
    # --- 4. flat: consider an entry ---
    if _S.pending is not None or _S.halted:
        return []
    if state.seq - _S.last_exit_seq < p["cooldown"]:
        return []
    if len(_S.closes) < p["slow"]:
        return []
    if _S.entry_signal():
        size_frac = p["size_frac"]
        is_fallback = False
    elif _S.fallback_signal(state):
        # Late-window guardrail fallback (see fallback_signal): one
        # reduced-size entry so the window is not left with zero trades.
        size_frac = p["fallback_size_frac"]
        is_fallback = True
    else:
        return []
    notional = int(size_frac * eq)
    if notional < 1_000_000:  # below the $1 minimum notional
        return []
    if notional > state.cash:
        notional = state.cash
        if notional < 1_000_000:
            return []
    _S.pending = "b%d" % state.seq
    _S.pending_seq = state.seq
    _S.pending_is_fallback = is_fallback
    return [{"side": "buy", "symbol": SYMBOL, "notional_quote_units": notional,
             "client_id": _S.pending,
             "max_slippage_bps": p["slip_bps"]}]


if __name__ == "__main__":
    makefun_bars.run(on_batch, on_hello=on_hello)
