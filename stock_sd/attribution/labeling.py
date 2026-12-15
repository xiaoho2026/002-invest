"""Strict A-share path-aware Triple-Barrier labeling and wave deduplication (2016-2022 only)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TrackLabelConfig:
    """Path-aware Triple-Barrier specification for a strategy track."""

    track: str
    horizon_days: int
    target_gain: float
    stop_loss: float
    cooldown_days: int
    round_trip_cost: float = 0.003
    max_entry_calendar_gap: int = 15  # Guards against long trading halts between T0 and T0+1
    # Anti-fish-tail guardrails (applied during rule discovery & ignition selection)
    max_ret_5d_atr: float = 3.2
    max_turn_level_5d: float = 18.0


DEFAULT_GENTLE_TRACK = TrackLabelConfig(
    track="gentle_mid_long",
    horizon_days=60,
    target_gain=0.25,
    stop_loss=0.10,
    cooldown_days=20,
    round_trip_cost=0.003,
    max_ret_5d_atr=3.0,
    max_turn_level_5d=16.0,
)

DEFAULT_SHORT_TRACK = TrackLabelConfig(
    track="short_capital",
    horizon_days=15,
    target_gain=0.15,
    stop_loss=0.06,
    cooldown_days=10,
    round_trip_cost=0.003,
    max_ret_5d_atr=4.0,
    max_turn_level_5d=22.0,
)


def label_single_stock_track(
    dates_ns: np.ndarray,
    adj_open: np.ndarray,
    adj_high: np.ndarray,
    adj_low: np.ndarray,
    adj_close: np.ndarray,
    is_suspended: np.ndarray,
    is_open_limit_up: np.ndarray,
    is_one_word_limit_up: np.ndarray,
    is_open_limit_down: np.ndarray,
    is_one_word_limit_down: np.ndarray,
    cfg: TrackLabelConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact A-share T+1 path-aware Triple-Barrier labels for one stock.

    Returns arrays of length N:
      - y: int8  (1 = hit target before stop-loss; 0 = stop-loss or time expiry; -1 = censored/unbuyable)
      - outcome: int8 (1 = take_profit, 0 = stop_loss, 2 = time_expiry, -1 = invalid/censored)
      - net_ret: float32 (exact path net return after round-trip cost; NaN if invalid)
      - hold_days: int16 (bars from T0+1 entry to exit; -1 if invalid)
    """
    n = len(adj_open)
    y = np.full(n, -1, dtype=np.int8)
    outcome = np.full(n, -1, dtype=np.int8)
    net_ret = np.full(n, np.nan, dtype=np.float32)
    hold_days = np.full(n, -1, dtype=np.int16)

    h = cfg.horizon_days
    # Need T0 (i), entry T0+1 (i+1), and forward bars up to T0+h (i+h) strictly inside window
    if n <= h + 1:
        return y, outcome, net_ret, hold_days

    n_valid_i = n - h  # i in [0, n - h - 1], so i + h <= n - 1
    entry_idx = np.arange(1, n_valid_i + 1)
    entry_px = adj_open[entry_idx]

    # Calendar gap check between T0 and T0+1 (in days)
    cal_gap_days = (dates_ns[entry_idx] - dates_ns[entry_idx - 1]) / np.timedelta64(1, "D")

    buyable = (
        (entry_px > 0.0)
        & np.isfinite(entry_px)
        & (~is_suspended[entry_idx])
        & (~is_one_word_limit_up[entry_idx])
        & (~is_open_limit_up[entry_idx])
        & (cal_gap_days <= cfg.max_entry_calendar_gap)
    )

    # T+1 lock: earliest exit bar is i + 2; latest bar in horizon is i + h.
    # Window length = h - 1 bars: offsets k = 0..(h-2) correspond to bar index j = i + 2 + k.
    win_len = h - 1
    if win_len <= 0:
        return y, outcome, net_ret, hold_days

    # Slice from index 2..n-1 has length n - 2; sliding window of win_len yields (n - 2 - win_len + 1) = n - h = n_valid_i rows!
    open_win = np.lib.stride_tricks.sliding_window_view(adj_open[2:], win_len)[:n_valid_i]
    high_win = np.lib.stride_tricks.sliding_window_view(adj_high[2:], win_len)[:n_valid_i]
    low_win = np.lib.stride_tricks.sliding_window_view(adj_low[2:], win_len)[:n_valid_i]

    sl_px = entry_px[:, None] * (1.0 - cfg.stop_loss)
    tp_px = entry_px[:, None] * (1.0 + cfg.target_gain)

    hit_sl_mat = low_win <= sl_px
    hit_tp_mat = high_win >= tp_px

    has_sl = hit_sl_mat.any(axis=1)
    has_tp = hit_tp_mat.any(axis=1)

    first_sl = np.where(has_sl, np.argmax(hit_sl_mat, axis=1), win_len)
    first_tp = np.where(has_tp, np.argmax(hit_tp_mat, axis=1), win_len)

    # Conservative tie-breaking: if both barriers touch on same bar (first_sl == first_tp), stop-loss wins.
    tp_wins = buyable & has_tp & (first_tp < first_sl)
    sl_wins = buyable & has_sl & (first_sl <= first_tp)
    time_exp = buyable & (~tp_wins) & (~sl_wins)

    # Exit bar index j in full stock array
    # k = offset inside window (0 .. win_len - 1), j = i + 2 + k
    idx_i = np.arange(n_valid_i)

    # 1) Take-profit settlement
    if np.any(tp_wins):
        ii = idx_i[tp_wins]
        kk = first_tp[tp_wins]
        jj = ii + 2 + kk
        # If opened above target (gap-up open), settle at open; otherwise settle at exact target_gain
        open_ret = adj_open[jj] / entry_px[ii] - 1.0
        gross = np.maximum(open_ret, cfg.target_gain)
        y[ii] = 1
        outcome[ii] = 1
        net_ret[ii] = (gross - cfg.round_trip_cost).astype(np.float32)
        hold_days[ii] = (kk + 1).astype(np.int16)

    # 2) Stop-loss settlement (with realistic gap-down & one-word limit-down deferral)
    if np.any(sl_wins):
        ii = idx_i[sl_wins]
        kk = first_sl[sl_wins]
        jj = ii + 2 + kk
        # Vectorized standard path first
        open_ret = adj_open[jj] / entry_px[ii] - 1.0
        # Gap down below stop-loss settles at actual open, not fantasy -stop_loss
        gross = np.minimum(open_ret, -cfg.stop_loss)
        y[ii] = 0
        outcome[ii] = 0
        net_ret[ii] = (gross - cfg.round_trip_cost).astype(np.float32)
        hold_days[ii] = (kk + 1).astype(np.int16)

        # Defer exits blocked by one-word limit-down or suspension
        blocked = is_one_word_limit_down[jj] | is_suspended[jj]
        if np.any(blocked):
            for idx_b in np.flatnonzero(blocked):
                orig_i = int(ii[idx_b])
                j_cur = int(jj[idx_b])
                ep = float(entry_px[orig_i])
                while j_cur < n - 1 and (is_one_word_limit_down[j_cur] or is_suspended[j_cur]):
                    j_cur += 1
                # If the unblocked day opened at limit-down then broke open, settle at close; else open
                exit_px = float(adj_close[j_cur] if is_open_limit_down[j_cur] else adj_open[j_cur])
                net_ret[orig_i] = np.float32(exit_px / ep - 1.0 - cfg.round_trip_cost)
                hold_days[orig_i] = np.int16(min(j_cur - (orig_i + 1), 32000))

    # 3) Time-barrier expiry settlement (j = i + h)
    if np.any(time_exp):
        ii = idx_i[time_exp]
        jj = ii + h
        y[ii] = 0
        outcome[ii] = 2
        net_ret[ii] = (adj_close[jj] / entry_px[ii] - 1.0 - cfg.round_trip_cost).astype(np.float32)
        hold_days[ii] = np.int16(h - 1)

        blocked = is_one_word_limit_down[jj] | is_suspended[jj]
        if np.any(blocked):
            for idx_b in np.flatnonzero(blocked):
                orig_i = int(ii[idx_b])
                j_cur = int(jj[idx_b])
                ep = float(entry_px[orig_i])
                while j_cur < n - 1 and (is_one_word_limit_down[j_cur] or is_suspended[j_cur]):
                    j_cur += 1
                exit_px = float(adj_close[j_cur] if is_open_limit_down[j_cur] else adj_open[j_cur])
                net_ret[orig_i] = np.float32(exit_px / ep - 1.0 - cfg.round_trip_cost)
                hold_days[orig_i] = np.int16(min(j_cur - (orig_i + 1), 32000))

    return y, outcome, net_ret, hold_days


def compute_panel_track_labels(
    bars_df: pd.DataFrame,
    track_cfgs: list[TrackLabelConfig],
) -> pd.DataFrame:
    """Compute multi-track forward labels on a (code, date)-sorted bars DataFrame.

    Assumes `bars_df` is already truncated strictly to `date <= end_date` (e.g. 2022-12-30).
    """
    if bars_df.empty:
        return pd.DataFrame()

    df = bars_df.sort_values(["code", "date"], kind="mergesort").reset_index(drop=True)
    codes = df["code"].to_numpy()
    dates_ns = pd.to_datetime(df["date"]).to_numpy(dtype="datetime64[ns]")
    adj = df["cum_adj_factor"].to_numpy(dtype=np.float64)
    adj_open = df["open"].to_numpy(dtype=np.float64) * adj
    adj_high = df["high"].to_numpy(dtype=np.float64) * adj
    adj_low = df["low"].to_numpy(dtype=np.float64) * adj
    adj_close = df["close"].to_numpy(dtype=np.float64) * adj

    is_susp = df["is_suspended"].fillna(False).to_numpy(dtype=bool)
    is_open_lu = df["is_open_limit_up"].fillna(False).to_numpy(dtype=bool)
    is_ow_lu = df["is_one_word_limit_up"].fillna(False).to_numpy(dtype=bool)
    is_open_ld = df["is_open_limit_down"].fillna(False).to_numpy(dtype=bool)
    is_ow_ld = df["is_one_word_limit_down"].fillna(False).to_numpy(dtype=bool)

    n = len(df)
    # Stock group boundaries
    change_idx = np.flatnonzero(codes[1:] != codes[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [n]))

    # Track T0+1 buyability flags for noise exclusion reporting
    next_open_lu = np.zeros(n, dtype=bool)
    next_ow_lu = np.zeros(n, dtype=bool)
    for s, e in zip(starts, ends):
        if e - s > 1:
            next_open_lu[s : e - 1] = is_open_lu[s + 1 : e]
            next_ow_lu[s : e - 1] = is_ow_lu[s + 1 : e]

    out_cols: dict[str, np.ndarray] = {
        "code": codes,
        "date": df["date"].to_numpy(),
        "next_open_limit_up": next_open_lu,
        "next_one_word_limit_up": next_ow_lu,
    }

    for cfg in track_cfgs:
        y_all = np.full(n, -1, dtype=np.int8)
        out_all = np.full(n, -1, dtype=np.int8)
        ret_all = np.full(n, np.nan, dtype=np.float32)
        hd_all = np.full(n, -1, dtype=np.int16)

        for s, e in zip(starts, ends):
            y_s, out_s, ret_s, hd_s = label_single_stock_track(
                dates_ns=dates_ns[s:e],
                adj_open=adj_open[s:e],
                adj_high=adj_high[s:e],
                adj_low=adj_low[s:e],
                adj_close=adj_close[s:e],
                is_suspended=is_susp[s:e],
                is_open_limit_up=is_open_lu[s:e],
                is_one_word_limit_up=is_ow_lu[s:e],
                is_open_limit_down=is_open_ld[s:e],
                is_one_word_limit_down=is_ow_ld[s:e],
                cfg=cfg,
            )
            y_all[s:e] = y_s
            out_all[s:e] = out_s
            ret_all[s:e] = ret_s
            hd_all[s:e] = hd_s

        prefix = cfg.track
        out_cols[f"y_{prefix}"] = y_all
        out_cols[f"outcome_{prefix}"] = out_all
        out_cols[f"net_ret_{prefix}"] = ret_all
        out_cols[f"hold_days_{prefix}"] = hd_all

    return pd.DataFrame(out_cols)


def deduplicate_waves_fast(
    hit_indices: np.ndarray,
    stock_ids: np.ndarray,
    stock_seq: np.ndarray,
    cooldown: int,
) -> np.ndarray:
    """Greedy chronological per-stock cooldown deduplication on (stock_id, stock_seq)-sorted panel.

    Parameters
    ----------
    hit_indices : sorted 1-D integer indices into the panel (which is sorted by (stock_id, stock_seq))
    stock_ids   : int32 stock id array of full panel
    stock_seq   : int32 per-stock trading bar sequence number (0, 1, 2, ...) of full panel
    cooldown    : minimum trading bars between two independent wave triggers for the same stock
    """
    if len(hit_indices) == 0:
        return hit_indices
    s_list = stock_ids[hit_indices].tolist()
    d_list = stock_seq[hit_indices].tolist()
    idx_list = hit_indices.tolist()

    kept: list[int] = []
    last_s = -1
    last_d = -10**9
    for idx, s, d in zip(idx_list, s_list, d_list):
        if s != last_s or (d - last_d) >= cooldown:
            kept.append(idx)
            last_s = s
            last_d = d
    return np.array(kept, dtype=np.int64)


def select_ignition_waves(
    pos_indices: np.ndarray,
    stock_ids: np.ndarray,
    stock_seq: np.ndarray,
    hold_days: np.ndarray,
    ret_5d_atr: np.ndarray,
    vol_ratio_20d: np.ndarray,
    bar_close_pos: np.ndarray,
    cooldown: int,
    max_ret_5d_atr: float,
) -> np.ndarray:
    """Cluster contiguous positive-label days per stock into waves and pick each wave's T0 ignition bar.

    Inside each wave (consecutive positive days separated by < cooldown bars), prefers the earliest
    non-overextended bar with active K-line demand (vol_ratio_20d >= 1.1 or bar_close_pos >= 0.6)
    and shortest time to reach target (highest launch speed), avoiding both dead pre-launch days
    and overheated fish-tail tops.
    """
    if len(pos_indices) == 0:
        return pos_indices

    s_arr = stock_ids[pos_indices]
    d_arr = stock_seq[pos_indices]
    hd_arr = hold_days[pos_indices]
    r5_arr = ret_5d_atr[pos_indices]
    vr_arr = vol_ratio_20d[pos_indices]
    bcp_arr = bar_close_pos[pos_indices]

    # Split into waves whenever stock changes or bar gap >= cooldown
    new_wave = np.empty(len(pos_indices), dtype=bool)
    new_wave[0] = True
    new_wave[1:] = (s_arr[1:] != s_arr[:-1]) | ((d_arr[1:] - d_arr[:-1]) >= cooldown)
    wave_starts = np.flatnonzero(new_wave)
    wave_ends = np.concatenate((wave_starts[1:], [len(pos_indices)]))

    chosen: list[int] = []
    for ws, we in zip(wave_starts, wave_ends):
        if we - ws == 1:
            chosen.append(int(pos_indices[ws]))
            continue

        # Score candidate bars inside this wave: prefer non-overextended + active ignition + fast launch
        r5_w = r5_arr[ws:we]
        vr_w = vr_arr[ws:we]
        bcp_w = bcp_arr[ws:we]
        hd_w = hd_arr[ws:we]

        not_tail = np.isnan(r5_w) | (r5_w <= max_ret_5d_atr)
        active_ignition = (np.nan_to_num(vr_w, nan=0.0) >= 1.15) & (np.nan_to_num(bcp_w, nan=0.0) >= 0.55)
        speed = 1.0 / np.maximum(hd_w.astype(np.float64), 1.0)

        # Tiered priority: (1) non-tail & active ignition -> highest speed; (2) non-tail -> highest speed; (3) earliest
        if np.any(not_tail & active_ignition):
            cand = np.flatnonzero(not_tail & active_ignition)
            best_rel = int(cand[np.argmax(speed[cand])])
        elif np.any(not_tail):
            cand = np.flatnonzero(not_tail)
            best_rel = int(cand[np.argmax(speed[cand])])
        else:
            best_rel = 0
        chosen.append(int(pos_indices[ws + best_rel]))

    return np.array(chosen, dtype=np.int64)
