"""Exploratory four-hour cross-sectional forecasts (Polars + NumPy). Use development files only."""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

import naughty as nt

STEP_NS = 4 * 3600 * 10**9
FRESH_OFFSET_NS = (4 * 3600 - 15 * 60) * 10**9
EXEC_OFFSET_NS = (8 * 3600 + 5 * 60) * 10**9


def _to_utc_ns(df: pl.DataFrame, col: str) -> pl.DataFrame:
    dtype = df.schema[col]
    if dtype == pl.Utf8 or dtype == pl.String:
        expr = pl.col(col).str.to_datetime(time_zone="UTC", time_unit="ns")
    elif isinstance(dtype, pl.Datetime):
        if dtype.time_zone is None:
            expr = pl.col(col).dt.replace_time_zone("UTC").dt.cast_time_unit("ns")
        else:
            expr = pl.col(col).dt.convert_time_zone("UTC").dt.cast_time_unit("ns")
    else:
        expr = pl.col(col).cast(pl.Datetime("ns", "UTC"))
    return df.with_columns(expr.alias(col))


def _is_wide(df: pl.DataFrame) -> bool:
    return not {"t", "coin"}.issubset(df.columns)


def _split(x: pl.DataFrame) -> tuple[pl.Series | None, list[str], np.ndarray]:
    if "t" in x.columns:
        t = x["t"]
        cols = [c for c in x.columns if c != "t"]
    else:
        t = None
        cols = list(x.columns)
    return t, cols, x.select(cols).to_numpy().astype(float)


def _wrap(t: pl.Series | None, cols: list[str], arr: np.ndarray, dtype=float) -> pl.DataFrame:
    data: dict[str, object] = {}
    if t is not None:
        data["t"] = t
    for j, c in enumerate(cols):
        if dtype is bool:
            data[c] = arr[:, j].astype(bool)
        else:
            data[c] = arr[:, j].astype(float)
    return pl.DataFrame(data)


def _shift(arr: np.ndarray, k: int, fill: float = np.nan) -> np.ndarray:
    out = np.full(arr.shape, fill, dtype=float)
    if k == 0:
        return arr.astype(float, copy=True)
    if k > 0:
        if k < arr.shape[0]:
            out[k:] = arr[:-k]
    else:
        m = -k
        if m < arr.shape[0]:
            out[:-m] = arr[m:]
    return out


def _pct_change(arr: np.ndarray, k: int = 1) -> np.ndarray:
    prev = _shift(arr, k)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = arr / prev - 1.0
    out[~np.isfinite(out)] = np.nan
    return out


def _roll_mean(arr: np.ndarray, w: int) -> np.ndarray:
    n, m = arr.shape
    out = np.full((n, m), np.nan, dtype=float)
    if n < w:
        return out
    cs = np.cumsum(np.nan_to_num(arr, nan=0.0), axis=0)
    cc = np.cumsum(np.isfinite(arr).astype(np.int64), axis=0)
    win_sum = cs[w - 1 :].copy()
    win_cnt = cc[w - 1 :].copy()
    if n > w:
        win_sum[1:] -= cs[:-w]
        win_cnt[1:] -= cc[:-w]
    ok = win_cnt == w
    out[w - 1 :] = np.where(ok, win_sum / w, np.nan)
    return out


def _roll_std(arr: np.ndarray, w: int) -> np.ndarray:
    n, m = arr.shape
    out = np.full((n, m), np.nan, dtype=float)
    if n < w:
        return out
    for i in range(w - 1, n):
        blk = arr[i - w + 1 : i + 1]
        ok = np.isfinite(blk).all(axis=0)
        if np.any(ok):
            out[i, ok] = np.std(blk[:, ok], axis=0, ddof=1)
    return out


def _roll_beta(r: np.ndarray, btc: np.ndarray, w: int) -> np.ndarray:
    n, m = r.shape
    out = np.full((n, m), np.nan, dtype=float)
    if n < w:
        return out
    for i in range(w - 1, n):
        b = btc[i - w + 1 : i + 1]
        if not np.isfinite(b).all():
            continue
        b_c = b - b.mean()
        b_var = float(np.dot(b_c, b_c) / (w - 1))
        if b_var <= 0.0:
            continue
        blk = r[i - w + 1 : i + 1]
        ok = np.isfinite(blk).all(axis=0)
        if np.any(ok):
            blk_c = blk[:, ok] - blk[:, ok].mean(axis=0, keepdims=True)
            cov = (b_c[:, None] * blk_c).sum(axis=0) / (w - 1)
            out[i, ok] = cov / b_var
    return out


def _row_rank_pct(arr: np.ndarray) -> np.ndarray:
    """Average-tie percentile rank in (0, 1] per row (matching pandas rank(axis=1, pct=True))."""
    n, m = arr.shape
    out = np.full((n, m), np.nan, dtype=float)
    for i in range(n):
        row = arr[i]
        valid = np.flatnonzero(np.isfinite(row))
        cnt = len(valid)
        if cnt == 0:
            continue
        vals = row[valid]
        order = np.argsort(vals, kind="mergesort")
        svals = vals[order]
        ranks = np.empty(cnt, dtype=float)
        start = 0
        while start < cnt:
            end = start + 1
            while end < cnt and svals[end] == svals[start]:
                end += 1
            ranks[order[start:end]] = 0.5 * (start + 1 + end)
            start = end
        out[i, valid] = ranks / cnt
    return out


def _row_rank_first_desc(arr: np.ndarray) -> np.ndarray:
    """Descending rank with method='first' tie-breaking per row."""
    n, m = arr.shape
    out = np.full((n, m), np.nan, dtype=float)
    for i in range(n):
        row = arr[i]
        valid = np.flatnonzero(np.isfinite(row))
        cnt = len(valid)
        if cnt == 0:
            continue
        vals = row[valid]
        order = np.argsort(-vals, kind="mergesort")
        ranks = np.empty(cnt, dtype=float)
        ranks[order] = np.arange(1, cnt + 1, dtype=float)
        out[i, valid] = ranks
    return out


def _row_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    n = a.shape[0]
    out = np.full(n, np.nan, dtype=float)
    for i in range(n):
        ok = np.isfinite(a[i]) & np.isfinite(b[i])
        if np.count_nonzero(ok) < 2:
            continue
        va = a[i, ok] - a[i, ok].mean()
        vb = b[i, ok] - b[i, ok].mean()
        na = float(np.linalg.norm(va))
        nb = float(np.linalg.norm(vb))
        if na > 0.0 and nb > 0.0:
            out[i] = float(np.dot(va, vb) / (na * nb))
    return out


def _row_mean_nan(arr: np.ndarray) -> np.ndarray:
    cnt = np.isfinite(arr).sum(axis=1)
    s = np.where(np.isfinite(arr), arr, 0.0).sum(axis=1)
    return np.divide(s, cnt, out=np.full(arr.shape[0], np.nan, dtype=float), where=cnt > 0)


def _unstack_panel(frame: pl.DataFrame) -> dict[str, pl.DataFrame]:
    times = frame.select("t").unique().sort("t")["t"]
    coins = sorted(frame["coin"].unique().to_list())
    ts_ns = times.dt.epoch("ns").to_numpy()
    row_ts = frame["t"].dt.epoch("ns").to_numpy()
    r_idx = np.searchsorted(ts_ns, row_ts)
    coin_map = {c: i for i, c in enumerate(coins)}
    c_idx = np.fromiter(
        (coin_map[c] for c in frame["coin"].to_list()), dtype=np.int64, count=len(frame)
    )
    shape = (len(ts_ns), len(coins))
    data: dict[str, pl.DataFrame] = {}
    for col in frame.columns:
        if col in ("t", "coin"):
            continue
        dtype = frame.schema[col]
        mat = np.full(shape, np.nan, dtype=float)
        if isinstance(dtype, pl.Datetime):
            vals = frame[col].dt.cast_time_unit("ns").dt.epoch("ns").to_numpy().astype(float)
            # Null datetimes stay NaN
            null_mask = frame[col].is_null().to_numpy()
            vals[null_mask] = np.nan
        else:
            vals = frame[col].cast(pl.Float64, strict=False).to_numpy()
        mat[r_idx, c_idx] = vals
        data[col] = _wrap(times, coins, mat)
    return data


def _slice_rows(data_df: pl.DataFrame, mask: np.ndarray) -> pl.DataFrame:
    return data_df.filter(pl.Series(mask))


def _write_wide_csv(t: pl.Series | None, cols: list[str], arr: np.ndarray, path: Path) -> None:
    _wrap(t, cols, arr).write_csv(path)


def _write_series_csv(t: pl.Series | None, name: str, values: np.ndarray, path: Path) -> None:
    data: dict[str, object] = {}
    if t is not None:
        data["t"] = t
    data[name] = np.asarray(values, dtype=float)
    pl.DataFrame(data).write_csv(path)


def load(path: Path) -> pl.DataFrame:
    frame = pl.read_parquet(path)
    if not {"t", "coin"}.issubset(frame.columns):
        raise ValueError(f"{path}: expected 't' and 'coin' columns")
    frame = _to_utc_ns(frame, "t")
    if "last_trade" in frame.columns:
        frame = _to_utc_ns(frame, "last_trade")
    frame = frame.sort(["t", "coin"])
    if frame.select(["t", "coin"]).n_unique() != len(frame):
        raise ValueError("duplicate (t,coin) keys")
    return frame


def rank(x: pl.DataFrame) -> pl.DataFrame:
    t, cols, arr = _split(x)
    ranks = _row_rank_pct(arr)
    centered = ranks - _row_mean_nan(ranks)[:, None]
    return _wrap(t, cols, centered)


def features(
    data: dict[str, pl.DataFrame],
    size: int | None = None,
    leader: str | None = None,
    step_hours: float = 4.0,
) -> tuple[pl.DataFrame, dict[str, pl.DataFrame]]:
    """Only information through the current bucket. Separate from label construction."""
    t, cols, px = _split(data["px"])
    _, _, usd = _split(data["usd"])
    _, _, forced_sell = _split(data["forced_sell"])
    _, _, last_trade_raw = _split(data["last_trade"])
    if last_trade_raw.dtype == np.float64 and t is not None:
        # Already converted from Datetime -> epoch ns float in _unstack_panel
        lt_ns = last_trade_raw
    else:
        lt_ns = last_trade_raw
    if t is not None:
        t_ns = t.dt.epoch("ns").to_numpy().astype(float)[:, None]
        fresh_off_ns = max(0, int((step_hours * 3600 - 15 * 60) * 10**9))
        fresh = lt_ns >= (t_ns + fresh_off_ns)
    else:
        fresh = np.isfinite(lt_ns)

    r = _pct_change(px, 1)
    adv = _roll_mean(usd, 42)
    adv_fresh = np.where(fresh, adv, np.nan)
    eff_size = min(72, len(cols)) if size is None else min(int(size), len(cols))
    pool = _row_rank_first_desc(adv_fresh) <= eff_size
    mom = _pct_change(px, 6)
    if leader is not None and leader in cols:
        leader_idx = cols.index(leader)
    else:
        warm_end = min(42, usd.shape[0])
        warm_adv = np.nanmean(usd[:warm_end], axis=0) if warm_end > 0 else np.zeros(len(cols))
        warm_adv = np.where(np.isfinite(warm_adv), warm_adv, -np.inf)
        leader_idx = int(np.argmax(warm_adv))
    leader_ret = r[:, leader_idx]
    beta = _roll_beta(r, leader_ret, 42)
    leader_gap = beta * leader_ret[:, None] - r
    leader_gap[:, leader_idx] = np.nan  # self-exclude leader from peer residual
    with np.errstate(divide="ignore", invalid="ignore"):
        signals_arr: dict[str, np.ndarray] = {
            "momentum": mom,
            "reversal": -r,
            "exhaustion": forced_sell / usd,
            "leader_gap": leader_gap,
            "impact": r * adv / usd,
            "low_vol": -_roll_std(r, 42),
        }
        if "oi" in data:
            _, _, oi = _split(data["oi"])
            _, _, funding = _split(data["funding"])
            _, _, basis = _split(data["basis"])
            doi = _pct_change(oi, 1)
            signals_arr.update(
                oi_exit=-r * np.maximum(-doi, 0.0),
                funding=-funding,
                basis=-basis,
            )
        if "wallet" in data:
            _, _, imbalance = _split(data["imbalance"])
            _, _, wallet = _split(data["wallet"])
            r_pool = np.where(pool, r, np.nan)
            imb_pool = np.where(pool, imbalance, np.nan)
            rk_r = _row_rank_pct(r_pool)
            rk_r = rk_r - _row_mean_nan(rk_r)[:, None]
            rk_i = _row_rank_pct(imb_pool)
            rk_i = rk_i - _row_mean_nan(rk_i)[:, None]
            signals_arr.update(
                aggressive=imbalance,
                wallet=wallet,
                absorption=rk_r - rk_i,
            )
        if "resilience" in data:
            _, _, resilience = _split(data["resilience"])
            _, _, depth = _split(data["depth"])
            signals_arr.update(resilience=resilience, depth_impact=r / depth)

    pool_df = _wrap(t, cols, pool, dtype=bool)
    signals = {}
    for k, v in signals_arr.items():
        masked = np.where(pool & np.isfinite(v), v, np.nan)
        signals[k] = _wrap(t, cols, masked)
    return pool_df, signals


def labels(data: dict[str, pl.DataFrame], pool: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    t, cols, entry_raw = _split(data["entry"])
    _, _, px = _split(data["px"])
    _, _, pool_arr = _split(pool)
    pool_b = pool_arr.astype(bool)
    entry = _shift(entry_raw, -1)
    exit_px = _shift(entry, -1)
    missing = pool_b & ~np.isfinite(exit_px)
    # A last-trade mark is only a proxy for unresolved settlement.
    ex_eff = np.where(np.isfinite(exit_px), exit_px, _shift(px, -1))
    with np.errstate(divide="ignore", invalid="ignore"):
        y = ex_eff / entry - 1.0
    if np.any(pool_b & ~np.isfinite(y)):
        raise ValueError("unresolved forward returns in eligible pool")
    y_masked = np.where(pool_b, y, np.nan)
    return _wrap(t, cols, y_masked), _wrap(t, cols, missing, dtype=bool)


def ic(x: pl.DataFrame, y: pl.DataFrame) -> np.ndarray:
    _, _, xa = _split(x)
    _, _, ya = _split(y)
    mask = np.isfinite(xa) & np.isfinite(ya)
    rx = _row_rank_pct(np.where(mask, xa, np.nan))
    rx = rx - _row_mean_nan(rx)[:, None]
    ry = _row_rank_pct(np.where(mask, ya, np.nan))
    ry = ry - _row_mean_nan(ry)[:, None]
    return _row_corr(rx, ry)


def partial(x: pl.DataFrame, y: pl.DataFrame, control: pl.DataFrame) -> np.ndarray:
    # Project the ranked signal off contemporaneous reversal for each date.
    _, _, xa = _split(x)
    _, _, ya = _split(y)
    _, _, ca = _split(control)
    mask = np.isfinite(xa) & np.isfinite(ca) & np.isfinite(ya)
    z = _row_rank_pct(np.where(mask, ca, np.nan))
    z = z - _row_mean_nan(z)[:, None]
    a = _row_rank_pct(np.where(mask, xa, np.nan))
    a = a - _row_mean_nan(a)[:, None]
    ry = _row_rank_pct(np.where(mask, ya, np.nan))
    ry = ry - _row_mean_nan(ry)[:, None]
    num = np.where(mask, a * z, 0.0).sum(axis=1)
    den = np.where(mask, z * z, 0.0).sum(axis=1)
    slope = np.divide(num, den, out=np.full(len(xa), np.nan, dtype=float), where=den > 0)
    resid = a - z * slope[:, None]
    return _row_corr(resid, ry)


def interval(values: np.ndarray, block: int = 42) -> tuple[float, float]:
    """Circular block bootstrap over common time observations, never stacked coins."""
    v = np.asarray(values, dtype=float)
    if len(v) < block * 3 or int(np.isfinite(v).sum()) < block * 3:
        return float("nan"), float("nan")
    starts = np.random.default_rng(42).integers(len(v), size=(2000, (len(v) + block - 1) // block))
    idx = (starts[:, :, None] + np.arange(block)) % len(v)
    sample = v[idx.reshape(len(starts), -1)[:, : len(v)]]
    valid = np.isfinite(sample)
    counts = valid.sum(axis=1)
    means = np.divide(
        np.where(valid, sample, 0.0).sum(axis=1),
        counts,
        out=np.full(len(starts), np.nan),
        where=counts > 0,
    )
    if np.isfinite(means).mean() < 0.95:
        return float("nan"), float("nan")
    lo, hi = np.nanquantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def incremental(x: pl.DataFrame, y: pl.DataFrame, controls: list[pl.DataFrame]) -> np.ndarray:
    """Residualize ranked forecasts and outcomes on the same eligible peers."""
    _, _, xa = _split(x)
    _, _, ya = _split(y)
    ctrl_arrs = [_split(c)[2] for c in controls]
    mask = np.isfinite(xa) & np.isfinite(ya)
    for ca in ctrl_arrs:
        mask &= np.isfinite(ca)
    ranked = []
    for arr in [xa, ya, *ctrl_arrs]:
        rk = _row_rank_pct(np.where(mask, arr, np.nan))
        rk = rk - _row_mean_nan(rk)[:, None]
        ranked.append(rk)
    result = np.full(xa.shape[0], np.nan, dtype=float)
    for i in np.flatnonzero(mask.sum(axis=1) >= 12):
        blk = np.column_stack([v[i] for v in ranked])
        blk = blk[np.isfinite(blk).all(axis=1)]
        a, b = blk[:, :2], blk[:, 2:]
        residual = a - b @ np.linalg.lstsq(b, a, rcond=None)[0]
        scale = np.linalg.norm(residual, axis=0)
        if scale.min() > 1e-9:
            result[i] = float(residual[:, 0] @ residual[:, 1] / scale.prod())
    return result


def carry_contribution(data: dict[str, pl.DataFrame], weights: pl.DataFrame) -> np.ndarray:
    """First hour of the entry bucket is already settled. Include next boundary."""
    if "funding_first" not in data:
        return np.full(len(weights), np.nan, dtype=float)
    _, _, first = _split(data["funding_first"])
    _, _, fund = _split(data["funding"])
    _, _, w = _split(weights)
    paid = _shift(fund - first, -1) + _shift(first, -2)
    paid = paid[: len(w)]
    covered = np.all(np.isfinite(paid) | (w == 0.0), axis=1)
    raw = -(np.where(w == 0.0, 0.0, w * np.nan_to_num(paid, nan=0.0))).sum(axis=1)
    return np.where(covered, raw, np.nan)


def normalize(x: pl.DataFrame) -> pl.DataFrame:
    t, cols, arr = _split(x)
    denom = np.nansum(np.abs(arr), axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(denom > 0, arr / denom, 0.0)
    out = np.nan_to_num(out, nan=0.0)
    return _wrap(t, cols, out)


def portfolio(x: pl.DataFrame, y: pl.DataFrame, cost: float) -> tuple[np.ndarray, np.ndarray]:
    _, _, w = _split(normalize(x))
    _, _, ya = _split(y)
    gross = np.nansum(w * np.nan_to_num(ya, nan=0.0), axis=1)
    prev = np.vstack([np.zeros((1, w.shape[1])), w[:-1]])
    turnover = np.abs(w - prev).sum(axis=1)
    return gross - cost * turnover, turnover


def sharpe(r: np.ndarray) -> float:
    arr = np.asarray(r, dtype=float)
    valid = arr[np.isfinite(arr)]
    if len(valid) < 2:
        return float("nan")
    sd = float(valid.std(ddof=1))
    return float(valid.mean() / sd * np.sqrt(6 * 365.25)) if sd > 0.0 else float("nan")


def compare(signals: dict[str, pl.DataFrame], y: pl.DataFrame, cost: float, out: Path) -> None:
    t, cols, ya = _split(y)
    base = rank(signals["momentum"])
    split = len(y) * 2 // 3
    tr_end = max(0, split - 1)
    tr_mask = np.zeros(len(y), dtype=bool)
    tr_mask[:tr_end] = True
    te_mask = np.zeros(len(y), dtype=bool)
    te_mask[split:] = True

    _, _, base_arr = _split(base)
    variants: dict[str, pl.DataFrame] = {"momentum": base}
    y_tr_cnt = np.isfinite(ya[:tr_end]).sum(axis=1)
    for name, signal in signals.items():
        if name in ("reversal", "impact", "exhaustion"):
            _, _, sa = _split(signal)
            if np.array_equal(np.isfinite(sa[:tr_end]).sum(axis=1), y_tr_cnt):
                _, _, sr = _split(rank(signal))
                variants[name] = _wrap(t, cols, base_arr + sr)

    stats = []
    paths: dict[str, np.ndarray] = {}
    for name, x in variants.items():
        net, turn = portfolio(_slice_rows(x, tr_mask), _slice_rows(y, tr_mask), cost)
        paths[name] = net
        stats.append({"factor": name, "train_sharpe": sharpe(net), "turnover": float(turn.mean())})
    pl.DataFrame(stats).write_csv(out / "training.csv")

    t_tr = t.filter(pl.Series(tr_mask)) if t is not None else None
    ts_ns = (
        (t_tr.dt.epoch("ns").to_numpy() + EXEC_OFFSET_NS)
        if t_tr is not None
        else np.arange(tr_end, dtype=np.int64) * STEP_NS
    )
    mat = np.column_stack([paths[k] for k in paths])
    nt.validation.ReturnLedger.from_matrix(
        mat,
        timeframe="4h",
        ts_event=ts_ns,
        params_list=[{"overlay": k} for k in paths],
    ).save(out / "training.parquet")

    elig = [s for s in stats if s["factor"] != "momentum" and np.isfinite(s["train_sharpe"])]
    if not elig:
        print("No eligible overlay")
        return
    best = max(elig, key=lambda s: s["train_sharpe"])["factor"]
    ev_cols: dict[str, object] = {}
    if t is not None:
        ev_cols["t"] = t.filter(pl.Series(te_mask))
    for name in ("momentum", best):
        net, turn = portfolio(_slice_rows(variants[name], te_mask), _slice_rows(y, te_mask), cost)
        ev_cols[name] = net
        ev_cols[name + "_turnover"] = turn
    pl.DataFrame(ev_cols).write_csv(out / "evaluation.csv")
    delta = np.asarray(ev_cols[best], dtype=float) - np.asarray(ev_cols["momentum"], dtype=float)
    print(
        "Evaluation",
        ev_cols["t"][0] if "t" in ev_cols else 0,
        ev_cols["t"][-1] if "t" in ev_cols else len(delta) - 1,
        best,
        "Sharpe",
        sharpe(np.asarray(ev_cols["momentum"], dtype=float)),
        sharpe(np.asarray(ev_cols[best], dtype=float)),
        "mean change bps",
        float(delta.mean() * 1e4),
        "95% interval",
        np.array(interval(delta)) * 1e4,
    )


def diagnostics(
    signals: dict[str, pl.DataFrame],
    y: pl.DataFrame,
    data: dict[str, pl.DataFrame],
    out: Path,
    cost: float,
    idx_mask: np.ndarray,
) -> None:
    t, cols, ya = _split(y)
    _, _, usd_full = _split(data["usd"])
    adv = _roll_mean(usd_full, 42)[idx_mask]
    data_sliced = {k: _slice_rows(v, idx_mask) for k, v in data.items()}
    common = np.isfinite(ya)
    for signal in signals.values():
        common &= np.isfinite(_split(signal)[2])
    common &= common.sum(axis=1, keepdims=True) >= 12

    month_strs = (
        np.array(t.dt.strftime("%Y-%m").to_list()) if t is not None else np.array(["all"] * len(y))
    )
    uniq_months = sorted(set(month_strs.tolist()))

    adjusted_cols: dict[str, object] = {"t": t} if t is not None else {}
    paths_cols: dict[str, object] = {"t": t} if t is not None else {}
    turn_cols: dict[str, object] = {"t": t} if t is not None else {}
    contrib_cols: dict[str, object] = {"coin": cols}
    monthly_cols: dict[str, object] = {"month": uniq_months}
    rows = []
    adv_df = _wrap(t, cols, adv)

    for name, raw in signals.items():
        _, _, ra = _split(raw)
        xa = np.where(np.isfinite(ra).sum(axis=1, keepdims=True) >= 12, ra, np.nan)
        x = _wrap(t, cols, xa)
        score = ic(x, y)
        valid_idx = np.flatnonzero(np.isfinite(score))
        if len(valid_idx) == 0:
            rows.append({"factor": name, "bars": 0})
            continue
        s0, s1 = int(valid_idx[0]), int(valid_idx[-1]) + 1
        seg = score[s0:s1]
        lo, hi = interval(seg)
        m_vals = []
        pos_m = 0
        cnt_m = 0
        for ms in uniq_months:
            mm = month_strs == ms
            sv = score[mm]
            fin = sv[np.isfinite(sv)]
            if len(fin) >= 42:
                mv = float(fin.mean())
                m_vals.append(mv)
                cnt_m += 1
                if mv > 0.0:
                    pos_m += 1
            else:
                m_vals.append(float("nan"))
        monthly_cols[name] = m_vals

        liquid = _row_rank_first_desc(np.where(np.isfinite(ya), adv, np.nan)) <= 36
        rel = ya - _row_mean_nan(ya)[:, None]
        rk_x = _split(rank(x))[2]
        contrib = rk_x * rel
        c_cnt = np.isfinite(contrib).sum(axis=0)
        c_mean = np.divide(
            np.where(np.isfinite(contrib), contrib, 0.0).sum(axis=0),
            c_cnt,
            out=np.full(len(cols), np.nan, dtype=float),
            where=c_cnt >= 42,
        )
        contrib_cols[name] = c_mean
        per_coin_fin = c_mean[np.isfinite(c_mean)]

        q = _row_rank_pct(xa)
        top_y = _row_mean_nan(np.where(q > 0.8, ya, np.nan))
        bot_y = _row_mean_nan(np.where(q <= 0.2, ya, np.nan))
        spread = top_y - bot_y

        ctrls = [signals[k] for k in ("reversal", "low_vol", "momentum") if k != name]
        if name == "wallet":
            ctrls.append(signals["aggressive"])
        residual = incremental(x, y, [*ctrls, adv_df])
        adjusted_cols[name] = residual
        rlo, rhi = interval(residual[s0:s1])

        weights = rank(x)
        net, turn = portfolio(weights, y, cost)
        w_df = normalize(weights)
        _, _, w_arr = _split(w_df)
        carry = carry_contribution(data_sliced, w_df)
        carry_ok = np.isfinite(carry[s0:s1])
        carry_sub = carry[s0:s1][carry_ok]
        net_carry_sub = net[s0:s1][carry_ok] + carry_sub
        prev_w = np.vstack([np.zeros((1, w_arr.shape[1])), w_arr[:-1]])
        with np.errstate(divide="ignore", invalid="ignore"):
            peak_frac = np.nanmax(np.abs(w_arr - prev_w) * 1_000_000.0 / adv, axis=1)
        pf_fin = peak_frac[valid_idx]
        pf_fin = pf_fin[np.isfinite(pf_fin)]

        paired = ic(_wrap(t, cols, np.where(common, xa, np.nan)), y)
        p_span = np.full(len(y), np.nan, dtype=float)
        p_span[s0:s1] = net[s0:s1]
        paths_cols[name] = p_span
        turn_cols[name] = turn
        gross = net + cost * turn
        turn_sum = float(turn[s0:s1].sum())

        rows.append(
            {
                "factor": name,
                "bars": len(valid_idx),
                "first": str(t[int(valid_idx[0])]) if t is not None else str(valid_idx[0]),
                "last": str(t[int(valid_idx[-1])]) if t is not None else str(valid_idx[-1]),
                "adjusted_ic": float(np.nanmean(residual))
                if np.isfinite(residual).any()
                else float("nan"),
                "adjusted_low": rlo,
                "adjusted_high": rhi,
                "common_ic": float(np.nanmean(paired))
                if np.isfinite(paired).any()
                else float("nan"),
                "common_bars": int(np.isfinite(paired).sum()),
                "p95_peak_fraction_1m": float(np.quantile(pf_fin, 0.95))
                if len(pf_fin)
                else float("nan"),
                "funded_bars": len(carry_sub),
                "funding_pnl_bps": float(carry_sub.mean() * 1e4)
                if len(carry_sub)
                else float("nan"),
                "funded_net_bps": float(net_carry_sub.mean() * 1e4)
                if len(net_carry_sub)
                else float("nan"),
                "gross_bps": float(gross[s0:s1].mean() * 1e4),
                "turnover": float(turn[s0:s1].mean()),
                "break_even_bps": float(gross[s0:s1].sum() * 1e4 / turn_sum)
                if turn_sum > 0
                else float("nan"),
                "net_bps": float(net[s0:s1].mean() * 1e4),
                "coins": int(np.any(np.isfinite(xa), axis=0).sum()),
                "mean_names": float(np.isfinite(xa[valid_idx]).sum(axis=1).mean()),
                "ic": float(score[valid_idx].mean()),
                "lower": lo,
                "upper": hi,
                "positive_months": pos_m,
                "months": cnt_m,
                "liquid_ic": float(np.nanmean(ic(_wrap(t, cols, np.where(liquid, xa, np.nan)), y))),
                "other_ic": float(np.nanmean(ic(_wrap(t, cols, np.where(~liquid, xa, np.nan)), y))),
                "residual_ic": float(np.nanmean(partial(x, y, signals["reversal"])))
                if name != "reversal"
                else float("nan"),
                "positive_coin_fraction": float((per_coin_fin > 0).mean())
                if len(per_coin_fin)
                else float("nan"),
                "lobo_net_bps": float((np.nansum(per_coin_fin) - np.nanmax(per_coin_fin)) * 1e4)
                if len(per_coin_fin) >= 2
                else float("nan"),
                "spread_bps": float(np.nanmean(spread) * 1e4)
                if np.isfinite(spread).any()
                else float("nan"),
            }
        )

    pl.DataFrame(adjusted_cols).write_csv(out / "adjusted_ic.csv")
    pl.DataFrame(paths_cols).write_csv(out / "factor_returns.csv")
    pl.DataFrame(turn_cols).write_csv(out / "turnover.csv")
    pl.DataFrame(contrib_cols).write_csv(out / "contribution.csv")
    pl.DataFrame(monthly_cols).write_csv(out / "monthly.csv")
    pl.DataFrame(rows).write_csv(out / "factors.csv")


def check_fixed(
    signals: dict[str, pl.DataFrame], y: pl.DataFrame, cost: float, out: Path, name: str
) -> None:
    """Follow one frozen forecast on a new period without ranking alternatives."""
    if name not in signals:
        raise ValueError(f"Unknown fixed factor: {name}")
    t, _, ya = _split(y)
    market = _row_mean_nan(ya)
    paths_cols: dict[str, object] = {"t": t} if t is not None else {}
    paths_cols["equal_market"] = market
    day_strs = (
        np.array(t.dt.strftime("%Y-%m-%d").to_list())
        if t is not None
        else np.array(["all"] * len(y))
    )
    uniq_days, day_codes = np.unique(day_strs, return_inverse=True)

    rows = []
    y_cnt = np.isfinite(ya).sum(axis=1)
    for key in ("momentum", name):
        x = signals[key]
        _, _, xa = _split(x)
        if np.any(np.isfinite(xa).sum(axis=1) < 0.95 * y_cnt):
            raise ValueError("less than 95% coverage for fixed forecast")
        net, turn = portfolio(rank(x), y, cost)
        paths_cols[key] = net
        mvar = float(np.var(market, ddof=1)) if len(market) > 1 else 0.0
        beta = float(np.cov(net, market, ddof=1)[0, 1] / mvar) if mvar > 0.0 else float("nan")
        alpha = net - beta * market if np.isfinite(beta) else np.full(len(net), np.nan)
        daily = np.bincount(day_codes, weights=net, minlength=len(uniq_days))
        best_day = int(np.argmax(daily))
        scores = ic(x, y)
        lo, hi = interval(net)
        rows.append(
            {
                "factor": key,
                "bars": len(y),
                "ic": float(np.nanmean(scores)),
                "turnover": float(turn.mean()),
                "sharpe": sharpe(net),
                "mean_bps": float(1e4 * net.mean()),
                "lower_bps": float(1e4 * lo),
                "upper_bps": float(1e4 * hi),
                "market_beta": beta,
                "intercept_bps": float(1e4 * np.nanmean(alpha))
                if np.isfinite(alpha).any()
                else float("nan"),
                "without_best_day_bps": float(1e4 * net[day_codes != best_day].mean()),
                "positive_days": int(np.count_nonzero(daily > 0)),
                "days": len(uniq_days),
            }
        )
    pl.DataFrame(paths_cols).write_csv(out / "paths.csv")
    fixed_df = pl.DataFrame(rows)
    fixed_df.write_csv(out / "fixed.csv")
    print(fixed_df)


def run(
    panel: Path,
    extras: list[Path],
    out: Path,
    bps: float,
    fixed: str | None = None,
    start: str | None = None,
    leader: str | None = None,
    step_hours: float = 4.0,
    pool_size: int | None = None,
    tail_z: float | None = None,
) -> None:
    frame = load(panel)
    for path in extras:
        frame = frame.join(load(path), on=["t", "coin"], how="left")
    data = _unstack_panel(frame)
    t_all = data["px"]["t"]
    t_ns = t_all.dt.epoch("ns").to_numpy()
    step_ns = round(step_hours * 3600 * 10**9)
    if len(t_ns) > 1 and not np.all(np.diff(t_ns) == step_ns):
        raise ValueError(f"missing {step_hours:g}-hour buckets")
    pool_all, signals_all = features(data, size=pool_size, leader=leader, step_hours=step_hours)

    idx_mask = np.zeros(len(t_ns), dtype=bool)
    idx_mask[42:-2] = True
    if start:
        start_ns = int(
            pl.Series([start]).str.to_datetime(time_zone="UTC", time_unit="ns").dt.epoch("ns")[0]
        )
        idx_mask &= t_ns >= start_ns
    _, cols, pool_arr = _split(pool_all)
    target_pool = min(72, len(cols)) if pool_size is None else min(int(pool_size), len(cols))
    if int(idx_mask.sum()) < 126 or not np.all(pool_arr[idx_mask].sum(axis=1) == target_pool):
        raise ValueError(f"need at least 126 full {target_pool}-market observations after warmup")

    t_idx = t_all.filter(pl.Series(idx_mask))
    pool = _slice_rows(pool_all, idx_mask)
    signals = {k: _slice_rows(v, idx_mask) for k, v in signals_all.items()}
    pool_for_labels = _wrap(t_all, cols, np.where(idx_mask[:, None], pool_arr, False), dtype=bool)
    y_all, missing_all = labels(data, pool_for_labels)
    y = _slice_rows(y_all, idx_mask)
    missing = _slice_rows(missing_all, idx_mask)

    out.mkdir(parents=True, exist_ok=False)
    # Write sparse estimated exits
    _, _, miss_arr = _split(missing)
    mr, mc = np.nonzero(miss_arr)
    pl.DataFrame(
        {
            "t": t_idx.gather(mr.tolist()),
            "coin": [cols[j] for j in mc],
            "estimated": [True] * len(mr),
        }
    ).write_csv(out / "estimated_exits.csv")
    pool.write_csv(out / "universe.csv")
    _, _, usd_all = _split(data["usd"])
    raw_rank = _row_rank_first_desc(_roll_mean(usd_all, 42)[idx_mask])
    _write_wide_csv(
        t_idx, cols, np.where(raw_rank <= target_pool, raw_rank, np.nan), out / "top72.csv"
    )

    if fixed:
        check_fixed(signals, y, bps / 10000.0, out, fixed)
        return

    # Keep predictors separate from forward labels for reuse.
    sig_names = list(signals.keys())
    sig_mats = [_split(signals[k])[2] for k in sig_names]
    any_fin = np.zeros_like(sig_mats[0], dtype=bool)
    for m in sig_mats:
        any_fin |= np.isfinite(m)
    rr, cc = np.nonzero(any_fin)
    feat_dict: dict[str, object] = {
        "t": t_idx.gather(rr.tolist()),
        "coin": [cols[j] for j in cc],
    }
    for name, mat in zip(sig_names, sig_mats, strict=True):
        feat_dict[name] = mat[rr, cc]
    pl.DataFrame(feat_dict).write_parquet(out / "features.parquet")

    compare(signals, y, bps / 10000.0, out)
    diagnostics(signals, y, data, out, bps / 10000.0, idx_mask)
    if tail_z is not None and tail_z > 0:
        _, _, ya_t = _split(y)
        tail_rows = []
        for name, sig_df in signals.items():
            _, _, xa_t = _split(sig_df)
            mu = _row_mean_nan(xa_t)[:, None]
            sd = np.nanstd(xa_t, axis=1, keepdims=True)
            with np.errstate(divide="ignore", invalid="ignore"):
                z = (xa_t - mu) / sd
            hi = np.isfinite(z) & np.isfinite(ya_t) & (z >= tail_z)
            lo = np.isfinite(z) & np.isfinite(ya_t) & (z <= -tail_z)
            tail_rows.append(
                {
                    "factor": name,
                    "tail_z": float(tail_z),
                    "hi_events": int(hi.sum()),
                    "hi_mean_bps": float(1e4 * np.nanmean(ya_t[hi])) if hi.any() else float("nan"),
                    "lo_events": int(lo.sum()),
                    "lo_mean_bps": float(1e4 * np.nanmean(ya_t[lo])) if lo.any() else float("nan"),
                }
            )
        pl.DataFrame(tail_rows).write_csv(out / "tail_events.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--extra", type=Path, action="append", default=[])
    parser.add_argument("--bps", type=float, default=5)
    parser.add_argument("--fixed", help="only compare this single factor with momentum")
    parser.add_argument("--start", help="first scored UTC bucket start after warmup")
    parser.add_argument(
        "--leader", help="explicit leader symbol for leader_gap (default: highest warmup ADV)"
    )
    parser.add_argument(
        "--step-hours", type=float, default=4.0, help="bar spacing in hours (default: 4)"
    )
    parser.add_argument(
        "--pool-size",
        type=int,
        default=None,
        help="liquidity pool size (default: min(72, n_coins))",
    )
    parser.add_argument(
        "--tail-z", type=float, default=None, help="optional cross-sectional tail z threshold"
    )
    args = parser.parse_args()
    if not np.isfinite(args.bps) or args.bps < 0:
        parser.error("bps must be finite and nonnegative")
    run(
        args.panel,
        args.extra,
        args.out,
        args.bps,
        args.fixed,
        args.start,
        leader=args.leader,
        step_hours=args.step_hours,
        pool_size=args.pool_size,
        tail_z=args.tail_z,
    )
