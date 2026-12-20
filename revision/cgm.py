"""Source-QC range screening, duplicate handling, shared grids and exact R metrics."""

import subprocess
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

R_SOURCE = Path(__file__).with_name("metrics.R")
METRICS = ["mean", "sd", "cv", "mage_iglu", "modd", "conga24", "gvp", "mag60", "sd_roc"]
ALTERNATE = {
    "mage_iglu": "mage_rGV_segments",
    "modd": "rGV_modd",
    "conga24": "rGV_conga24",
}
VARIANTS = ("primary", "gap15", "after24h")
ANCHOR = pd.Timestamp("2000-01-01", tz="UTC")
A_TRACES = 240


def check_r(executable):
    try:
        out = subprocess.run(
            [executable, "--vanilla", str(R_SOURCE), "--check"],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        raise RuntimeError(
            f"R preflight failed. Check Rscript, iglu and rGV per README. {getattr(e, 'stderr', e)}"
        ) from e
    return dict(item.split("=") for item in out.stdout.strip().split())


def make_traces(ids, rng, comparison):
    """An arbitrary UTC clock. No files, sampled records or fitted parameters."""
    ticks = pd.date_range(ANCHOR, periods=14 * 96 + 1, freq="15min")
    ticks = ticks.delete([110, 500, 501, 502, 503]).insert(0, ticks[120])
    rows = []
    for i, key in enumerate(ids):
        # Additional short wears make matching order consequential. The
        # second control passes primary wear but fails after trimming a day.
        t = ticks[:500] if i % 11 == 0 else ticks
        if not comparison and i % 17 == 3 and i % 11 != 0:
            t = ticks[:1010]
        if i == 0:
            # Four-tick cycle gives zero hourly change and positive 15-minute change.
            slots = (t - t.min()).total_seconds().astype("int64") // 900
            values = 50 + 10 * (slots % 4)
        else:
            values = rng.choice([50, 100, 150, 200], size=len(t))
        if i == 1:
            # Median collapse would conceal this out-of-range duplicate.
            values[0] = 350
        rows.append(pd.DataFrame({"id": key, "time": t, "gl": values, "connection": 1}))
    if comparison:
        # An older, otherwise valid wear and a post-T0 record must never win.
        old = rows[2].iloc[1:120].copy()
        old["time"] = [t.to_pydatetime() - timedelta(days=25) for t in old.time]
        old["connection"] = 0
        future = old.iloc[:1].copy()
        future["time"] = [t.to_pydatetime() + timedelta(days=60) for t in future.time]
        future["gl"] = 350
        rows.extend([old, future])
    return pd.concat(rows, ignore_index=True)


def select_traces(raw, comparison):
    if comparison:
        raw = raw[raw.time < pd.Timestamp("2000-01-16", tz="UTC")]
        counts = (
            raw[raw.gl.between(40, 500)]
            .groupby(["id", "connection"])
            .agg(n=("gl", "size"), last=("time", "max"))
            .reset_index()
        )
        selected = (
            counts[counts.n >= 96]
            .sort_values(["id", "last", "connection"])
            .drop_duplicates("id", keep="last")
        )
        raw = raw.merge(selected[["id", "connection"]], validate="many_to_one")
    finite = raw[np.isfinite(raw.gl)]
    excluded = set(finite.loc[~finite.gl.between(40, 300), "id"])
    return finite[~finite.id.isin(excluded)], excluded


def grid(t, g, gap):
    """Elapsed seconds on a UTC quarter-hour grid. Never extrapolate."""
    tt = np.arange(np.ceil(t[0] / 900) * 900, np.floor(t[-1] / 900) * 900 + 1, 900)
    right = np.searchsorted(t, tt)
    left = np.maximum(right - 1, 0)
    ok = (t[right] == tt) | ((t[right] - t[left]) <= gap * 60)
    return tt, np.where(ok, np.interp(tt, t, g), np.nan)


def metrics(x):
    delta = np.diff(x)
    day = x[96:] - x[:-96]
    windows = np.lib.stride_tricks.sliding_window_view(x, 5)
    windows = windows[np.isfinite(windows).all(axis=1)]
    mean = np.nanmean(x)
    sd = np.nanstd(x, ddof=1)
    return {
        "mean": mean,
        "sd": sd,
        "cv": 100 * sd / mean,
        "mag15": np.nanmean(abs(delta)) * 4,
        "mag60": np.mean(abs(windows[:, -1] - windows[:, 0])),
        "sd_roc": np.nanstd(delta / 15, ddof=1),
        "modd": np.nanmean(abs(day)),
        "conga24": np.nanstd(day, ddof=1),
        "gvp": (np.nanmean(np.sqrt(225 + delta**2)) / 15 - 1) * 100,
    }


def process(raw, comparison):
    raw, excluded = select_traces(raw, comparison)
    rows = []
    grids = []
    for key, frame in raw.groupby("id"):
        clean = frame.groupby("time", as_index=False).gl.median().sort_values("time")
        if comparison:
            days = clean.time.dt.normalize()
            if days.nunique() > 2:
                clean = clean[(days > days.min()) & (days < days.max())]
        time = clean.time.dt.as_unit("ns").astype("int64").to_numpy() / 1e9
        glucose = clean.gl.to_numpy()
        for variant in ("primary",) if comparison else VARIANTS:
            ok = time >= time[0] + (86400 if variant == "after24h" else 0)
            t, x = grid(time[ok], glucose[ok], 15 if variant == "gap15" else 45)
            coverage = np.isfinite(x).mean()
            days = (t[-1] - t[0]) / 86400
            eligible = days >= 10 and coverage >= 0.7
            rows.append(
                {
                    "id": key,
                    "variant": variant,
                    "coverage": coverage,
                    "days": days,
                    "duplicates": int(frame.time.duplicated().sum()),
                    "eligible": eligible,
                    **metrics(x),
                }
            )
            if eligible:
                grids.append(
                    pd.DataFrame(
                        {
                            "id": key,
                            "variant": variant,
                            "time": pd.to_datetime(t, unit="s", utc=True).strftime(
                                "%Y-%m-%d %H:%M:%S"
                            ),
                            "gl": x,
                        }
                    )
                )
    return pd.DataFrame(rows), grids, excluded


def combine_r(py, r):
    keys = ["id", "variant"]
    keep = py[py.eligible]
    joined = keep.merge(r, on=keys, how="outer", validate="one_to_one", indicator=True)
    if (
        not joined._merge.eq("both").all()
        or not np.isfinite(joined[METRICS + list(ALTERNATE.values())]).all().all()
    ):
        raise ValueError("R outputs incomplete, non-finite or misaligned")
    for name in ("modd", "conga24"):
        np.testing.assert_allclose(
            joined[name], joined[ALTERNATE[name]], rtol=1e-9, atol=1e-9
        )
    # MAGE algorithms differ. Their agreement is measured rather than forced.
    return joined.drop(columns="_merge").rename(columns={"id": "participant_id"})


def calculate(primary, comparison, seed, folder, rscript, jobs):
    parts = []
    grids = []
    excluded = set()
    for is_b, ids, rng in zip(
        (False, True),
        (primary.participant_id.head(A_TRACES), comparison.participant_id),
        np.random.default_rng(seed).spawn(2),
    ):
        py, frames, bad = process(make_traces(ids, rng, is_b), is_b)
        short = py.loc[
            (~py.eligible) & py.variant.eq("primary") & (py.id == ids.iloc[0])
        ]
        if (
            bad != {ids.iloc[1]}
            or len(short) != 1
            or short.mag60.iat[0] != 0
            or short.mag15.iat[0] <= 0
        ):
            raise ValueError("Range, wear or clock control failed")
        if not py.duplicates.eq(1).all():
            raise ValueError("Duplicate handling failed")
        parts.append(py)
        grids.extend(frames)
        excluded.update(bad)
    py = pd.concat(parts, ignore_index=True)
    py.to_csv(folder / "grid_qc.csv", index=False)
    gridfile = folder / "grids.csv"
    rfile = folder / "r_metrics.csv"
    pd.concat(grids, ignore_index=True).to_csv(gridfile, index=False)
    print(
        f"Computing iglu and rGV for {len(grids)} eligible synthetic grids", flush=True
    )
    subprocess.run(
        [rscript, "--vanilla", str(R_SOURCE), str(gridfile), str(rfile), str(jobs)],
        check=True,
        timeout=3600,
    )
    m = combine_r(py, pd.read_csv(rfile))
    m.to_parquet(folder / "harmonized.parquet", index=False)
    return m, excluded
