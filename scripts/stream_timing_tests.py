#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-present William Schoenell <wschoenell@gmail.com>
# SPDX-License-Identifier: GPL-2.0-or-later
"""Software-only timing tests for QHY live mode (plan step 0A).

No external hardware: these establish whether a constant-latency DATE-OBS
model is even valid, before any PPS/LED rig is built.  Three questions:

- ratefit: does the sensor's frame clock run at the requested period, and is
  the rate stable enough to anchor a stream once and propagate by
  ``k x period``?  Fit arrival time vs frame index; report ppm vs the
  requested exposure and vs the SDK's own actual-exposure figure, residual
  jitter, and rate stability between the two halves of the run.
- stall: when the consumer falls behind, does the SDK buffer frames (arrival
  time then unrelated to integration time - a constant-latency model is
  DEAD and hardware timestamps become mandatory) or drop them (arrivals stay
  fresh - the model is viable)?
- firstframe: decompose begin-live -> first-frame arrival into
  ``c0 + a x period + b x rows`` - a software bound on the SDK pipeline
  depth (a ~ 2 means a two-frame-deep pipeline) and the fixed offset.

Timing sources: time.perf_counter() for all fits (monotonic), one
time.time() anchor per run (chrony-disciplined to a few us on the measurement host, so the
host clock is never the limiting term).

Run with the camera idle (chimera stopped), like the benchmark.  The camera
is restored to single-frame mode on exit.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from benchmark_acquisition_modes import (  # noqa: E402
    apply_geometry,
    build_geometries,
    close_camera,
    open_camera,
    phase_switch_to,
)

from chimera_qhy.instruments.qhy600sdk import StreamMode  # noqa: E402

# sensor floors (s) measured 2026-08-25 (benchmark, readout mode 1); used only
# to compute the effective period when texp is below the floor
FLOORS = {
    "full-1x1": 0.764,
    "full-2x2": 0.764,
    "win2000-1x1": 0.242,
    "win1000-1x1": 0.124,
    "win500-1x1": 0.065,
    "win250-1x1": 0.050,
}


def stream_arrivals(
    cam,
    geom,
    texp: float,
    n_frames: int,
    *,
    discard: int = 3,
    stall_after: int | None = None,
    stall_s: float = 0.0,
    poll_sleep: float = 0.0005,
):
    """Poll a live stream; return raw arrival data.

    poll_sleep must be > 0: a zero-sleep loop hammering GetQHYCCDLiveFrame
    starves the SDK's own data thread (mutex contention) and no frame ever
    completes — measured on a QHY600M 2026-08-26, the stream simply times out.
    0.5 ms keeps the quantisation well under the ~3-4 ms cost of the failed
    poll call itself.
    """
    sdk, h = cam.sdk, cam.handle
    apply_geometry(cam, geom, texp)
    buf = cam.buffer(sdk.mem_length(h))
    timeout_s = max(20.0, 6.0 * texp + 20.0)

    utc_start = time.time()
    t0 = time.perf_counter()
    sdk.begin_live(h)

    arrivals: list[float] = []
    polls: list[int] = []
    stall_done = False
    try:
        while len(arrivals) < n_frames:
            if (
                stall_after is not None
                and len(arrivals) == stall_after
                and not stall_done
            ):
                stall_done = True
                time.sleep(stall_s)
            k = 0
            deadline = time.perf_counter() + timeout_s
            while True:
                ok, w, hgt, bpp, ch = sdk.try_live_frame(h, buf)
                if ok:
                    break
                k += 1
                if time.perf_counter() > deadline:
                    raise TimeoutError(
                        f"{geom.label} texp={texp}: no frame in {timeout_s:.0f}s"
                    )
                time.sleep(poll_sleep)
            arrivals.append(time.perf_counter() - t0)
            polls.append(k)
    finally:
        sdk.stop_live(h)

    return {
        "geometry": geom.label,
        "sensor_rows": geom.sensor_rows,
        "texp_s": texp,
        "n": len(arrivals),
        "discard": discard,
        "utc_start": utc_start,
        "arrivals_s": arrivals,
        "polls": polls,
        "stall_after": stall_after,
        "stall_s": stall_s,
        "precise": sdk.precise_exposure_info(h),
    }


def analyze_rate(run: dict) -> dict:
    a = np.array(run["arrivals_s"][run["discard"] :])
    idx = np.arange(len(a), dtype=float)
    slope, icept = np.polyfit(idx, a, 1)
    res = a - (icept + slope * idx)
    n = len(a)
    half1 = np.polyfit(idx[: n // 2], a[: n // 2], 1)[0]
    half2 = np.polyfit(idx[n // 2 :], a[n // 2 :], 1)[0]

    texp = run["texp_s"]
    floor = FLOORS.get(run["geometry"], 0.0)
    floor_limited = slope > 1.2 * texp and texp < floor * 1.2
    actual_us = (run["precise"] or {}).get("actual_exposure_time")

    out = {
        "geometry": run["geometry"],
        "texp_s": texp,
        "n": n,
        "period_fit_s": float(slope),
        "floor_limited": bool(floor_limited),
        "residual_sd_ms": float(res.std() * 1e3),
        "residual_max_ms": float(np.abs(res).max() * 1e3),
        "lag1_autocorr": float(np.corrcoef(res[:-1], res[1:])[0, 1]),
        "halves_ppm_diff": float((half2 / half1 - 1) * 1e6),
    }
    if not floor_limited:
        out["ppm_vs_requested"] = float((slope / texp - 1) * 1e6)
        # error accumulated by anchoring once and propagating with nominal texp
        out["anchor_error_10min_ms"] = float((slope / texp - 1) * 600 * 1e3)
        if actual_us:
            out["ppm_vs_sdk_actual"] = float((slope / (actual_us / 1e6) - 1) * 1e6)
    return out


def analyze_stall(run: dict) -> dict:
    a = run["arrivals_s"]
    s = run["stall_after"]
    pre = np.diff(a[run["discard"] : s])
    resume = np.diff(a[s:])
    period = float(np.median(pre))
    burst = int(np.sum(resume[:8] < 0.5 * period)) if len(resume) else 0
    gap = float(a[s] - a[s - 1])
    return {
        "geometry": run["geometry"],
        "texp_s": run["texp_s"],
        "period_s": period,
        "stall_s": run["stall_s"],
        "gap_after_stall_s": gap,
        "frames_spanned_by_gap": float(gap / period),
        "resume_intervals_s": [float(x) for x in resume[:10]],
        "burst_frames": burst,
        "verdict": (
            "BUFFERED - burst on resume; arrival time is queue-dependent"
            if burst >= 2
            else "FRESH - frames dropped while stalled; arrivals stay current"
        ),
    }


def phase_ratefit(cam, geoms, quick: bool) -> dict:
    plan = [
        ("win1000-1x1", 0.2, 200),
        ("win1000-1x1", 0.05, 240),  # floor-paced: measures the sensor floor rate
    ]
    if not quick:
        plan += [("win1000-1x1", 1.0, 120), ("full-1x1", 1.0, 60)]
    runs = []
    errors = []
    for label, texp, n in plan:
        print(f"  ratefit {label} texp={texp} n={n}", file=sys.stderr)
        try:
            raw = stream_arrivals(cam, geoms[label], texp, n)
            runs.append({"raw": raw, "fit": analyze_rate(raw)})
        except Exception as exc:
            errors.append(f"{label} texp={texp}: {type(exc).__name__}: {exc}")
    return {"runs": runs, "errors": errors}


def phase_stall(cam, geoms) -> dict:
    plan = [
        ("win1000-1x1", 0.05, 20, 1.0, 32),  # floor-paced 0.124 s
        ("win1000-1x1", 0.2, 15, 1.0, 25),  # exposure-paced
    ]
    runs = []
    errors = []
    for label, texp, after, stall_s, n in plan:
        print(f"  stall {label} texp={texp} stall={stall_s}s", file=sys.stderr)
        try:
            raw = stream_arrivals(
                cam, geoms[label], texp, n, stall_after=after, stall_s=stall_s
            )
            runs.append({"raw": raw, "result": analyze_stall(raw)})
        except Exception as exc:
            errors.append(f"{label} texp={texp}: {type(exc).__name__}: {exc}")
    return {"runs": runs, "errors": errors}


def phase_firstframe(cam, geoms, quick: bool) -> dict:
    labels = ["win500-1x1", "win1000-1x1", "win2000-1x1", "full-1x1"]
    texps = [0.05, 0.2, 1.0]
    reps = 1 if quick else 2
    rows = []
    errors = []
    for rep in range(reps):
        for label in labels:
            for texp in texps:
                try:
                    raw = stream_arrivals(cam, geoms[label], texp, 1, discard=0)
                except Exception as exc:
                    errors.append(f"{label} texp={texp}: {type(exc).__name__}: {exc}")
                    continue
                rows.append(
                    {
                        "geometry": label,
                        "rows": geoms[label].sensor_rows,
                        "texp_s": texp,
                        "period_eff_s": max(texp, FLOORS[label]),
                        "first_s": raw["arrivals_s"][0],
                        "rep": rep,
                    }
                )
                print(
                    f"  firstframe {label} texp={texp}: {raw['arrivals_s'][0]:.3f}s",
                    file=sys.stderr,
                )
    if len(rows) < 4:
        return {"runs": rows, "errors": errors, "fit": None}
    # first ~ c0 + a*period_eff + b*rows
    mat = np.array([[1.0, r["period_eff_s"], r["rows"]] for r in rows])
    y = np.array([r["first_s"] for r in rows])
    coef, *_ = np.linalg.lstsq(mat, y, rcond=None)
    res = y - mat @ coef
    return {
        "runs": rows,
        "errors": errors,
        "fit": {
            "const_s": float(coef[0]),
            "per_period": float(coef[1]),
            "per_1000rows_s": float(coef[2] * 1000),
            "residual_sd_ms": float(res.std() * 1e3),
            "residual_max_ms": float(np.abs(res).max() * 1e3),
        },
    }


def report(results: dict) -> str:
    lines = []
    add = lines.append

    rf = results.get("ratefit")
    if rf:
        add("## Rate fit (anchor-and-propagate viability)")
        add("")
        add(
            "| geometry | texp (s) | n | period fit (s) | ppm vs req | "
            "ppm vs SDK actual | resid sd (ms) | lag-1 | halves ppm | "
            "10-min anchor err (ms) |"
        )
        add("|---|---|---|---|---|---|---|---|---|---|")
        for r in rf["runs"]:
            f = r["fit"]

            def fmt(key, spec="%.1f"):
                v = f.get(key)
                return "-" if v is None else spec % v

            tag = " (floor)" if f["floor_limited"] else ""
            add(
                f"| {f['geometry']}{tag} | {f['texp_s']:.2f} | {f['n']} | "
                f"{f['period_fit_s']:.6f} | {fmt('ppm_vs_requested')} | "
                f"{fmt('ppm_vs_sdk_actual')} | {f['residual_sd_ms']:.2f} | "
                f"{f['lag1_autocorr']:.2f} | {f['halves_ppm_diff']:.1f} | "
                f"{fmt('anchor_error_10min_ms')} |"
            )
        add("")

    st = results.get("stall")
    if st:
        add("## Stall test (buffered vs fresh)")
        add("")
        for r in st["runs"]:
            v = r["result"]
            add(
                f"- {v['geometry']} texp={v['texp_s']}: period {v['period_s']:.3f} s, "
                f"stalled {v['stall_s']:.1f} s (~{v['frames_spanned_by_gap']:.1f} "
                f"periods gap), resume intervals "
                f"{[round(x, 3) for x in v['resume_intervals_s'][:6]]}, "
                f"burst={v['burst_frames']}"
            )
            add(f"  -> **{v['verdict']}**")
        add("")

    ff = results.get("firstframe")
    if ff and ff.get("fit"):
        f = ff["fit"]
        add("## First-frame decomposition")
        add("")
        add(
            f"first_frame ~ {f['const_s'] * 1e3:.0f} ms + "
            f"{f['per_period']:.2f} x period + "
            f"{f['per_1000rows_s'] * 1e3:.0f} ms/1000rows "
            f"(resid sd {f['residual_sd_ms']:.0f} ms, "
            f"max {f['residual_max_ms']:.0f} ms)"
        )
        add("")
        add(
            "per_period ~ 2 means a two-frame-deep SDK pipeline; const_s bounds "
            "the fixed software offset a PPS/LED calibration must pin down."
        )

    all_errors = [
        e
        for key in ("ratefit", "stall", "firstframe")
        for e in (results.get(key) or {}).get("errors", [])
    ]
    if all_errors:
        add("")
        add("## Errors")
        for e in all_errors:
            add(f"- {e}")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sdk-library-path", default=None)
    p.add_argument("--readout-mode", type=int, default=1)
    p.add_argument("--gain", type=float, default=10.0)
    p.add_argument("--phases", default="ratefit,stall,firstframe")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--json", default=None)
    args = p.parse_args(argv)

    # open in single-frame and switch, exactly like the benchmark that worked;
    # a direct live-mode open timed out waiting for the first frame (2026-08-26)
    cam = open_camera(args, StreamMode.SINGLE_FRAME)
    phase_switch_to(cam, args, StreamMode.LIVE)
    geom_list, _ = build_geometries(cam, quick=False)
    geoms = {g.label: g for g in geom_list}

    results: dict = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
        "camera_id": cam.camera_id.decode(errors="replace"),
        "readout_mode": args.readout_mode,
        "gain": args.gain,
    }
    try:
        for name in [s.strip() for s in args.phases.split(",") if s.strip()]:
            print(f"--- phase {name}", file=sys.stderr)
            t0 = time.perf_counter()
            if name == "ratefit":
                results[name] = phase_ratefit(cam, geoms, args.quick)
            elif name == "stall":
                results[name] = phase_stall(cam, geoms)
            elif name == "firstframe":
                results[name] = phase_firstframe(cam, geoms, args.quick)
            else:
                print(f"unknown phase {name}", file=sys.stderr)
                continue
            results[name]["_elapsed_s"] = time.perf_counter() - t0
    finally:
        try:
            phase_switch_to(cam, args, StreamMode.SINGLE_FRAME)
        except Exception:
            import traceback

            traceback.print_exc()
        close_camera(cam)

    print(report(results))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(results, fh, indent=2, default=str)
        print(f"(full results: {args.json})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
