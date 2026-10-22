#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-present William Schoenell <wschoenell@gmail.com>
# SPDX-License-Identifier: GPL-2.0-or-later
"""Long-exposure behaviour of QHY live mode — decides the stream-always design.

A proposed simplification runs the camera in stream mode for EVERYTHING,
chosen at startup: a single 600 s exposure would open the stream, grab one
frame, stop.  Whether that is viable hinges on two things the short-exposure
tests could not answer:

- firstlong: first-frame latency vs texp at 2-60 s.  The <=1 s fit said
  first ~ 0.47 + 2.6 x period; if the 2.6x holds at long texp, a 600 s frame
  costs ~26 min and stream-always is dead for long exposures.  If the SDK's
  long-exposure path delivers the FIRST integration (first ~ texp + const),
  stream-always works.
- transition: what a mid-stream exposure change costs at long texp
  (10 s -> 2 s and 2 s -> 10 s).  At 0.1->0.5 s it cost one ~1 s transitional
  frame; if that scales with the OLD period, block boundaries pay one stale
  long frame and a stop/restart is cheaper.

Camera must be idle (chimera stopped); single-frame mode restored on exit.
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

from chimera_qhy.instruments.qhy600sdk import ControlId, StreamMode  # noqa: E402

POLL_SLEEP = 0.0005  # zero-sleep polling deadlocks the SDK (2026-08-26)


def wait_frame(cam, buf, timeout_s: float) -> float:
    """Poll until one live frame lands; return the perf_counter of arrival."""
    sdk, h = cam.sdk, cam.handle
    deadline = time.perf_counter() + timeout_s
    while True:
        ok, w, hgt, bpp, ch = sdk.try_live_frame(h, buf)
        if ok:
            return time.perf_counter()
        if time.perf_counter() > deadline:
            raise TimeoutError(f"no live frame in {timeout_s:.0f}s")
        time.sleep(POLL_SLEEP)


def phase_firstlong(cam, args, geom, texps) -> dict:
    """First-frame latency per texp, fresh stream each time."""
    sdk, h = cam.sdk, cam.handle
    runs = []
    for texp in texps:
        apply_geometry(cam, geom, texp)
        buf = cam.buffer(sdk.mem_length(h))
        # worst case is ~2.6 x texp + margin
        timeout_s = 3.5 * texp + 30.0
        t0 = time.perf_counter()
        sdk.begin_live(h)
        try:
            first = wait_frame(cam, buf, timeout_s) - t0
        finally:
            sdk.stop_live(h)
        ratio = first / texp
        runs.append({"texp_s": texp, "first_s": first, "ratio": ratio})
        print(
            f"  firstlong texp={texp:>5.1f}s -> first={first:7.2f}s "
            f"(={ratio:.2f} x texp)",
            file=sys.stderr,
        )
    return {"geometry": geom.label, "runs": runs}


def phase_transition(cam, args, geom, t_a: float, t_b: float, n_after: int) -> dict:
    """Stream at t_a, grab 2 frames, switch exposure to t_b in-stream,
    record the next n_after arrival intervals."""
    sdk, h = cam.sdk, cam.handle
    apply_geometry(cam, geom, t_a)
    buf = cam.buffer(sdk.mem_length(h))
    timeout_s = 3.5 * max(t_a, t_b) + 30.0

    arrivals = []
    sdk.begin_live(h)
    try:
        t0 = time.perf_counter()
        for _ in range(2):
            arrivals.append(wait_frame(cam, buf, timeout_s) - t0)
        t_change = time.perf_counter() - t0
        sdk.set_parameter(h, ControlId.EXPOSURE_US, t_b * 1e6)
        for _ in range(n_after):
            arrivals.append(wait_frame(cam, buf, timeout_s) - t0)
    finally:
        sdk.stop_live(h)

    intervals = [b - a for a, b in zip(arrivals, arrivals[1:])]
    post = intervals[1:]  # intervals after the change
    settle = None
    for i, iv in enumerate(post):
        if abs(iv - t_b) < 0.25 * t_b:
            settle = i
            break
    out = {
        "from_s": t_a,
        "to_s": t_b,
        "change_at_s": t_change,
        "arrivals_s": arrivals,
        "intervals_s": intervals,
        "transition_cost_s": (post[0] if post else None),
        "frames_to_new_period": settle,
    }
    print(
        f"  transition {t_a}->{t_b}s: intervals {[round(x, 2) for x in intervals]}",
        file=sys.stderr,
    )
    return out


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sdk-library-path", default=None)
    p.add_argument("--readout-mode", type=int, default=1)
    p.add_argument("--gain", type=float, default=10.0)
    p.add_argument("--texps", default="2,5,10,30,60")
    p.add_argument("--json", default="qhy_longexp.json")
    args = p.parse_args(argv)
    texps = [float(x) for x in args.texps.split(",") if x]

    cam = open_camera(args, StreamMode.SINGLE_FRAME)
    phase_switch_to(cam, args, StreamMode.LIVE)
    geom_list, _ = build_geometries(cam, quick=False)
    geom = {g.label: g for g in geom_list}["win1000-1x1"]

    results: dict = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
        "camera_id": cam.camera_id.decode(errors="replace"),
    }
    try:
        print("--- firstlong", file=sys.stderr)
        results["firstlong"] = phase_firstlong(cam, args, geom, texps)

        print("--- transition", file=sys.stderr)
        results["transitions"] = [
            phase_transition(cam, args, geom, 10.0, 2.0, 4),
            phase_transition(cam, args, geom, 2.0, 10.0, 3),
        ]
    finally:
        try:
            phase_switch_to(cam, args, StreamMode.SINGLE_FRAME)
        except Exception:
            import traceback

            traceback.print_exc()
        close_camera(cam)

    # summary: is first ~ a*texp + c with a near 1 or near 2.6?
    runs = results["firstlong"]["runs"]
    if len(runs) >= 3:
        x = np.array([r["texp_s"] for r in runs])
        y = np.array([r["first_s"] for r in runs])
        a, c = np.polyfit(x, y, 1)
        results["firstlong"]["fit"] = {"slope": float(a), "const_s": float(c)}
        print(f"\nfirst_frame ~ {a:.2f} x texp + {c:.2f} s")
        verdict = (
            "STREAM-ALWAYS OK: first frame is the first integration"
            if a < 1.5
            else "STREAM-ALWAYS COSTLY: pipeline discards scale with texp"
        )
        print(verdict)
        results["verdict"] = verdict

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(results, fh, indent=2, default=str)
        print(f"(full results: {args.json})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
