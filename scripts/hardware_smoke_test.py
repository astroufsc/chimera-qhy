#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-present William Schoenell <wschoenell@gmail.com>
# SPDX-License-Identifier: GPL-2.0-or-later
"""Hardware smoke test for stream acquisition through the real driver stack.

Runs the QHY600 instrument inside a real chimera Manager against the real
SDK (fake: False) with ``acquisition_mode: auto``, and interleaves
single-frame and stream requests of identical geometry and exposure —
S,L,S,L — so slow drift (thermal, ambient light through a closed dome)
cancels out of the comparison.  Mode selection is driven purely by request
shape: ``frames=1`` requests stay single, an ``frames=N`` request streams.

Checks, per the record in docs/live-mode.md:

- headers: ACQMODE routing, FRAMEIDX 0..N-1, NDROP, FRMPER ~ texp;
- timing through the FULL stack (headers + FITS write included):
  DATE-OBS start-to-start inside a stream ~ texp (zero dead time), against
  the measured ~1 s + texp of the single-frame path;
- data: mean level (the known flat ~-30 ADU stream pedestal) and pair read
  noise (expected ratio ~1) between the interleaved groups;
- lifecycle: every stream is followed by working single-frame exposures.

A final fast burst (texp below the sensor floor) deliberately outruns the
consumer to exercise the bounded queue and NDROP accounting; drops there
are reported, not failed.

Needs the camera to itself: stop any chimera instance first.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import time
from datetime import datetime

import numpy as np
from astropy.io import fits
from chimera.core.bus import Bus
from chimera.core.manager import Manager
from chimera.core.site import Site

from chimera_qhy.instruments.qhy600 import QHY600

CROP = 512


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def url_to_path(url: str) -> str:
    return url.split(",")[0].removeprefix("file://")


def load(path: str) -> tuple[np.ndarray, dict]:
    with fits.open(path) as hdul:
        return hdul[0].data.astype(np.float32), dict(hdul[0].header)


def center_crop(a: np.ndarray, size: int = CROP) -> np.ndarray:
    h, w = a.shape
    return a[(h - size) // 2 : (h + size) // 2, (w - size) // 2 : (w + size) // 2]


def pair_read_noise(a: np.ndarray, b: np.ndarray) -> float:
    d = b - a
    med = np.median(d)
    p16, p84 = np.percentile(d, [15.865, 84.135])
    s = max((p84 - p16) / 2.0, 1.0)
    core = d[np.abs(d - med) < 6.0 * s]
    return float(core.std() / np.sqrt(2.0))


def date_obs(h: dict) -> float:
    return datetime.fromisoformat(h["DATE-OBS"]).timestamp()


def analyze_group(paths: list[str]) -> dict:
    frames = [load(p) for p in paths]
    crops = [center_crop(a) for a, _ in frames]
    headers = [h for _, h in frames]
    starts = sorted(date_obs(h) for h in headers)
    deltas = [b - a for a, b in zip(starts, starts[1:])]
    rn = [pair_read_noise(a, b) for a, b in zip(crops, crops[1:])]
    return {
        "n": len(frames),
        "acqmode": [h.get("ACQMODE") for h in headers],
        "frameidx": [h.get("FRAMEIDX") for h in headers],
        "ndrop": [h.get("NDROP") for h in headers],
        "frmper": [h.get("FRMPER") for h in headers],
        "mean_adu": float(np.mean([c.mean() for c in crops])),
        "read_noise_adu": float(np.median(rn)) if rn else None,
        "ccd_temp": [h.get("CCD-TEMP") for h in headers],
        "start_deltas_s": [round(d, 3) for d in deltas],
        "dead_time_s": (
            round(float(np.median(deltas)) - float(headers[0]["EXPTIME"]), 3)
            if deltas
            else None
        ),
    }


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--texp", type=float, default=0.5)
    p.add_argument("--frames", type=int, default=6, help="frames per stream request")
    p.add_argument("--cycles", type=int, default=3)
    p.add_argument("--window", default="4301:5300,2712:3711")
    p.add_argument("--outdir", default="smoke_stream")
    p.add_argument("--json", default="qhy_hw_smoke.json")
    p.add_argument("--skip-burst", action="store_true")
    args = p.parse_args(argv)

    os.makedirs(args.outdir, exist_ok=True)
    outdir = os.path.abspath(args.outdir)

    bus = Bus(f"tcp://127.0.0.1:{_free_port()}")
    manager = Manager(bus=bus)
    threading.Thread(target=bus.run_forever, daemon=True).start()
    time.sleep(0.5)
    manager.add_class(
        Site,
        "site",
        {
            "name": "TEST",
            "latitude": "-22 32 04",
            "longitude": "-45 34 57",
            "altitude": "1864",
        },
        start=True,
    )
    cam = manager.add_class(
        QHY600,
        "qhy",
        {
            "fake": False,
            "acquisition_mode": "auto",
            "readout_mode_index": 1,
            "gain": 10.0,
        },
        start=True,
    )

    results: dict = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
        "texp": args.texp,
        "frames": args.frames,
        "cycles": args.cycles,
        "window": args.window,
        "cycles_data": [],
    }
    try:
        for cycle in range(args.cycles):
            print(f"--- cycle {cycle}: singles", file=sys.stderr)
            single_paths = []
            for i in range(args.frames):
                urls = cam.expose(
                    frames=1,
                    exptime=args.texp,
                    window=args.window,
                    filename=f"{outdir}/c{cycle}_single_{i}.fits",
                    wait_dome=False,
                )
                single_paths.append(url_to_path(urls[0]))

            print(f"--- cycle {cycle}: stream", file=sys.stderr)
            urls = cam.expose(
                frames=args.frames,
                exptime=args.texp,
                window=args.window,
                filename=f"{outdir}/c{cycle}_stream.fits",
                wait_dome=False,
            )
            stream_paths = [url_to_path(u) for u in urls]

            single = analyze_group(single_paths)
            stream = analyze_group(stream_paths)
            results["cycles_data"].append({"single": single, "stream": stream})
            print(
                f"  single mean {single['mean_adu']:.1f} RN "
                f"{single['read_noise_adu']:.2f} dead {single['dead_time_s']}s | "
                f"stream mean {stream['mean_adu']:.1f} RN "
                f"{stream['read_noise_adu']:.2f} dead {stream['dead_time_s']}s",
                file=sys.stderr,
            )

        if not args.skip_burst:
            print("--- fast burst (queue/NDROP stress)", file=sys.stderr)
            urls = cam.expose(
                frames=12,
                exptime=0.05,
                window=args.window,
                filename=f"{outdir}/burst.fits",
                wait_dome=False,
            )
            results["burst"] = analyze_group([url_to_path(u) for u in urls])
            # the camera must still take a plain single frame afterwards
            urls = cam.expose(
                frames=1,
                exptime=args.texp,
                window=args.window,
                filename=f"{outdir}/after_burst.fits",
                wait_dome=False,
            )
            results["after_burst_acqmode"] = load(url_to_path(urls[0]))[1].get(
                "ACQMODE"
            )
    finally:
        manager.shutdown()
        bus.shutdown()

    singles = [c["single"] for c in results["cycles_data"]]
    streams = [c["stream"] for c in results["cycles_data"]]
    summary = {
        "single_mean_adu": float(np.mean([g["mean_adu"] for g in singles])),
        "stream_mean_adu": float(np.mean([g["mean_adu"] for g in streams])),
        "single_rn_adu": float(np.median([g["read_noise_adu"] for g in singles])),
        "stream_rn_adu": float(np.median([g["read_noise_adu"] for g in streams])),
        "single_dead_s": float(np.median([g["dead_time_s"] for g in singles])),
        "stream_dead_s": float(np.median([g["dead_time_s"] for g in streams])),
        "modes_ok": all(g["acqmode"] == ["SINGLE"] * g["n"] for g in singles)
        and all(g["acqmode"] == ["STREAM"] * g["n"] for g in streams),
        "frameidx_ok": all(g["frameidx"] == list(range(g["n"])) for g in streams),
        "ndrop_total": sum(g["ndrop"][-1] or 0 for g in streams),
    }
    summary["delta_adu"] = summary["stream_mean_adu"] - summary["single_mean_adu"]
    summary["rn_ratio"] = summary["stream_rn_adu"] / summary["single_rn_adu"]
    results["summary"] = summary

    print("\n## Summary (interleaved, per-cycle medians)")
    print(
        f"- modes routed correctly: {summary['modes_ok']}, "
        f"frame indices ok: {summary['frameidx_ok']}, "
        f"stream drops: {summary['ndrop_total']}"
    )
    print(
        f"- mean: single {summary['single_mean_adu']:.1f} ADU, "
        f"stream {summary['stream_mean_adu']:.1f} ADU "
        f"(delta {summary['delta_adu']:+.1f})"
    )
    print(
        f"- read noise: single {summary['single_rn_adu']:.2f} ADU, "
        f"stream {summary['stream_rn_adu']:.2f} ADU "
        f"(ratio {summary['rn_ratio']:.3f})"
    )
    print(
        f"- dead time through full stack: single {summary['single_dead_s']:.2f} s, "
        f"stream {summary['stream_dead_s']:.2f} s"
    )
    if "burst" in results:
        b = results["burst"]
        print(
            f"- burst: {b['n']} frames, start deltas {b['start_deltas_s']}, "
            f"NDROP {b['ndrop'][-1]}, camera single-frame after: "
            f"{results.get('after_burst_acqmode')}"
        )

    with open(args.json, "w") as fh:
        json.dump(results, fh, indent=2, default=str)
    print(f"(full results: {args.json})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
