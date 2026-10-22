#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-present William Schoenell <wschoenell@gmail.com>
# SPDX-License-Identifier: GPL-2.0-or-later
"""Are live-mode frames the same data as single-frame frames?

The benchmark's quality phase found live ~30 ADU below single-frame at
identical settings.  One frame pair cannot say whether that is a bias-offset
shift, a gain change, different noise, different fixed-pattern structure, or
a thermal effect.  This script answers each separately:

- offset: mean level, single vs live, at several exposure times, modes
  INTERLEAVED (S,L,S,L...) so slow thermal drift cancels.  A texp-independent
  delta is a bias shift; a delta growing with texp is dark-signal/thermal.
- noise: read noise in ADU from adjacent same-mode frame pairs
  (sigma_diff / sqrt(2), percentile-robust).  Same gain register + same noise
  => same e-/ADU gain to first order; a gain change would scale both.
- gain sensitivity: repeat the bias comparison at a second gain setting - if
  the live-single delta scales with gain the difference is upstream of the
  amplifier, if not it is a downstream digital offset.
- pattern: per-config mean frames (center + corner crops saved to .npz) to
  compare fixed-pattern and amp-glow structure between modes.
- heating: CCD temperature and cooler PWM logged at every frame, plus a
  sustained-load phase (minutes of continuous streaming vs single-frame
  cycling at the same setpoint).  Extra readout heat shows up as higher PWM
  at the same temperature, or a lost setpoint at PWM saturation.

Not answered here: absolute e-/ADU gain (needs light - photon transfer with
the dome flat lamp once chimera is back up).  Frames are taken with the dome
closed; they are darks for *comparison between modes*, not calibration darks.

Camera must be idle (chimera stopped).  Cooler is set to a reachable
setpoint for stability and left ON at that setpoint on exit; single-frame
mode is restored.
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

CURTEMP = 14
CURPWM = 15
POLL_SLEEP = 0.0005  # zero-sleep polling deadlocks the SDK (2026-08-26)
BIAS_TEXP = 0.001


def telemetry(cam) -> dict:
    return {
        "temp_c": cam.sdk.get_param_raw(cam.handle, CURTEMP),
        "pwm": cam.sdk.get_param_raw(cam.handle, CURPWM),
        "t": time.time(),
    }


def crop(arr: np.ndarray, size: int, origin: str = "center") -> np.ndarray:
    h, w = arr.shape
    if origin == "corner":
        return arr[: min(size, h), : min(size, w)].astype(np.float32)
    y0 = max(0, (h - size) // 2)
    x0 = max(0, (w - size) // 2)
    return arr[y0 : y0 + size, x0 : x0 + size].astype(np.float32)


def robust_std(a: np.ndarray) -> float:
    p16, p84 = np.percentile(a, [15.865, 84.135])
    return float((p84 - p16) / 2.0)


def frame_summary(arr: np.ndarray) -> dict:
    c = crop(arr, 512)
    return {
        "mean": float(c.mean()),
        "median": float(np.median(c)),
        "std_robust": robust_std(c),
        "min": int(arr.min()),
        "p01": float(np.percentile(c, 1)),
        "p99": float(np.percentile(c, 99)),
        "zero_frac": float((c == 0).mean()),
    }


def grab_single(cam, geom, texp: float, n: int) -> list[tuple[np.ndarray, dict]]:
    """n single-frame exposures; parameters sent once (sticky)."""
    sdk, h = cam.sdk, cam.handle
    apply_geometry(cam, geom, texp)
    buf = cam.buffer(sdk.mem_length(h))
    out = []
    for _ in range(n):
        t0 = time.perf_counter()
        sdk.start_single_frame_exposure(h)
        remaining = texp - (time.perf_counter() - t0)
        if remaining > 0:
            time.sleep(remaining)
        w, hgt, bpp, ch = sdk.read_single_frame_into(h, buf)
        dtype = np.uint16 if bpp == 16 else np.uint8
        arr = np.frombuffer(buf, dtype=dtype, count=w * hgt).reshape((hgt, w)).copy()
        out.append((arr, telemetry(cam)))
    return out


def grab_live(cam, geom, texp: float, n: int, discard: int = 2):
    sdk, h = cam.sdk, cam.handle
    apply_geometry(cam, geom, texp)
    buf = cam.buffer(sdk.mem_length(h))
    timeout_s = max(20.0, 6.0 * texp + 20.0)
    sdk.begin_live(h)
    out = []
    try:
        for i in range(n + discard):
            deadline = time.perf_counter() + timeout_s
            while True:
                ok, w, hgt, bpp, ch = sdk.try_live_frame(h, buf)
                if ok:
                    break
                if time.perf_counter() > deadline:
                    raise TimeoutError(f"live {geom.label} texp={texp}")
                time.sleep(POLL_SLEEP)
            if i >= discard:
                dtype = np.uint16 if bpp == 16 else np.uint8
                arr = (
                    np.frombuffer(buf, dtype=dtype, count=w * hgt)
                    .reshape((hgt, w))
                    .copy()
                )
                out.append((arr, telemetry(cam)))
    finally:
        sdk.stop_live(h)
    return out


def pair_read_noise(a: np.ndarray, b: np.ndarray) -> float:
    """sigma-clipped std of a frame difference / sqrt(2).

    Plain std, not percentiles: on integer ADU data the percentile spread
    snaps to n/sqrt(2) steps (run 1 reported exactly 6/sqrt(2)=4.24
    everywhere), which hides sub-step differences between modes.
    """
    d = b - a
    med = np.median(d)
    s = max(robust_std(d), 1.0)
    core = d[np.abs(d - med) < 6.0 * s]
    return float(core.std() / np.sqrt(2.0))


def analyze_run(frames: list[tuple[np.ndarray, dict]]) -> dict:
    stats = [frame_summary(a) for a, _ in frames]
    temps = [t["temp_c"] for _, t in frames]
    pwms = [t["pwm"] for _, t in frames]
    crops = [crop(a, 512) for a, _ in frames]
    diffs = [pair_read_noise(a, b) for a, b in zip(crops, crops[1:])]
    mean_frame = np.mean(crops, axis=0)
    corner = np.mean([crop(a, 256, "corner") for a, _ in frames], axis=0)
    return {
        "n": len(frames),
        "mean_adu": float(np.mean([s["mean"] for s in stats])),
        "mean_sd_between_frames": float(np.std([s["mean"] for s in stats])),
        "read_noise_adu": float(np.median(diffs)) if diffs else None,
        "min": int(min(s["min"] for s in stats)),
        "zero_frac": float(np.mean([s["zero_frac"] for s in stats])),
        "temp_c": float(np.mean(temps)),
        "pwm": float(np.mean(pwms)),
        "glow_corner_minus_center": float(corner.mean() - mean_frame.mean()),
        "_mean_frame": mean_frame,
        "_corner_frame": corner,
    }


def stabilize_cooler(cam, setpoint: float, timeout_s: float = 300.0) -> dict:
    sdk, h = cam.sdk, cam.handle
    sdk.set_parameter(h, ControlId.COOLER, setpoint)
    t0 = time.time()
    good = 0
    history = []
    while time.time() - t0 < timeout_s:
        tel = telemetry(cam)
        history.append(tel)
        good = good + 1 if abs(tel["temp_c"] - setpoint) < 1.0 else 0
        if good >= 3:
            break
        # keep the SDK cooler loop serviced while waiting
        time.sleep(5.0)
        sdk.set_parameter(h, ControlId.COOLER, setpoint)
    return {
        "setpoint": setpoint,
        "reached": good >= 3,
        "final_temp": history[-1]["temp_c"] if history else None,
        "final_pwm": history[-1]["pwm"] if history else None,
        "waited_s": time.time() - t0,
    }


def phase_interleave(cam, args, geoms, plan, cycles: int) -> dict:
    """Alternate single/live runs so thermal drift cancels in the deltas."""
    results: dict = {"cycles": []}
    for cyc in range(cycles):
        entry = {}
        for mode in ("single", "live"):
            phase_switch_to(
                cam,
                args,
                StreamMode.SINGLE_FRAME if mode == "single" else StreamMode.LIVE,
            )
            for label, texp, n in plan:
                print(
                    f"  cycle {cyc} {mode} {label} texp={texp} n={n}",
                    file=sys.stderr,
                )
                frames = (grab_single if mode == "single" else grab_live)(
                    cam, geoms[label], texp, n
                )
                entry[f"{mode}:{label}:{texp}"] = analyze_run(frames)
        results["cycles"].append(entry)
    return results


def phase_sustained(cam, args, geoms, duration_s: float) -> dict:
    """Equal-length live stream vs single-frame cycling; PWM tells the heat."""
    out = {}
    geom = geoms["full-1x1"]

    phase_switch_to(cam, args, StreamMode.LIVE)
    print(f"  sustained live full-frame {duration_s:.0f}s", file=sys.stderr)
    sdk, h = cam.sdk, cam.handle
    apply_geometry(cam, geom, 0.2)  # floor-paced: maximum readout duty
    buf = cam.buffer(sdk.mem_length(h))
    tel = []
    sdk.begin_live(h)
    try:
        t0 = time.time()
        last = 0.0
        while time.time() - t0 < duration_s:
            ok, *_ = sdk.try_live_frame(h, buf)
            if not ok:
                time.sleep(POLL_SLEEP)
            if time.time() - last > 2.0:
                tel.append(telemetry(cam))
                last = time.time()
    finally:
        sdk.stop_live(h)
    out["live"] = tel

    phase_switch_to(cam, args, StreamMode.SINGLE_FRAME)
    print(f"  sustained single full-frame {duration_s:.0f}s", file=sys.stderr)
    apply_geometry(cam, geom, 1.0)
    tel = []
    t0 = time.time()
    last = 0.0
    while time.time() - t0 < duration_s:
        sdk.start_single_frame_exposure(h)
        time.sleep(1.0)
        sdk.read_single_frame_into(h, buf)
        if time.time() - last > 2.0:
            tel.append(telemetry(cam))
            last = time.time()
    out["single"] = tel

    def tail_stats(rows):
        cut = [r for r in rows if r["t"] - rows[0]["t"] > duration_s / 2]
        return {
            "temp_c": float(np.mean([r["temp_c"] for r in cut])),
            "temp_max": float(max(r["temp_c"] for r in cut)),
            "pwm": float(np.mean([r["pwm"] for r in cut])),
            "pwm_max": float(max(r["pwm"] for r in cut)),
        }

    out["live_tail"] = tail_stats(out["live"])
    out["single_tail"] = tail_stats(out["single"])
    return out


def summarize_interleave(inter: dict) -> list[dict]:
    """Average each config over cycles; pair single vs live."""
    keys = sorted({k for c in inter["cycles"] for k in c})
    avg = {}
    for k in keys:
        rows = [c[k] for c in inter["cycles"] if k in c]
        avg[k] = {
            f: float(np.mean([r[f] for r in rows if r[f] is not None]))
            for f in (
                "mean_adu",
                "read_noise_adu",
                "temp_c",
                "pwm",
                "glow_corner_minus_center",
                "zero_frac",
            )
            if any(r.get(f) is not None for r in rows)
        }
        avg[k]["n_cycles"] = len(rows)
    pairs = []
    for k in keys:
        if not k.startswith("single:"):
            continue
        lk = "live:" + k.split(":", 1)[1]
        if lk not in avg:
            continue
        s, li = avg[k], avg[lk]
        _, label, texp = k.split(":")
        pairs.append(
            {
                "config": f"{label} texp={texp}",
                "single_mean": s["mean_adu"],
                "live_mean": li["mean_adu"],
                "delta_mean": li["mean_adu"] - s["mean_adu"],
                "single_rn": s.get("read_noise_adu"),
                "live_rn": li.get("read_noise_adu"),
                "rn_ratio": (
                    li["read_noise_adu"] / s["read_noise_adu"]
                    if s.get("read_noise_adu")
                    else None
                ),
                "delta_glow": li["glow_corner_minus_center"]
                - s["glow_corner_minus_center"],
                "delta_temp": li["temp_c"] - s["temp_c"],
                "delta_pwm": li["pwm"] - s["pwm"],
            }
        )
    return pairs


def report(results: dict) -> str:
    lines = []
    add = lines.append
    stab = results.get("stabilize")
    if stab:
        add(
            f"Cooler: setpoint {stab['setpoint']} C, reached={stab['reached']}, "
            f"final {stab['final_temp']:.1f} C at PWM {stab['final_pwm']:.0f} "
            f"after {stab['waited_s']:.0f}s"
        )
        add("")
    for key, title in (
        ("main_pairs", "Single vs live, interleaved (drift-cancelled)"),
        ("gain_pairs", "Gain sensitivity of the offset"),
    ):
        pairs = results.get(key)
        if not pairs:
            continue
        add(f"## {title}")
        add("")
        add(
            "| config | single mean | live mean | delta (ADU) | RN single | "
            "RN live | RN ratio | delta glow | delta PWM |"
        )
        add("|---|---|---|---|---|---|---|---|---|")
        for p in pairs:
            rn_s = "-" if p["single_rn"] is None else f"{p['single_rn']:.2f}"
            rn_l = "-" if p["live_rn"] is None else f"{p['live_rn']:.2f}"
            rr = "-" if p["rn_ratio"] is None else f"{p['rn_ratio']:.3f}"
            add(
                f"| {p['config']} | {p['single_mean']:.1f} | {p['live_mean']:.1f} | "
                f"{p['delta_mean']:+.1f} | {rn_s} | {rn_l} | {rr} | "
                f"{p['delta_glow']:+.2f} | {p['delta_pwm']:+.0f} |"
            )
        add("")
    sus = results.get("sustained")
    if sus:
        add("## Sustained load (heating)")
        add("")
        for mode in ("single", "live"):
            t = sus[f"{mode}_tail"]
            add(
                f"- {mode}: temp {t['temp_c']:.1f} C (max {t['temp_max']:.1f}), "
                f"PWM {t['pwm']:.0f}/255 (max {t['pwm_max']:.0f})"
            )
        d = sus["live_tail"]["pwm"] - sus["single_tail"]["pwm"]
        add(f"- live - single PWM: {d:+.0f}/255 at the same setpoint")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sdk-library-path", default=None)
    p.add_argument("--readout-mode", type=int, default=1)
    p.add_argument("--gain", type=float, default=10.0)
    p.add_argument("--gain-alt", type=float, default=60.0)
    p.add_argument("--setpoint", type=float, default=-20.0)
    p.add_argument("--cycles", type=int, default=3)
    p.add_argument("--frames", type=int, default=8)
    p.add_argument("--sustain", type=float, default=150.0)
    p.add_argument(
        "--phases",
        default="stabilize,interleave,longdark,gain,sustained",
        help="comma-separated subset to run",
    )
    p.add_argument("--json", default="qhy_mode_quality.json")
    p.add_argument("--npz", default="qhy_mode_quality_frames.npz")
    args = p.parse_args(argv)
    phases = {s.strip() for s in args.phases.split(",") if s.strip()}

    cam = open_camera(args, StreamMode.SINGLE_FRAME)
    geom_list, _ = build_geometries(cam, quick=False)
    geoms = {g.label: g for g in geom_list}

    results: dict = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
        "camera_id": cam.camera_id.decode(errors="replace"),
        "gain": args.gain,
        "setpoint": args.setpoint,
    }
    mean_frames: dict[str, np.ndarray] = {}

    def stash_and_strip(cycles: list[dict], keep_last: bool = True) -> None:
        if keep_last and cycles:
            for k, v in cycles[-1].items():
                mean_frames[f"{k}:center"] = v["_mean_frame"]
                mean_frames[f"{k}:corner"] = v["_corner_frame"]
        for c in cycles:
            for v in c.values():
                v.pop("_mean_frame", None)
                v.pop("_corner_frame", None)

    try:
        if "stabilize" in phases:
            print("--- stabilize cooler", file=sys.stderr)
            results["stabilize"] = stabilize_cooler(cam, args.setpoint)

        n = args.frames
        inter = {"cycles": []}
        if "interleave" in phases:
            print("--- interleaved quality", file=sys.stderr)
            plan = [
                ("win1000-1x1", BIAS_TEXP, n),
                ("win1000-1x1", 1.0, n),
                ("full-1x1", 1.0, max(4, n // 2)),
            ]
            inter = phase_interleave(cam, args, geoms, plan, args.cycles)
            stash_and_strip(inter["cycles"])

        if "longdark" in phases:
            print("--- long-exposure delta", file=sys.stderr)
            long_inter = phase_interleave(
                cam, args, geoms, [("win1000-1x1", 15.0, 3)], 1
            )
            stash_and_strip(long_inter["cycles"])
            inter["cycles"] += long_inter["cycles"]

        if inter["cycles"]:
            results["interleave"] = inter
            results["main_pairs"] = summarize_interleave(inter)

        if "gain" in phases:
            print("--- gain sensitivity", file=sys.stderr)
            cam.gain = args.gain_alt
            gain_inter = phase_interleave(
                cam, args, geoms, [("win1000-1x1", BIAS_TEXP, max(4, n // 2))], 1
            )
            stash_and_strip(gain_inter["cycles"], keep_last=False)
            results["gain_alt"] = args.gain_alt
            results["gain_pairs"] = summarize_interleave(gain_inter)
            cam.gain = args.gain

        if "sustained" in phases:
            print("--- sustained load", file=sys.stderr)
            results["sustained"] = phase_sustained(cam, args, geoms, args.sustain)
    finally:
        try:
            phase_switch_to(cam, args, StreamMode.SINGLE_FRAME)
            # leave the cooler holding the test setpoint; chimera re-applies
            # its own on restart
            cam.sdk.set_parameter(cam.handle, ControlId.COOLER, args.setpoint)
        except Exception:
            import traceback

            traceback.print_exc()
        close_camera(cam)

    print(report(results))
    if args.npz and mean_frames:
        np.savez_compressed(args.npz, **mean_frames)
        print(f"(mean frames: {args.npz})", file=sys.stderr)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(results, fh, indent=2, default=str)
        print(f"(full results: {args.json})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
