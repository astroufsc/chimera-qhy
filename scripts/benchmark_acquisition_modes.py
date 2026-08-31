#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2025-present William Schoenell <wschoenell@gmail.com>
# SPDX-License-Identifier: GPL-2.0-or-later
"""Measure what a live (video) acquisition mode would actually buy this driver.

The plugin acquires one frame at a time: ExpQHYCCDSingleFrame ->
GetQHYCCDSingleFrame.  That path costs a fixed ~1 s of SDK/USB overhead per
frame on top of the pixel transfer, which caps the frame-to-frame cadence far
above the sensor's own limit.  The SDK also exposes a continuous path
(BeginQHYCCDLive / GetQHYCCDLiveFrame / StopQHYCCDLive) where readout overlaps
the next integration.

This script measures both on real hardware, side by side, and prints the
numbers needed to decide whether a live-mode backend is worth its complexity:
cadence, jitter, dropped frames, mode-switch cost, timing provenance, and
whether live frames are photometrically the same data.

It talks to libqhyccd directly, so **nothing else may hold the camera** — stop
the chimera instance (or any capture program) first.  The camera is left back
in single-frame mode on exit, including on error.

Usage:

    ./benchmark_acquisition_modes.py --readout-mode 1 --gain 10 \\
        --json /tmp/qhy_modes.json

    ./benchmark_acquisition_modes.py --quick --phases info,live
"""

from __future__ import annotations

import argparse
import ctypes
import json
import statistics
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np

from chimera_qhy.instruments.qhy600sdk import ControlId, QhyCcdSdk, StreamMode


# CONTROL_ID values the plugin does not use yet (qhyccdstruct.h).  Kept out of
# the plugin's ControlId enum so this script needs no library change to run.
class ExtraControl(IntEnum):
    OFFSET = 7
    SPEED = 9
    TRANSFERBIT = 10
    USBTRAFFIC = 12
    DDR = 48
    DDR_BUFFER_CAPACITY = 51
    DDR_BUFFER_READ_THRESHOLD = 52
    CAM_SINGLEFRAMEMODE = 57
    CAM_LIVEVIDEOMODE = 58


QHYCCD_SUCCESS = 0


class BenchSdk(QhyCcdSdk):
    """QhyCcdSdk plus the live-mode and timing entry points it omits."""

    def __init__(self, library_path: str | None = None):
        super().__init__(library_path)
        self._configure_extra_signatures()

    def _configure_extra_signatures(self) -> None:
        self._lib.GetQHYCCDMemLength.restype = ctypes.c_uint32
        self._lib.GetQHYCCDMemLength.argtypes = [ctypes.c_void_p]

        self._lib.BeginQHYCCDLive.restype = ctypes.c_uint32
        self._lib.BeginQHYCCDLive.argtypes = [ctypes.c_void_p]

        self._lib.StopQHYCCDLive.restype = ctypes.c_uint32
        self._lib.StopQHYCCDLive.argtypes = [ctypes.c_void_p]

        self._lib.GetQHYCCDLiveFrame.restype = ctypes.c_uint32
        self._lib.GetQHYCCDLiveFrame.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint8),
        ]

        self._lib.GetQHYCCDPreciseExposureInfo.restype = ctypes.c_uint32
        self._lib.GetQHYCCDPreciseExposureInfo.argtypes = (
            [ctypes.c_void_p]
            + [ctypes.POINTER(ctypes.c_uint32)] * 6
            + [ctypes.POINTER(ctypes.c_uint8)]
        )

        # note: the header declares the offset as double* despite the docstring
        self._lib.GetQHYCCDRollingShutterEndOffset.restype = ctypes.c_uint32
        self._lib.GetQHYCCDRollingShutterEndOffset.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_double),
        ]

        self._lib.SetQHYCCDSingleFrameTimeOut.restype = ctypes.c_uint32
        self._lib.SetQHYCCDSingleFrameTimeOut.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]

    # -- raw parameter access, bypassing the plugin's ControlId whitelist ----

    def set_param_raw(self, handle: int, control_id: int, value: float) -> int:
        return int(
            self._lib.SetQHYCCDParam(
                self._as_handle(handle), int(control_id), ctypes.c_double(float(value))
            )
        )

    def get_param_raw(self, handle: int, control_id: int) -> float:
        return float(self._lib.GetQHYCCDParam(self._as_handle(handle), int(control_id)))

    def control_available(self, handle: int, control_id: int) -> bool:
        return (
            int(
                self._lib.IsQHYCCDControlAvailable(
                    self._as_handle(handle), int(control_id)
                )
            )
            == QHYCCD_SUCCESS
        )

    def param_limits(self, handle: int, control_id: int) -> tuple[float, float, float]:
        lo = ctypes.c_double()
        hi = ctypes.c_double()
        step = ctypes.c_double()
        self._lib.GetQHYCCDParamMinMaxStep.restype = ctypes.c_uint32
        self._lib.GetQHYCCDParamMinMaxStep.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        rc = self._lib.GetQHYCCDParamMinMaxStep(
            self._as_handle(handle),
            int(control_id),
            ctypes.byref(lo),
            ctypes.byref(hi),
            ctypes.byref(step),
        )
        if int(rc) != QHYCCD_SUCCESS:
            raise RuntimeError(f"GetQHYCCDParamMinMaxStep failed: {rc}")
        return lo.value, hi.value, step.value

    # -- live mode ----------------------------------------------------------

    def mem_length(self, handle: int) -> int:
        return int(self._lib.GetQHYCCDMemLength(self._as_handle(handle)))

    def begin_live(self, handle: int) -> None:
        rc = int(self._lib.BeginQHYCCDLive(self._as_handle(handle)))
        if rc != QHYCCD_SUCCESS:
            raise RuntimeError(f"BeginQHYCCDLive failed: {rc}")

    def stop_live(self, handle: int) -> int:
        return int(self._lib.StopQHYCCDLive(self._as_handle(handle)))

    def try_live_frame(self, handle: int, buf) -> tuple[bool, int, int, int, int]:
        """Poll for one live frame.  Returns (got_frame, w, h, bpp, channels).

        The SDK returns an error code, not a blocking wait, while no complete
        frame is available — so a False here is normal, not a failure.
        """
        w = ctypes.c_uint32()
        h = ctypes.c_uint32()
        bpp = ctypes.c_uint32()
        channels = ctypes.c_uint32()
        rc = int(
            self._lib.GetQHYCCDLiveFrame(
                self._as_handle(handle),
                ctypes.byref(w),
                ctypes.byref(h),
                ctypes.byref(bpp),
                ctypes.byref(channels),
                ctypes.cast(buf, ctypes.POINTER(ctypes.c_uint8)),
            )
        )
        return (
            rc == QHYCCD_SUCCESS,
            int(w.value),
            int(h.value),
            int(bpp.value),
            int(channels.value),
        )

    def read_single_frame_into(self, handle: int, buf) -> tuple[int, int, int, int]:
        w = ctypes.c_uint32()
        h = ctypes.c_uint32()
        bpp = ctypes.c_uint32()
        channels = ctypes.c_uint32()
        self._check_success(
            self._lib.GetQHYCCDSingleFrame(
                self._as_handle(handle),
                ctypes.byref(w),
                ctypes.byref(h),
                ctypes.byref(bpp),
                ctypes.byref(channels),
                ctypes.cast(buf, ctypes.POINTER(ctypes.c_uint8)),
            ),
            "GetQHYCCDSingleFrame",
        )
        return int(w.value), int(h.value), int(bpp.value), int(channels.value)

    def single_frame_timeout(self, handle: int, ms: int) -> None:
        self._lib.SetQHYCCDSingleFrameTimeOut(
            self._as_handle(handle), ctypes.c_uint32(int(ms))
        )

    # -- timing provenance --------------------------------------------------

    def precise_exposure_info(self, handle: int) -> dict | None:
        vals = [ctypes.c_uint32() for _ in range(6)]
        is_long = ctypes.c_uint8()
        rc = int(
            self._lib.GetQHYCCDPreciseExposureInfo(
                self._as_handle(handle),
                *[ctypes.byref(v) for v in vals],
                ctypes.byref(is_long),
            )
        )
        if rc != QHYCCD_SUCCESS:
            return None
        keys = (
            "pixel_period_ps",
            "line_period_ns",
            "frame_period_us",
            "clocks_per_line",
            "lines_per_frame",
            "actual_exposure_time",
        )
        info = {k: int(v.value) for k, v in zip(keys, vals, strict=True)}
        info["is_long_exposure_mode"] = bool(is_long.value)
        return info

    def rolling_shutter_end_offset(self, handle: int, row: int) -> float | None:
        off = ctypes.c_double()
        rc = int(
            self._lib.GetQHYCCDRollingShutterEndOffset(
                self._as_handle(handle), ctypes.c_uint32(int(row)), ctypes.byref(off)
            )
        )
        return None if rc != QHYCCD_SUCCESS else float(off.value)


@dataclass
class Geometry:
    """One acquisition geometry, in the SDK's post-binning coordinates."""

    label: str
    bin_factor: int
    out_width: int
    out_height: int
    left: int = 0
    top: int = 0

    @property
    def sensor_rows(self) -> int:
        """Unbinned rows read — the variable dead time scales with."""
        return self.out_height * self.bin_factor

    @property
    def megapixels(self) -> float:
        return self.out_width * self.out_height / 1e6


@dataclass
class Camera:
    sdk: BenchSdk
    handle: int
    camera_id: bytes
    chip_width: int
    chip_height: int
    bits_per_pixel: int
    readout_mode: int
    gain: float
    stream_mode: StreamMode
    buffers: dict[int, object] = field(default_factory=dict)
    closed: bool = False

    def buffer(self, nbytes: int):
        """Reusable frame buffer.  Allocating 100+ MB per frame is itself a
        measurable cost, and no real driver would pay it twice."""
        if nbytes not in self.buffers:
            self.buffers[nbytes] = (ctypes.c_uint8 * nbytes)()
        return self.buffers[nbytes]


def centered_geometry(
    label: str, chip_w: int, chip_h: int, bin_factor: int, out_w: int, out_h: int
) -> Geometry:
    full_w = chip_w // bin_factor
    full_h = chip_h // bin_factor
    out_w = min(out_w, full_w)
    out_h = min(out_h, full_h)
    return Geometry(
        label=label,
        bin_factor=bin_factor,
        out_width=out_w,
        out_height=out_h,
        left=(full_w - out_w) // 2,
        top=(full_h - out_h) // 2,
    )


def open_camera(args: argparse.Namespace, stream_mode: StreamMode) -> Camera:
    sdk = BenchSdk(args.sdk_library_path)
    sdk.initialize_sdk()

    found = sdk.scan_cameras()
    if found <= 0:
        sdk.shutdown_sdk()
        raise SystemExit(
            "No QHY camera found.  If one is connected, another process is "
            "probably holding it — stop the chimera instance and retry."
        )

    camera_id = sdk.get_camera_id(0)
    try:
        handle = sdk.open_camera(camera_id)
    except Exception:
        sdk.shutdown_sdk()
        raise SystemExit(
            f"Could not open {camera_id!r}: it is almost certainly already open "
            "in another process.  Stop the chimera instance and retry."
        ) from None

    sdk.set_readout_mode(handle, args.readout_mode)
    sdk.set_stream_mode(handle, stream_mode)
    sdk.initialize_camera(handle)

    chip = sdk.get_chip_info(handle)
    sdk.single_frame_timeout(handle, 60_000)

    return Camera(
        sdk=sdk,
        handle=handle,
        camera_id=camera_id,
        chip_width=chip.image_width_px,
        chip_height=chip.image_height_px,
        bits_per_pixel=int(chip.bits_per_pixel) or 16,
        readout_mode=args.readout_mode,
        gain=args.gain,
        stream_mode=stream_mode,
    )


def close_camera(cam: Camera | None) -> None:
    # idempotent: the switch phase closes mid-run, and main() closes again in
    # its finally even when that phase died between the close and the reopen
    if cam is None or cam.closed:
        return
    cam.closed = True
    try:
        if cam.stream_mode is StreamMode.LIVE:
            cam.sdk.stop_live(cam.handle)
    except Exception:
        pass
    try:
        cam.sdk.close_camera(cam.handle)
    finally:
        cam.sdk.shutdown_sdk()


def apply_geometry(cam: Camera, geom: Geometry, exptime_s: float) -> dict:
    """Push gain/exposure/binning/ROI, timing each SDK call separately.

    The plugin re-sends all of these before every single frame; if one of them
    is expensive, making them sticky is a cheaper win than a live-mode backend.
    """
    sdk, h = cam.sdk, cam.handle
    timings = {}

    t0 = time.perf_counter()
    sdk.set_bits_per_pixel(h, cam.bits_per_pixel)
    timings["set_bits_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    sdk.set_parameter(h, ControlId.GAIN, cam.gain)
    timings["set_gain_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    sdk.set_parameter(h, ControlId.EXPOSURE_US, exptime_s * 1e6)
    timings["set_exposure_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    sdk.set_binning(h, geom.bin_factor, geom.bin_factor)
    timings["set_binning_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    sdk.set_roi(h, geom.left, geom.top, geom.out_width, geom.out_height)
    timings["set_roi_s"] = time.perf_counter() - t0

    timings["total_s"] = sum(timings.values())
    return timings


def frame_array(buf, width: int, height: int, bpp: int) -> np.ndarray:
    dtype = np.uint16 if bpp == 16 else np.uint8
    count = width * height
    return np.frombuffer(buf, dtype=dtype, count=count).reshape((height, width))


def frame_stats(arr: np.ndarray) -> dict:
    """Cheap integrity/photometry summary.  A torn or partially transferred
    frame shows up as a zeroed tail or a top/bottom row-mean mismatch."""
    sample = arr[:: max(1, arr.shape[0] // 256), :: max(1, arr.shape[1] // 256)]
    return {
        "mean": float(sample.mean()),
        "std": float(sample.std()),
        "min": int(sample.min()),
        "max": int(sample.max()),
        "first_row_mean": float(arr[0].mean()),
        "last_row_mean": float(arr[-1].mean()),
        "zero_fraction": float((sample == 0).mean()),
    }


def summarize(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
        "median": statistics.median(values),
    }


def write_fits(arr: np.ndarray, path: str) -> float:
    from astropy.io import fits

    t0 = time.perf_counter()
    fits.PrimaryHDU(data=arr).writeto(path, overwrite=True)
    return time.perf_counter() - t0


# ---------------------------------------------------------------------------
# phases
# ---------------------------------------------------------------------------


def phase_info(cam: Camera, args: argparse.Namespace) -> dict:
    sdk, h = cam.sdk, cam.handle

    modes = []
    for idx in range(sdk.get_readout_modes_count(h)):
        w, hgt = sdk.get_readout_mode_resolution(h, idx)
        modes.append(
            {
                "index": idx,
                "name": sdk.get_readout_mode_name(h, idx),
                "width": w,
                "height": hgt,
            }
        )

    controls = {}
    for ctl in list(ControlId) + list(ExtraControl):
        available = sdk.control_available(h, int(ctl))
        entry = {"available": available}
        if available:
            try:
                lo, hi, step = sdk.param_limits(h, int(ctl))
                entry.update(min=lo, max=hi, step=step)
            except Exception:
                pass
            try:
                entry["current"] = sdk.get_param_raw(h, int(ctl))
            except Exception:
                pass
        controls[ctl.name] = entry

    return {
        "camera_id": cam.camera_id.decode(errors="replace"),
        "chip": {
            "width": cam.chip_width,
            "height": cam.chip_height,
            "bits_per_pixel": cam.bits_per_pixel,
        },
        "readout_modes": modes,
        "active_readout_mode": cam.readout_mode,
        "controls": controls,
        "mem_length_bytes": sdk.mem_length(h),
        "live_video_supported": controls["CAM_LIVEVIDEOMODE"]["available"],
        "precise_exposure_info": sdk.precise_exposure_info(h),
    }


def _single_frame_run(
    cam: Camera,
    geom: Geometry,
    exptime_s: float,
    frames: int,
    *,
    sticky_params: bool,
    fits_dir: str | None,
) -> dict:
    """One burst of single-frame exposures, timed call by call.

    sticky_params=False reproduces what the plugin does today (re-send every
    parameter before every frame); True sends them once for the burst.
    """
    sdk, h = cam.sdk, cam.handle

    setup = apply_geometry(cam, geom, exptime_s)
    nbytes = sdk.mem_length(h)
    buf = cam.buffer(nbytes)

    per_frame: list[dict] = []
    frame_start_wall: list[float] = []
    stats = None

    for i in range(frames):
        params_s = 0.0
        if not sticky_params and i > 0:
            params_s = apply_geometry(cam, geom, exptime_s)["total_s"]

        t_start = time.perf_counter()
        sdk.start_single_frame_exposure(h)
        t_exp_call = time.perf_counter() - t_start
        frame_start_wall.append(time.time())

        # GetQHYCCDSingleFrame blocks through whatever integration is left, so
        # wait it out first — otherwise "readout" would just be exptime again.
        # This is also exactly what the plugin's _expose does before _readout.
        remaining = exptime_s - (time.perf_counter() - t_start)
        if remaining > 0:
            time.sleep(remaining)
        t_wait = time.perf_counter() - t_start

        t0 = time.perf_counter()
        w, hgt, bpp, channels = sdk.read_single_frame_into(h, buf)
        t_readout = time.perf_counter() - t0

        arr = frame_array(buf, w, hgt, bpp)
        if i == frames - 1:
            stats = frame_stats(arr)

        t_fits = 0.0
        if fits_dir:
            t_fits = write_fits(arr, f"{fits_dir}/bench_{geom.label}_{i:03d}.fits")

        per_frame.append(
            {
                "params_s": params_s,
                "exp_call_s": t_exp_call,
                "wait_s": t_wait,
                "readout_s": t_readout,
                "fits_s": t_fits,
                "cycle_s": params_s + t_wait + t_readout + t_fits,
                "width": w,
                "height": hgt,
                "channels": channels,
            }
        )

    cycles = [f["cycle_s"] for f in per_frame[1:]] or [per_frame[0]["cycle_s"]]
    deltas = [
        b - a for a, b in zip(frame_start_wall, frame_start_wall[1:], strict=False)
    ]

    return {
        "geometry": geom.label,
        "bin": geom.bin_factor,
        "size": [geom.out_width, geom.out_height],
        "sensor_rows": geom.sensor_rows,
        "exptime_s": exptime_s,
        "sticky_params": sticky_params,
        "setup_s": setup,
        "buffer_bytes": nbytes,
        "cycle_s": summarize(cycles),
        "start_to_start_s": summarize(deltas),
        "dead_time_s": summarize([d - exptime_s for d in deltas]),
        "exp_call_s": summarize([f["exp_call_s"] for f in per_frame]),
        "readout_s": summarize([f["readout_s"] for f in per_frame]),
        "fits_s": summarize([f["fits_s"] for f in per_frame]),
        "frame_stats": stats,
    }


def phase_single(cam: Camera, args: argparse.Namespace) -> dict:
    runs = []
    for geom in args.geometries:
        runs.append(
            _single_frame_run(
                cam,
                geom,
                args.exptime,
                args.frames,
                sticky_params=False,
                fits_dir=args.fits_dir,
            )
        )
    return {"runs": runs}


def phase_singleopt(cam: Camera, args: argparse.Namespace) -> dict:
    """How much of the single-frame overhead is recoverable without live mode.

    Two knobs the plugin does not use: not re-sending unchanged parameters, and
    CONTROL_USBTRAFFIC (the inter-line blanking that throttles USB transfer).
    """
    geom = args.reference_geometry
    result: dict = {"geometry": geom.label, "exptime_s": args.exptime}

    result["sticky_params"] = _single_frame_run(
        cam, geom, args.exptime, args.frames, sticky_params=True, fits_dir=None
    )

    usb_runs = []
    if cam.sdk.control_available(cam.handle, ExtraControl.USBTRAFFIC):
        lo, hi, step = cam.sdk.param_limits(cam.handle, ExtraControl.USBTRAFFIC)
        original = cam.sdk.get_param_raw(cam.handle, ExtraControl.USBTRAFFIC)
        candidates = sorted({int(lo), int((lo + hi) / 2), int(hi), int(original)})
        try:
            for value in candidates:
                cam.sdk.set_param_raw(cam.handle, ExtraControl.USBTRAFFIC, value)
                run = _single_frame_run(
                    cam,
                    geom,
                    args.exptime,
                    max(4, args.frames // 2),
                    sticky_params=True,
                    fits_dir=None,
                )
                run["usb_traffic"] = value
                run["was_default"] = value == int(original)
                usb_runs.append(run)
        finally:
            cam.sdk.set_param_raw(cam.handle, ExtraControl.USBTRAFFIC, original)
        result["usb_traffic_limits"] = {"min": lo, "max": hi, "step": step}
        result["usb_traffic_default"] = original
    result["usb_traffic_sweep"] = usb_runs
    return result


def _live_run(
    cam: Camera,
    geom: Geometry,
    exptime_s: float,
    frames: int,
    *,
    discard: int,
    poll_sleep: float,
    fits_dir: str | None,
) -> dict:
    sdk, h = cam.sdk, cam.handle

    setup = apply_geometry(cam, geom, exptime_s)
    nbytes = sdk.mem_length(h)
    buf = cam.buffer(nbytes)

    t0 = time.perf_counter()
    sdk.begin_live(h)
    begin_live_s = time.perf_counter() - t0

    timeout_s = max(20.0, 8.0 * exptime_s + 20.0)
    arrivals: list[float] = []
    polls: list[int] = []
    first_frame_s = None
    stats_first = None
    stats_last = None
    fits_times: list[float] = []
    geometry_seen: set[tuple[int, int]] = set()

    try:
        wanted = frames + discard
        t_start = time.perf_counter()
        while len(arrivals) < wanted:
            poll_count = 0
            deadline = time.perf_counter() + timeout_s
            while True:
                ok, w, hgt, bpp, channels = sdk.try_live_frame(h, buf)
                if ok:
                    break
                poll_count += 1
                if time.perf_counter() > deadline:
                    raise TimeoutError(
                        f"no live frame within {timeout_s:.0f}s at "
                        f"{geom.label} texp={exptime_s}s"
                    )
                if poll_sleep:
                    time.sleep(poll_sleep)

            now = time.perf_counter()
            arrivals.append(now)
            polls.append(poll_count)
            geometry_seen.add((w, hgt))
            if first_frame_s is None:
                first_frame_s = now - t_start

            arr = frame_array(buf, w, hgt, bpp)
            if len(arrivals) == 1:
                stats_first = frame_stats(arr)
            if len(arrivals) == wanted:
                stats_last = frame_stats(arr)
            if fits_dir and len(arrivals) > discard:
                fits_times.append(
                    write_fits(
                        arr,
                        f"{fits_dir}/live_{geom.label}_{len(arrivals):03d}.fits",
                    )
                )
    finally:
        t0 = time.perf_counter()
        stop_rc = sdk.stop_live(h)
        stop_live_s = time.perf_counter() - t0

    steady = arrivals[discard:]
    periods = [b - a for a, b in zip(steady, steady[1:], strict=False)]

    return {
        "geometry": geom.label,
        "bin": geom.bin_factor,
        "size": [geom.out_width, geom.out_height],
        "sensor_rows": geom.sensor_rows,
        "exptime_s": exptime_s,
        "setup_s": setup,
        "buffer_bytes": nbytes,
        "begin_live_s": begin_live_s,
        "stop_live_s": stop_live_s,
        "stop_live_rc": stop_rc,
        "first_frame_s": first_frame_s,
        "discarded": discard,
        "frame_period_s": summarize(periods),
        "dead_time_s": summarize([p - exptime_s for p in periods]),
        "fps": (1.0 / statistics.fmean(periods)) if periods else None,
        "duty_cycle": (exptime_s / statistics.fmean(periods) if periods else None),
        "polls_per_frame": summarize([float(p) for p in polls[discard:]]),
        "fits_s": summarize(fits_times),
        "returned_geometries": sorted(geometry_seen),
        "first_frame_stats": stats_first,
        "last_frame_stats": stats_last,
        "precise_exposure_info": sdk.precise_exposure_info(h),
    }


def phase_live(cam: Camera, args: argparse.Namespace) -> dict:
    if not cam.sdk.control_available(cam.handle, ExtraControl.CAM_LIVEVIDEOMODE):
        return {"supported": False, "runs": []}

    runs = []
    errors = []
    for geom in args.geometries:
        for exptime in args.live_exptimes:
            try:
                runs.append(
                    _live_run(
                        cam,
                        geom,
                        exptime,
                        args.live_frames,
                        discard=args.discard,
                        poll_sleep=args.poll_sleep,
                        fits_dir=None,
                    )
                )
            except Exception as exc:
                errors.append(
                    {
                        "geometry": geom.label,
                        "exptime_s": exptime,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
    return {"supported": True, "runs": runs, "errors": errors}


def phase_liveexp(cam: Camera, args: argparse.Namespace) -> dict:
    """How many frames a mid-stream exposure change costs.

    A scheduler changes exposure time between blocks; if that forces a stream
    restart, live mode only pays off inside a run of identical frames.
    """
    if not cam.sdk.control_available(cam.handle, ExtraControl.CAM_LIVEVIDEOMODE):
        return {"supported": False}

    sdk, h = cam.sdk, cam.handle
    geom = args.reference_geometry
    t_low, t_high = 0.1, 0.5

    apply_geometry(cam, geom, t_low)
    buf = cam.buffer(sdk.mem_length(h))
    sdk.begin_live(h)

    arrivals: list[float] = []
    change_index = None
    try:
        deadline = time.perf_counter() + 60.0
        target = args.live_frames * 2
        while len(arrivals) < target and time.perf_counter() < deadline:
            ok, _w, _h, _bpp, _ch = sdk.try_live_frame(h, buf)
            if not ok:
                if args.poll_sleep:
                    time.sleep(args.poll_sleep)
                continue
            arrivals.append(time.perf_counter())
            if len(arrivals) == args.live_frames:
                sdk.set_parameter(h, ControlId.EXPOSURE_US, t_high * 1e6)
                change_index = len(arrivals)
    finally:
        sdk.stop_live(h)

    periods = [b - a for a, b in zip(arrivals, arrivals[1:], strict=False)]
    settled = None
    if change_index is not None:
        for i, p in enumerate(periods[change_index:], start=change_index):
            if p > 0.8 * t_high:
                settled = i - change_index
                break

    return {
        "supported": True,
        "geometry": geom.label,
        "exptime_before_s": t_low,
        "exptime_after_s": t_high,
        "change_after_frame": change_index,
        "frames_until_new_period": settled,
        "periods_s": periods,
    }


def phase_switch(cam: Camera, args: argparse.Namespace) -> dict:
    """Cost of moving between the two acquisition modes.

    Measured both ways: with a re-init only (cheap, but the SDK documents
    stream mode as a pre-InitQHYCCD setting) and with a full close/reopen.
    """
    sdk, h = cam.sdk, cam.handle
    results = {}

    for target in (StreamMode.LIVE, StreamMode.SINGLE_FRAME):
        t0 = time.perf_counter()
        ok = True
        error = None
        try:
            if cam.stream_mode is StreamMode.LIVE:
                sdk.stop_live(h)
            sdk.set_stream_mode(h, target)
            sdk.initialize_camera(h)
            cam.stream_mode = target
        except Exception as exc:
            ok = False
            error = f"{type(exc).__name__}: {exc}"
        results[f"reinit_to_{target.name.lower()}"] = {
            "seconds": time.perf_counter() - t0,
            "ok": ok,
            "error": error,
        }

    # full close/reopen, the guaranteed-correct path
    t0 = time.perf_counter()
    close_camera(cam)
    reopen = open_camera(args, StreamMode.SINGLE_FRAME)
    results["close_reopen_s"] = time.perf_counter() - t0

    return {"results": results, "camera": reopen}


def phase_quality(cam: Camera, args: argparse.Namespace) -> dict:
    """Are live frames the same data?  Compare bias level, noise and gradient
    at identical settings.  If they differ, every calibration frame taken in
    single-frame mode is invalid for live-mode science."""
    if not cam.sdk.control_available(cam.handle, ExtraControl.CAM_LIVEVIDEOMODE):
        return {"supported": False}

    geom = args.reference_geometry
    exptime = args.quality_exptime
    out: dict = {"geometry": geom.label, "exptime_s": exptime}

    single = _single_frame_run(
        cam, geom, exptime, max(3, args.frames // 3), sticky_params=True, fits_dir=None
    )
    out["single"] = single["frame_stats"]

    switched = phase_switch_to(cam, args, StreamMode.LIVE)
    out["switch_note"] = switched
    live = _live_run(
        cam,
        geom,
        exptime,
        max(3, args.frames // 3),
        discard=args.discard,
        poll_sleep=args.poll_sleep,
        fits_dir=None,
    )
    out["live"] = live["last_frame_stats"]
    phase_switch_to(cam, args, StreamMode.SINGLE_FRAME)

    if out["single"] and out["live"]:
        out["delta"] = {
            "mean": out["live"]["mean"] - out["single"]["mean"],
            "std_ratio": (
                out["live"]["std"] / out["single"]["std"]
                if out["single"]["std"]
                else None
            ),
        }
    return out


def phase_switch_to(cam: Camera, args: argparse.Namespace, target: StreamMode) -> str:
    if cam.stream_mode is target:
        return "already in target mode"
    if cam.stream_mode is StreamMode.LIVE:
        cam.sdk.stop_live(cam.handle)
    cam.sdk.set_stream_mode(cam.handle, target)
    cam.sdk.initialize_camera(cam.handle)
    cam.stream_mode = target
    return f"re-init into {target.name}"


def phase_timing(cam: Camera, args: argparse.Namespace) -> dict:
    """Timing provenance: what a live frame's DATE-OBS could be built from."""
    sdk, h = cam.sdk, cam.handle
    geom = args.reference_geometry
    apply_geometry(cam, geom, args.exptime)

    offsets = {}
    for row in (0, geom.out_height // 2, max(0, geom.out_height - 1)):
        offsets[row] = sdk.rolling_shutter_end_offset(h, row)

    return {
        "geometry": geom.label,
        "exptime_s": args.exptime,
        "precise_exposure_info": sdk.precise_exposure_info(h),
        "rolling_shutter_end_offset_us": offsets,
    }


PHASES: dict[str, Callable[[Camera, argparse.Namespace], dict]] = {
    "info": phase_info,
    "single": phase_single,
    "singleopt": phase_singleopt,
    "timing": phase_timing,
    "live": phase_live,
    "liveexp": phase_liveexp,
    "quality": phase_quality,
    "switch": phase_switch,
}

# live phases need the camera in LIVE stream mode; the runner switches for them
LIVE_PHASES = {"live", "liveexp"}


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------


def _fmt(value, spec="%.3f"):
    return "-" if value is None else spec % value


def report(results: dict) -> str:
    lines: list[str] = []
    add = lines.append

    info = results.get("info")
    if info:
        add("## Camera")
        add("")
        add(f"- id: `{info['camera_id']}`")
        add(
            f"- chip: {info['chip']['width']}x{info['chip']['height']} px, "
            f"{info['chip']['bits_per_pixel']} bpp"
        )
        mode = next(
            (
                m
                for m in info["readout_modes"]
                if m["index"] == info["active_readout_mode"]
            ),
            None,
        )
        if mode:
            add(f"- readout mode {mode['index']}: {mode['name']}")
        add(f"- live video mode supported: **{info['live_video_supported']}**")
        pei = info.get("precise_exposure_info")
        if pei:
            add(
                f"- precise exposure info: frame period "
                f"{pei['frame_period_us'] / 1e6:.4f} s, line period "
                f"{pei['line_period_ns']} ns, {pei['lines_per_frame']} lines"
            )
        add("")

    single = results.get("single")
    if single and single["runs"]:
        add("## Single-frame mode (what the plugin does today)")
        add("")
        add(
            "| geometry | bin | out px | sensor rows | texp (s) | exp call (s) | "
            "readout (s) | params (s) | dead time (s) |"
        )
        add("|---|---|---|---|---|---|---|---|---|")
        for r in single["runs"]:
            add(
                f"| {r['geometry']} | {r['bin']} | "
                f"{r['size'][0]}x{r['size'][1]} | {r['sensor_rows']} | "
                f"{r['exptime_s']:.2f} | "
                f"{_fmt(r.get('exp_call_s', {}).get('mean'))} | "
                f"{_fmt(r['readout_s'].get('mean'))} | "
                f"{_fmt(r['setup_s']['total_s'])} | "
                f"{_fmt(r['dead_time_s'].get('mean'))} ± "
                f"{_fmt(r['dead_time_s'].get('sd'))} |"
            )
        add("")
        add(
            "`readout` excludes the integration wait; `dead time` is "
            "start-to-start minus texp, the number the scheduler charges."
        )
        add("")

    opt = results.get("singleopt")
    if opt:
        add("## Single-frame, cheap optimizations")
        add("")
        add(f"Measured at `{opt.get('geometry')}` — USBTRAFFIC only bites on")
        add("large transfers, so read this sweep at full frame.")
        add("")
        sticky = opt.get("sticky_params")
        if sticky:
            add(
                f"- parameters sent once per burst: dead time "
                f"{_fmt(sticky['dead_time_s'].get('mean'))} s "
                f"(setup cost per frame was "
                f"{_fmt(sticky['setup_s']['total_s'])} s)"
            )
        if opt.get("usb_traffic_sweep"):
            add("")
            add("| USBTRAFFIC | default | readout (s) | dead time (s) |")
            add("|---|---|---|---|")
            for r in opt["usb_traffic_sweep"]:
                add(
                    f"| {r['usb_traffic']} | {'yes' if r['was_default'] else ''} | "
                    f"{_fmt(r['readout_s'].get('mean'))} | "
                    f"{_fmt(r['dead_time_s'].get('mean'))} |"
                )
        add("")

    live = results.get("live")
    if live:
        add("## Live (video) mode")
        add("")
        if not live.get("supported"):
            add("Camera reports no CAM_LIVEVIDEOMODE support. Stop here.")
        else:
            add(
                "| geometry | out px | texp (s) | frame period (s) | dead (s) "
                "| fps | duty | first frame (s) |"
            )
            add("|---|---|---|---|---|---|---|---|")
            for r in live["runs"]:
                add(
                    f"| {r['geometry']} | {r['size'][0]}x{r['size'][1]} | "
                    f"{r['exptime_s']:.2f} | "
                    f"{_fmt(r['frame_period_s'].get('mean'))} ± "
                    f"{_fmt(r['frame_period_s'].get('sd'))} | "
                    f"{_fmt(r['dead_time_s'].get('mean'))} | "
                    f"{_fmt(r['fps'], '%.2f')} | "
                    f"{_fmt(r['duty_cycle'], '%.2f')} | "
                    f"{_fmt(r['first_frame_s'])} |"
                )
            for e in live.get("errors", []):
                add(f"- FAILED {e['geometry']} texp={e['exptime_s']}: {e['error']}")
        add("")

    liveexp = results.get("liveexp")
    if liveexp and liveexp.get("supported"):
        add("## Live mode, mid-stream exposure change")
        add("")
        add(
            f"- changed {liveexp['exptime_before_s']} s -> "
            f"{liveexp['exptime_after_s']} s after frame "
            f"{liveexp['change_after_frame']}; new period seen "
            f"{liveexp['frames_until_new_period']} frames later"
        )
        add("")

    switch = results.get("switch")
    if switch:
        add("## Acquisition mode switch cost")
        add("")
        for key, val in switch["results"].items():
            if key == "close_reopen_s":
                add(f"- full close + reopen: {_fmt(val)} s")
            else:
                add(
                    f"- {key}: {_fmt(val['seconds'])} s "
                    f"({'ok' if val['ok'] else val['error']})"
                )
        add("")

    quality = results.get("quality")
    if quality and quality.get("supported") is not False:
        add("## Live vs single-frame pixel data")
        add("")
        add("| mode | mean | std | first row | last row | zero frac |")
        add("|---|---|---|---|---|---|")
        for key in ("single", "live"):
            s = quality.get(key)
            if s:
                add(
                    f"| {key} | {_fmt(s['mean'], '%.1f')} | "
                    f"{_fmt(s['std'], '%.2f')} | "
                    f"{_fmt(s['first_row_mean'], '%.1f')} | "
                    f"{_fmt(s['last_row_mean'], '%.1f')} | "
                    f"{_fmt(s['zero_fraction'], '%.4f')} |"
                )
        delta = quality.get("delta")
        if delta:
            add("")
            add(
                f"- live − single bias offset: {_fmt(delta['mean'], '%.1f')} ADU; "
                f"noise ratio {_fmt(delta['std_ratio'], '%.2f')}"
            )
        add("")

    timing = results.get("timing")
    if timing:
        add("## Timing provenance")
        add("")
        pei = timing.get("precise_exposure_info")
        if pei:
            add(
                f"- frame period {pei['frame_period_us'] / 1e6:.4f} s, "
                f"actual exposure {pei['actual_exposure_time']}, "
                f"long-exposure mode {pei['is_long_exposure_mode']}"
            )
        else:
            add("- GetQHYCCDPreciseExposureInfo unsupported on this camera")
        offs = timing.get("rolling_shutter_end_offset_us") or {}
        if any(v is not None for v in offs.values()):
            add(
                "- rolling shutter end offset (us): "
                + ", ".join(f"row {k}: {_fmt(v, '%.1f')}" for k, v in offs.items())
            )
        else:
            add("- GetQHYCCDRollingShutterEndOffset unsupported on this camera")
        add("")

    add("## Verdict inputs")
    add("")
    add(
        "Live mode is worth implementing only if, at the geometry you would "
        "actually use: (a) frame period ≈ max(texp, sensor limit) with dead "
        "time below ~0.2 s, (b) jitter (sd) small against the science cadence, "
        "(c) no dropped/torn frames, (d) live and single pixel statistics "
        "agree or the offset is a constant you can calibrate, and (e) the "
        "mode-switch cost is small against a block's length. If the cheap "
        "single-frame optimizations above already recover most of the "
        "overhead, take those first."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------


def build_geometries(
    cam: Camera, quick: bool, reference: str | None = None
) -> tuple[list[Geometry], Geometry]:
    w, h = cam.chip_width, cam.chip_height
    full1 = Geometry("full-1x1", 1, w, h)
    full2 = Geometry("full-2x2", 2, w // 2, h // 2)
    win1000 = centered_geometry("win1000-1x1", w, h, 1, 1000, 1000)
    win500 = centered_geometry("win500-1x1", w, h, 1, 500, 500)
    win250 = centered_geometry("win250-1x1", w, h, 1, 250, 250)
    win2000 = centered_geometry("win2000-1x1", w, h, 1, 2000, 2000)

    every = [full1, full2, win2000, win1000, win500, win250]
    chosen = [full1, win1000] if quick else every

    by_label = {g.label: g for g in every}
    if reference and reference not in by_label:
        raise SystemExit(
            f"unknown --reference-geometry {reference!r}; known: {sorted(by_label)}"
        )
    return chosen, by_label[reference] if reference else win1000


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--sdk-library-path", default=None)
    p.add_argument("--readout-mode", type=int, default=1)
    p.add_argument("--gain", type=float, default=10.0)
    p.add_argument(
        "--exptime", type=float, default=1.0, help="exposure for single-frame runs"
    )
    p.add_argument("--frames", type=int, default=10)
    p.add_argument("--live-frames", type=int, default=30)
    p.add_argument(
        "--live-exptimes",
        default="0.05,0.2,1.0",
        help="comma-separated exposure times for the live sweep",
    )
    p.add_argument(
        "--discard",
        type=int,
        default=2,
        help="live frames to throw away before timing (the first are stale)",
    )
    p.add_argument(
        "--poll-sleep",
        type=float,
        default=0.001,
        help="sleep between GetQHYCCDLiveFrame polls; 0 busy-waits",
    )
    p.add_argument("--quality-exptime", type=float, default=1.0)
    p.add_argument(
        "--fits-dir",
        default=None,
        help="if set, write each single-frame image here and time the write",
    )
    p.add_argument("--phases", default=",".join(PHASES))
    p.add_argument("--quick", action="store_true", help="reduced geometry matrix")
    p.add_argument(
        "--reference-geometry",
        default=None,
        help="geometry the singleopt/liveexp/quality/timing phases use "
        "(default win1000-1x1); USBTRAFFIC only shows up at full frame",
    )
    p.add_argument("--json", default=None, help="write full results here")
    return p.parse_args(argv)


def main(argv: list[str]) -> int:
    args = parse_args(argv)
    args.live_exptimes = [float(x) for x in args.live_exptimes.split(",") if x]

    requested = [p.strip() for p in args.phases.split(",") if p.strip()]
    unknown = [p for p in requested if p not in PHASES]
    if unknown:
        print(f"unknown phases: {unknown}; known: {list(PHASES)}", file=sys.stderr)
        return 2

    cam = open_camera(args, StreamMode.SINGLE_FRAME)
    args.geometries, args.reference_geometry = build_geometries(
        cam, args.quick, args.reference_geometry
    )

    results: dict = {
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
        "args": {
            k: v
            for k, v in vars(args).items()
            if k not in ("geometries", "reference_geometry")
        },
        "geometries": [
            {
                "label": g.label,
                "bin": g.bin_factor,
                "size": [g.out_width, g.out_height],
                "origin": [g.left, g.top],
                "sensor_rows": g.sensor_rows,
            }
            for g in args.geometries
        ],
    }

    try:
        for name in requested:
            needs_live = name in LIVE_PHASES
            target = StreamMode.LIVE if needs_live else StreamMode.SINGLE_FRAME
            if cam.stream_mode is not target and name != "switch":
                phase_switch_to(cam, args, target)

            print(f"--- phase {name} ({cam.stream_mode.name})", file=sys.stderr)
            t0 = time.perf_counter()
            try:
                out = PHASES[name](cam, args)
            except Exception as exc:
                traceback.print_exc()
                out = {"error": f"{type(exc).__name__}: {exc}"}
            # phase_switch replaces the handle it benchmarked
            if isinstance(out, dict) and isinstance(out.get("camera"), Camera):
                cam = out.pop("camera")
            out["_elapsed_s"] = time.perf_counter() - t0
            results[name] = out
    finally:
        if not cam.closed:
            try:
                phase_switch_to(cam, args, StreamMode.SINGLE_FRAME)
            except Exception:
                traceback.print_exc()
            close_camera(cam)

    text = report(results)
    print(text)

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(results, fh, indent=2, default=str)
        print(f"\n(full results: {args.json})", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
