# SPDX-FileCopyrightText: 2025-present William Schoenell <wschoenell@gmail.com>
# SPDX-License-Identifier: GPL-2.0-or-later
from __future__ import annotations

import ctypes
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from chimera_qhy.instruments.qhy600sdk import (
    ControlId,
    QhyCcdSdk,
    QhyChipInfo,
    StreamMode,
)
from chimera_qhy.instruments.qhy600sdk_mock import QhyCcdSdkMock

# polling GetQHYCCDLiveFrame with no sleep starves the SDK's own data thread
# and the stream never delivers a frame
STREAM_POLL_SLEEP_S = 0.0005


@dataclass
class StreamedFrame:
    data: np.ndarray
    index: int
    arrival_wall: float  # time.time() at arrival
    arrival_mono: float  # time.perf_counter() at arrival


@dataclass
class _StreamState:
    exptime_s: float
    bin_factor: int
    roi: tuple[int, int, int, int] | None
    queue_length: int

    thread: threading.Thread | None = None
    stop_event: threading.Event = field(default_factory=threading.Event)
    cond: threading.Condition = field(default_factory=threading.Condition)
    queue: deque[StreamedFrame] = field(default_factory=deque)
    arrivals_mono: list[float] = field(default_factory=list)
    next_index: int = 0
    dropped: int = 0
    error: Exception | None = None


@dataclass
class Qhy600State:
    camera_id: bytes | None = None
    camera_handle: int | None = None
    chip_info: QhyChipInfo | None = None

    readout_mode_index: int = 1
    gain: float = 10.0
    bits_per_pixel: int = 16

    bin_factor: int = 1
    roi_left: int = 0
    roi_top: int = 0
    roi_width: int = 0
    roi_height: int = 0

    cooling: bool = False
    setpoint: float = 0.0


class QHY600MDriver:
    """Driver layer (no ctypes)."""

    def __init__(
        self,
        chimera_logger: logging.Logger,
        sdk_library_path: str | None = None,
        readout_mode_index: int = 1,
        gain: float = 10.0,
        *,
        use_mock_sdk: bool = False,
    ):
        self.log = chimera_logger
        self._sdk_library_path = sdk_library_path
        self._sdk: QhyCcdSdk | QhyCcdSdkMock | None = None
        self._use_mock_sdk = bool(use_mock_sdk)
        self._stream: _StreamState | None = None

        self.state = Qhy600State(
            readout_mode_index=int(readout_mode_index), gain=float(gain)
        )

    def open(self) -> None:
        if self._use_mock_sdk:
            self._sdk = QhyCcdSdkMock(image_width=9600, image_height=6422)  # type: ignore[assignment]
        else:
            self._sdk = QhyCcdSdk(self._sdk_library_path)

        self._sdk.initialize_sdk()

        cameras_found = self._sdk.scan_cameras()
        if cameras_found <= 0:
            raise RuntimeError("No QHY cameras found")

        self.state.camera_id = self._sdk.get_camera_id(0)
        self.log.info("QHY camera id: %s", self.state.camera_id)

        self.state.camera_handle = self._sdk.open_camera(self.state.camera_id)

        mode_count = self._sdk.get_readout_modes_count(self.state.camera_handle)
        if not (0 <= self.state.readout_mode_index < mode_count):
            raise ValueError(
                f"Invalid readout_mode_index={self.state.readout_mode_index}; camera reports {mode_count} modes"
            )

        for idx in range(mode_count):
            name = self._sdk.get_readout_mode_name(self.state.camera_handle, idx)
            w, h = self._sdk.get_readout_mode_resolution(self.state.camera_handle, idx)
            self.log.info("Readout mode %d: %s (%dx%d)", idx, name, w, h)

        self._sdk.set_readout_mode(
            self.state.camera_handle, self.state.readout_mode_index
        )
        self._sdk.set_stream_mode(self.state.camera_handle, StreamMode.SINGLE_FRAME)

        self._sdk.initialize_camera(self.state.camera_handle)

        self.state.chip_info = self._sdk.get_chip_info(self.state.camera_handle)
        self.state.bits_per_pixel = int(self.state.chip_info.bits_per_pixel) or 16

        self.log.info(
            "Chip %.2fx%.2f mm, image %dx%d px, pixel %.3fx%.3f um, %d bpp",
            self.state.chip_info.chip_width_mm,
            self.state.chip_info.chip_height_mm,
            self.state.chip_info.image_width_px,
            self.state.chip_info.image_height_px,
            self.state.chip_info.pixel_width_um,
            self.state.chip_info.pixel_height_um,
            self.state.bits_per_pixel,
        )

        # Default ROI = full frame.
        self.state.roi_left = 0
        self.state.roi_top = 0
        self.state.roi_width = self.state.chip_info.image_width_px
        self.state.roi_height = self.state.chip_info.image_height_px

    def close(self) -> None:
        if not self._sdk:
            return

        self.end_stream()
        try:
            if self.state.camera_handle:
                self._sdk.close_camera(self.state.camera_handle)
        finally:
            self._sdk.shutdown_sdk()
            self.state.camera_handle = None

    def start_exposure(
        self,
        exptime_s: float,
        *,
        bin_factor: int = 1,
        roi: tuple[int, int, int, int] | None = None,
    ) -> None:
        if self.stream_active:
            self.end_stream()
        self._configure_acquisition(exptime_s, bin_factor=bin_factor, roi=roi)
        self._sdk.start_single_frame_exposure(self.state.camera_handle)

    def _configure_acquisition(
        self,
        exptime_s: float,
        *,
        bin_factor: int = 1,
        roi: tuple[int, int, int, int] | None = None,
    ) -> None:
        if not self._sdk or not self.state.camera_handle:
            raise RuntimeError("Camera not open")

        exptime_s = float(exptime_s)
        exposure_us = exptime_s * 1_000_000.0

        self.state.bin_factor = max(1, int(bin_factor))

        if roi is not None:
            # The SDK wants origin and size in the same (post-binning) space:
            # SetQHYCCDResolution is called after SetQHYCCDBinMode, so divide
            # both the origin and the extent by the binning factor.
            left, top, width, height = roi
            self.state.roi_left = max(0, int(left) // self.state.bin_factor)
            self.state.roi_top = max(0, int(top) // self.state.bin_factor)
            self.state.roi_width = max(1, int(width) // self.state.bin_factor)
            self.state.roi_height = max(1, int(height) // self.state.bin_factor)
        elif self.state.chip_info:
            self.state.roi_left = 0
            self.state.roi_top = 0

            self.state.roi_width = (
                self.state.chip_info.image_width_px // self.state.bin_factor
            )
            self.state.roi_height = (
                self.state.chip_info.image_height_px // self.state.bin_factor
            )

        self.log.info(
            "Starting exposure: %.3fs (bin=%dx%d, roi=%d,%d %dx%d)",
            exptime_s,
            self.state.bin_factor,
            self.state.bin_factor,
            self.state.roi_left,
            self.state.roi_top,
            self.state.roi_width,
            self.state.roi_height,
        )

        self._sdk.set_bits_per_pixel(
            self.state.camera_handle, self.state.bits_per_pixel
        )
        self._sdk.set_parameter(
            self.state.camera_handle, ControlId.GAIN, self.state.gain
        )
        self._sdk.set_parameter(
            self.state.camera_handle, ControlId.EXPOSURE_US, exposure_us
        )

        self._sdk.set_binning(
            self.state.camera_handle, self.state.bin_factor, self.state.bin_factor
        )
        self._sdk.set_roi(
            self.state.camera_handle,
            self.state.roi_left,
            self.state.roi_top,
            self.state.roi_width,
            self.state.roi_height,
        )

    # -- stream (live/video) acquisition ------------------------------------

    @property
    def stream_active(self) -> bool:
        return self._stream is not None

    @property
    def stream_dropped(self) -> int:
        return self._stream.dropped if self._stream else 0

    def stream_matches(
        self,
        exptime_s: float,
        bin_factor: int,
        roi: tuple[int, int, int, int] | None,
    ) -> bool:
        s = self._stream
        return s is not None and (s.exptime_s, s.bin_factor, s.roi) == (
            float(exptime_s),
            int(bin_factor),
            roi,
        )

    def begin_stream(
        self,
        exptime_s: float,
        *,
        bin_factor: int = 1,
        roi: tuple[int, int, int, int] | None = None,
        queue_length: int = 8,
    ) -> None:
        """Switch the camera into live mode and start a reader thread.

        Live mode must be entered by switching an already-initialized camera
        (stream mode + re-init); opening directly in live mode never delivers
        a frame.  Frames land in a bounded queue: the SDK holds at most the
        latest frame itself, so a slow consumer loses data — the queue absorbs
        consumer latency and anything pushed out of it is counted in
        ``stream_dropped``.
        """
        if not self._sdk or not self.state.camera_handle:
            raise RuntimeError("Camera not open")
        if self._stream is not None:
            self.end_stream()

        self._sdk.set_stream_mode(self.state.camera_handle, StreamMode.LIVE)
        self._sdk.initialize_camera(self.state.camera_handle)
        self._configure_acquisition(exptime_s, bin_factor=bin_factor, roi=roi)

        stream = _StreamState(
            exptime_s=float(exptime_s),
            bin_factor=int(bin_factor),
            roi=roi,
            queue_length=max(1, int(queue_length)),
        )
        self._sdk.begin_live(self.state.camera_handle)
        stream.thread = threading.Thread(
            target=self._stream_reader, args=(stream,), daemon=True
        )
        self._stream = stream
        stream.thread.start()
        self.log.info(
            "Stream started: %.3fs, bin=%d, roi=%s", exptime_s, bin_factor, roi
        )

    def _stream_reader(self, stream: _StreamState) -> None:
        handle = self.state.camera_handle
        nbytes = self._sdk.get_memory_length(handle)
        buf = bytearray(int(nbytes))
        c_buf = (ctypes.c_uint8 * len(buf)).from_buffer(buf)

        try:
            while not stream.stop_event.is_set():
                ok, w, h, bpp, channels = self._sdk.read_live_frame(handle, c_buf)
                if not ok:
                    time.sleep(STREAM_POLL_SLEEP_S)
                    continue
                arrival_wall = time.time()
                arrival_mono = time.perf_counter()
                dtype = np.uint16 if bpp == 16 else np.uint8
                # copy: the SDK reuses this buffer on the next frame
                data = (
                    np.frombuffer(buf, dtype=dtype, count=w * h).reshape((h, w)).copy()
                )
                with stream.cond:
                    if len(stream.queue) >= stream.queue_length:
                        lost = stream.queue.popleft()
                        stream.dropped += 1
                        self.log.warning(
                            "Stream consumer too slow: dropped frame %d "
                            "(%d dropped so far)",
                            lost.index,
                            stream.dropped,
                        )
                    stream.queue.append(
                        StreamedFrame(
                            data=data,
                            index=stream.next_index,
                            arrival_wall=arrival_wall,
                            arrival_mono=arrival_mono,
                        )
                    )
                    stream.arrivals_mono.append(arrival_mono)
                    stream.next_index += 1
                    stream.cond.notify_all()
        except Exception as exc:
            self.log.exception("Stream reader died")
            with stream.cond:
                stream.error = exc
                stream.cond.notify_all()

    def next_stream_frame(
        self, timeout_s: float, abort_event: threading.Event | None = None
    ) -> StreamedFrame | None:
        """Pop the oldest unconsumed stream frame; None if aborted."""
        stream = self._stream
        if stream is None:
            raise RuntimeError("No stream running")

        deadline = time.perf_counter() + float(timeout_s)
        with stream.cond:
            while not stream.queue:
                if abort_event is not None and abort_event.is_set():
                    return None
                if stream.error is not None:
                    raise RuntimeError("Stream reader failed") from stream.error
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    raise TimeoutError(f"No stream frame within {timeout_s:.1f}s")
                stream.cond.wait(min(0.1, remaining))
            return stream.queue.popleft()

    def stream_period(self) -> float | None:
        """Frame period fitted from the reader's own arrival timestamps.

        The sensor crystal is a few hundred ppm off the host clock and the
        SDK's own period figures are no better, so the measured slope is the
        only trustworthy period source.
        """
        stream = self._stream
        if stream is None:
            return None
        with stream.cond:
            arrivals = list(stream.arrivals_mono)
        if len(arrivals) < 8:
            return None
        idx = np.arange(len(arrivals), dtype=float)
        slope = np.polyfit(idx, np.array(arrivals), 1)[0]
        return float(slope)

    def end_stream(self) -> None:
        """Stop the reader, leave live mode, restore single-frame mode."""
        stream = self._stream
        if stream is None:
            return
        self._stream = None
        stream.stop_event.set()
        if stream.thread is not None:
            stream.thread.join(timeout=5.0)
        try:
            self._sdk.stop_live(self.state.camera_handle)
        except Exception:
            self.log.exception("Error stopping live mode")
        try:
            self._sdk.set_stream_mode(self.state.camera_handle, StreamMode.SINGLE_FRAME)
            self._sdk.initialize_camera(self.state.camera_handle)
        except Exception:
            self.log.exception("Error restoring single-frame mode")
        self.log.info(
            "Stream ended: %d frames delivered, %d dropped",
            stream.next_index,
            stream.dropped,
        )

    def cancel_exposure(self) -> None:
        """Abort an in-progress exposure/readout on the camera."""
        if not self._sdk or not self.state.camera_handle:
            return
        try:
            self._sdk.cancel_exposure(self.state.camera_handle)
        except Exception:
            self.log.exception("Error cancelling exposure")

    def start_readout(
        self, mode: int, top: int, left: int, width: int, height: int
    ) -> np.ndarray:
        """Readout the last exposed frame."""

        if not self._sdk or not self.state.camera_handle:
            raise RuntimeError("Camera not open")

        # The window arrives in unbinned pixels; state.roi_* is post-binning,
        # so scale the request down before comparing (avoids a spurious warning
        # on every binned readout).
        bin_factor = max(1, self.state.bin_factor)
        req_left = max(0, int(left) // bin_factor)
        req_top = max(0, int(top) // bin_factor)
        req_w = max(1, int(width) // bin_factor)
        req_h = max(1, int(height) // bin_factor)

        if (
            req_left != self.state.roi_left
            or req_top != self.state.roi_top
            or req_w != self.state.roi_width
            or req_h != self.state.roi_height
        ):
            self.log.warning(
                "Requested window %d,%d %dx%d differs from configured ROI %d,%d %dx%d; "
                "ROI is applied at exposure time",
                req_left,
                req_top,
                req_w,
                req_h,
                self.state.roi_left,
                self.state.roi_top,
                self.state.roi_width,
                self.state.roi_height,
            )

        bytes_per_pixel = max(1, self.state.bits_per_pixel // 8)
        buffer_len = int(self.state.roi_width * self.state.roi_height * bytes_per_pixel)

        frame_w, frame_h, bpp, channels, buf = self._sdk.read_single_frame(
            self.state.camera_handle, buffer_len
        )

        if channels != 1:
            raise RuntimeError(
                f"Unexpected channel count {channels} (this plugin is for monochrome cameras)"
            )

        dtype = np.uint16 if bpp == 16 else np.uint8
        needed_bytes = int(frame_w * frame_h * (bpp // 8))
        raw = memoryview(buf)[:needed_bytes]

        arr = np.frombuffer(raw, dtype=dtype)
        return arr.reshape((frame_h, frame_w))

    def get_temperature(self) -> float:
        if not self._sdk or not self.state.camera_handle:
            raise RuntimeError("Camera not open")
        return self._sdk.get_parameter(
            self.state.camera_handle, ControlId.TEMPERATURE_C
        )

    def has_cooler(self) -> bool:
        if not self._sdk or not self.state.camera_handle:
            raise RuntimeError("Camera not open")
        return self._sdk.is_control_available(
            self.state.camera_handle, ControlId.COOLER
        )

    def start_cooling(self, temp_c: float) -> None:
        if not self._sdk or not self.state.camera_handle:
            raise RuntimeError("Camera not open")
        self._sdk.set_parameter(
            self.state.camera_handle, ControlId.COOLER, float(temp_c)
        )
        self.state.cooling = True
        self.state.setpoint = float(temp_c)

    def stop_cooling(self) -> None:
        if not self._sdk or not self.state.camera_handle:
            raise RuntimeError("Camera not open")
        self._sdk.set_parameter(self.state.camera_handle, ControlId.MANUAL_PWM, 0.0)
        self.state.cooling = False

    def is_cooling(self) -> bool:
        return self.state.cooling

    def get_set_point(self) -> float:
        return self.state.setpoint
