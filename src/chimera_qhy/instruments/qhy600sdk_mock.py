# SPDX-FileCopyrightText: 2025-present William Schoenell <wschoenell@gmail.com>
# SPDX-License-Identifier: GPL-2.0-or-later
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np

from chimera_qhy.instruments.qhy600sdk import ControlId, QhyChipInfo, StreamMode

log = logging.getLogger(__name__)

# mimic the measured live-mode behaviour: the SDK pipeline discards two
# integrations (first frame = 3 x exptime) and then free-runs at
# max(exptime, sensor floor)
LIVE_PIPELINE_DEPTH = 2
LIVE_FLOOR_S = 0.02


@dataclass
class _MockCamera:
    camera_id: bytes
    stream_mode: StreamMode = StreamMode.SINGLE_FRAME
    readout_mode_index: int = 1

    bits_per_pixel: int = 16
    bin_x: int = 1
    bin_y: int = 1
    roi_left: int = 0
    roi_top: int = 0
    roi_width: int = 9600
    roi_height: int = 6422

    params: dict[ControlId, float] = field(default_factory=dict)

    last_frame: np.ndarray | None = None

    live_t0: float | None = None
    live_delivered: int = 0


class QhyCcdSdkMock:
    """Mock implementation of QhyCcdSdk for local testing.

    Behavior:
    - Every method logs when called.
    - Only image-affecting operations (binning, ROI, exposure/read) update state and
      generate the synthetic image.

    This is a drop-in replacement for the driver layer.
    """

    def __init__(self, *, image_width: int = 9600, image_height: int = 6422):
        self._full_w = int(image_width)
        self._full_h = int(image_height)
        self._initialized = False
        self._next_handle = 1
        self._cams: dict[int, _MockCamera] = {}

        log.debug("init (sensor=%dx%d)", self._full_w, self._full_h)

    def initialize_sdk(self) -> None:
        log.debug("initialize_sdk")
        self._initialized = True

    def shutdown_sdk(self) -> None:
        log.debug("shutdown_sdk")
        self._initialized = False
        self._cams.clear()

    def scan_cameras(self) -> int:
        log.debug("scan_cameras")
        return 1

    def get_camera_id(self, index: int = 0) -> bytes:
        log.debug("get_camera_id(index=%d)", index)
        return b"QHY600M-MOCK"

    def open_camera(self, camera_id: bytes) -> int:
        log.debug("open_camera(camera_id=%r)", camera_id)
        if not self._initialized:
            raise RuntimeError("SDK not initialized")

        handle = self._next_handle
        self._next_handle += 1

        cam = _MockCamera(camera_id=camera_id)
        cam.roi_width = self._full_w
        cam.roi_height = self._full_h
        cam.params[ControlId.GAIN] = 10.0
        cam.params[ControlId.EXPOSURE_US] = 1_000_000.0
        cam.params[ControlId.TEMPERATURE_C] = -10.0

        self._cams[handle] = cam
        return handle

    def close_camera(self, handle: int) -> None:
        log.debug("close_camera(handle=%d)", handle)
        self._cams.pop(int(handle), None)

    def set_stream_mode(self, handle: int, mode: StreamMode) -> None:
        log.debug("set_stream_mode(handle=%d, mode=%s)", handle, mode)
        self._cams[int(handle)].stream_mode = mode

    def initialize_camera(self, handle: int) -> None:
        log.debug("initialize_camera(handle=%d)", handle)

    def get_readout_modes_count(self, handle: int) -> int:
        log.debug("get_readout_modes_count(handle=%d)", handle)
        return 3

    def get_readout_mode_name(self, handle: int, index: int) -> str:
        log.debug("get_readout_mode_name(handle=%d, index=%d)", handle, index)
        names = {
            0: "Photographic",
            1: "High Gain",
            2: "Extended Fullwell",
        }
        return names.get(int(index), f"Mode{index}")

    def get_readout_mode_resolution(self, handle: int, index: int) -> tuple[int, int]:
        log.debug("get_readout_mode_resolution(handle=%d, index=%d)", handle, index)
        return self._full_w, self._full_h

    def set_readout_mode(self, handle: int, index: int) -> None:
        log.debug("set_readout_mode(handle=%d, index=%d)", handle, index)
        self._cams[int(handle)].readout_mode_index = int(index)

    def get_chip_info(self, handle: int) -> QhyChipInfo:
        log.debug("get_chip_info(handle=%d)", handle)
        cam = self._cams[int(handle)]
        return QhyChipInfo(
            chip_width_mm=36.0,
            chip_height_mm=24.0,
            image_width_px=self._full_w,
            image_height_px=self._full_h,
            pixel_width_um=3.76,
            pixel_height_um=3.76,
            bits_per_pixel=int(cam.bits_per_pixel),
        )

    def set_bits_per_pixel(self, handle: int, bits: int) -> None:
        log.debug("set_bits_per_pixel(handle=%d, bits=%d)", handle, bits)
        self._cams[int(handle)].bits_per_pixel = int(bits)

    def set_parameter(self, handle: int, control_id: ControlId, value: float) -> None:
        log.debug(
            "set_parameter(handle=%d, control_id=%s, value=%s)",
            handle,
            control_id,
            value,
        )
        self._cams[int(handle)].params[control_id] = float(value)

    def get_parameter(self, handle: int, control_id: ControlId) -> float:
        log.debug("get_parameter(handle=%d, control_id=%s)", handle, control_id)
        return float(self._cams[int(handle)].params.get(control_id, 0.0))

    def is_control_available(self, handle: int, control_id: ControlId) -> bool:
        log.debug("is_control_available(handle=%d, control_id=%s)", handle, control_id)
        return True

    def set_binning(self, handle: int, bin_x: int, bin_y: int) -> None:
        log.debug("set_binning(handle=%d, bin_x=%d, bin_y=%d)", handle, bin_x, bin_y)
        cam = self._cams[int(handle)]
        cam.bin_x = max(1, int(bin_x))
        cam.bin_y = max(1, int(bin_y))

    def set_roi(
        self, handle: int, left: int, top: int, width: int, height: int
    ) -> None:
        log.debug(
            "set_roi(handle=%d, left=%d, top=%d, width=%d, height=%d)",
            handle,
            left,
            top,
            width,
            height,
        )
        cam = self._cams[int(handle)]
        cam.roi_left = max(0, int(left))
        cam.roi_top = max(0, int(top))
        cam.roi_width = max(1, int(width))
        cam.roi_height = max(1, int(height))

    def start_single_frame_exposure(self, handle: int) -> None:
        log.debug("start_single_frame_exposure(handle=%d)", handle)
        cam = self._cams[int(handle)]

        w = cam.roi_width
        h = cam.roi_height
        bpp = cam.bits_per_pixel

        gain = float(cam.params.get(ControlId.GAIN, 10.0))
        exptime_us = float(cam.params.get(ControlId.EXPOSURE_US, 1_000_000.0))

        seed = int(exptime_us) ^ int(gain * 100) ^ (w << 8) ^ (h << 1)
        rng = np.random.default_rng(seed)

        scale = max(0.1, min(50.0, (exptime_us / 1_000_000.0) * (gain / 10.0)))
        # The driver already reduced the ROI to post-binning dimensions before
        # calling set_roi, so (w, h) is the final frame size — do NOT bin again.
        base = np.linspace(0, 1.0, h, dtype=np.float32)[:, None]
        img_f = (
            base * 1000.0 + rng.normal(0.0, 10.0, size=(h, w)).astype(np.float32)
        ) * scale

        if bpp == 16:
            cam.last_frame = np.clip(img_f, 0, 65535).astype(np.uint16)
        else:
            cam.last_frame = np.clip(img_f / 256.0, 0, 255).astype(np.uint8)

    def get_memory_length(self, handle: int) -> int:
        cam = self._cams[int(handle)]
        return int(cam.roi_width * cam.roi_height * (cam.bits_per_pixel // 8))

    def begin_live(self, handle: int) -> None:
        log.debug("begin_live(handle=%d)", handle)
        cam = self._cams[int(handle)]
        if cam.stream_mode is not StreamMode.LIVE:
            raise RuntimeError("begin_live called while not in LIVE stream mode")
        cam.live_t0 = time.monotonic()
        cam.live_delivered = 0

    def stop_live(self, handle: int) -> None:
        log.debug("stop_live(handle=%d)", handle)
        cam = self._cams.get(int(handle))
        if cam is not None:
            cam.live_t0 = None

    def read_live_frame(self, handle: int, buf) -> tuple[bool, int, int, int, int]:
        cam = self._cams[int(handle)]
        if cam.live_t0 is None:
            return False, 0, 0, 0, 0

        exptime_s = float(cam.params.get(ControlId.EXPOSURE_US, 1e6)) / 1e6
        period = max(exptime_s, LIVE_FLOOR_S)
        elapsed = time.monotonic() - cam.live_t0
        first_ready = (LIVE_PIPELINE_DEPTH + 1) * exptime_s
        if elapsed < first_ready:
            ready = 0
        else:
            ready = 1 + int((elapsed - first_ready) / period)
        if ready <= cam.live_delivered:
            return False, 0, 0, 0, 0

        self.start_single_frame_exposure(handle)
        frame = cam.last_frame
        h, w = frame.shape
        needed = frame.nbytes
        memoryview(buf).cast("B")[:needed] = frame.tobytes(order="C")
        cam.live_delivered += 1
        return True, w, h, cam.bits_per_pixel, 1

    def cancel_exposure(self, handle: int) -> None:
        log.debug("cancel_exposure(handle=%d)", handle)
        cam = self._cams.get(int(handle))
        if cam is not None:
            cam.last_frame = None

    def read_single_frame(
        self, handle: int, buffer_len: int
    ) -> tuple[int, int, int, int, bytearray]:
        log.debug("read_single_frame(handle=%d, buffer_len=%d)", handle, buffer_len)
        cam = self._cams[int(handle)]
        if cam.last_frame is None:
            # If caller forgot to expose, create one.
            self.start_single_frame_exposure(handle)

        frame = cam.last_frame
        h, w = frame.shape
        bpp = 16 if frame.dtype == np.uint16 else 8
        channels = 1

        needed = int(w * h * (bpp // 8))
        if int(buffer_len) < needed:
            raise RuntimeError(
                f"Buffer too small: buffer_len={buffer_len}, needed={needed}"
            )

        out = bytearray(int(buffer_len))
        out[:needed] = frame.tobytes(order="C")

        return w, h, bpp, channels, out
