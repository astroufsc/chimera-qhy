# SPDX-FileCopyrightText: 2025-present William Schoenell <wschoenell@gmail.com>
# SPDX-License-Identifier: GPL-2.0-or-later
from __future__ import annotations

import datetime as dt
import time

from chimera.core.lock import lock
from chimera.instruments.camera import CameraBase
from chimera.interfaces.camera import CameraFeature, CameraStatus, ReadoutMode

from chimera_qhy.instruments.qhy600mdriver import QHY600MDriver

# stays in the INSTRUME header only when neither the config nor the SDK
# names the camera (so a QHY600C reports itself as such)
DEFAULT_CAMERA_MODEL = "QHY600M"

# measured acquisition costs (QHY600M, High Gain 16BIT — see docs/live-mode.md):
# single-frame mode wastes ~0.95 s + 0.20 s per 1000 unbinned rows on every
# frame, while a stream pays once: two discarded pipeline integrations
# (first frame = 3 x exptime) plus the stream-mode switch round trip.
SINGLE_DEAD_BASE_S = 0.95
SINGLE_DEAD_PER_ROW_S = 0.20e-3
STREAM_SETUP_S = 3.8


def choose_acquisition_mode(
    configured: str, frames: int, exptime_s: float, sensor_rows: int
) -> str:
    """Pick "single" or "stream" for one expose request.

    A stream never serves a lone frame — its 2-integration pipeline discard
    triples the wall time of a one-shot exposure.
    """
    configured = str(configured).lower()
    if configured not in ("single", "stream", "auto"):
        raise ValueError(f"invalid acquisition_mode: {configured!r}")
    if configured == "single" or frames < 2:
        return "single"
    if configured == "stream":
        return "stream"
    dead_single = SINGLE_DEAD_BASE_S + SINGLE_DEAD_PER_ROW_S * sensor_rows
    stream_overhead = 2.0 * exptime_s + STREAM_SETUP_S
    return "stream" if stream_overhead < frames * dead_single else "single"


class QHY600(CameraBase):
    """QHY600 camera as a Chimera instrument."""

    __config__ = {
        "ccd_width": 9600,
        "ccd_height": 6422,
        "pixel_width": 3.76,
        "pixel_height": 3.76,
        "sdk_library_path": None,
        "readout_mode_index": 0,
        "gain": 10.0,
        "fake": False,
        # single | stream | auto: whether multi-frame requests run through the
        # SDK's live (video) path, which has no per-frame dead time
        "acquisition_mode": "single",
        "stream_queue_length": 8,
        # INSTRUME/CCD header text
        "camera_model": DEFAULT_CAMERA_MODEL,
        "ccd_model": "Sony IMX455",
    }

    def __init__(self):
        super().__init__()

        self["device"] = "USB"

        self._current_adc = 1 << 2

    @lock
    def __start__(self):
        self.log.info("Starting QHY600 camera")

        self._current_readout_mode = self["readout_mode_index"]

        self._adcs = {"16 bit": self._current_adc}
        self._binnings = {
            "1x1": self._current_readout_mode,
            "2x2": self._current_readout_mode,
            "3x3": self._current_readout_mode,
            "4x4": self._current_readout_mode,
        }
        self._binning_factors = {"1x1": 1, "2x2": 2, "3x3": 3, "4x4": 4}

        self._last_frame_start: dt.datetime | None = None
        self._pending_stream_frame = None
        self._stream_owner = None
        self._stream_frames_left = 0

        readout_mode = ReadoutMode()
        readout_mode.mode = int(self["readout_mode_index"])
        readout_mode.gain = float(self["gain"])
        readout_mode.width = int(self["ccd_width"])
        readout_mode.height = int(self["ccd_height"])
        readout_mode.pixel_width = float(self["pixel_width"])
        readout_mode.pixel_height = float(self["pixel_height"])
        self._readout_modes = {self._current_readout_mode: readout_mode}

        self.drv = QHY600MDriver(
            self.log,
            sdk_library_path=self["sdk_library_path"],
            readout_mode_index=int(self["readout_mode_index"]),
            gain=float(self["gain"]),
            use_mock_sdk=bool(self["fake"]),
        )

        self.drv.open()

        # the SDK camera id is "<model>-<serial>", e.g. QHY600M-a216b44a28d848f36
        camera_id = self.drv.state.camera_id
        if camera_id and self["camera_model"] == DEFAULT_CAMERA_MODEL:
            self["camera_model"] = camera_id.decode(errors="replace").split("-")[0]

        self._has_cooler = self.drv.has_cooler()
        self.log.info("Camera has cooler: %s", self._has_cooler)

        setpoint = self["temperature_setpoint"]
        if setpoint is not None:
            if self._has_cooler:
                self.log.info(
                    "Applying startup temperature setpoint: %.1f C", float(setpoint)
                )
                self.start_cooling(float(setpoint))
            else:
                self.log.warning(
                    "temperature_setpoint=%s configured but camera has no cooler; "
                    "not starting cooling",
                    setpoint,
                )

    @lock
    def __stop__(self):
        self.log.info("Stopping QHY600 camera")
        self.drv.close()

    @lock
    def start_cooling(self, temp_c):
        self.drv.start_cooling(float(temp_c))
        return True

    @lock
    def stop_cooling(self):
        self.drv.stop_cooling()
        return True

    def is_cooling(self):
        return self.drv.is_cooling()

    @lock
    def get_temperature(self):
        return self.drv.get_temperature()

    @lock
    def get_set_point(self):
        return self.drv.get_set_point()

    def is_fanning(self):
        return self.drv.is_cooling()

    def supports(self, feature=None):
        if feature == CameraFeature.TEMPERATURE_CONTROL:
            return self._has_cooler
        return False

    def get_adcs(self):
        return self._adcs

    def get_physical_size(self):
        return (self["ccd_width"], self["ccd_height"])

    def get_pixel_size(self):
        return (self["pixel_width"], self["pixel_height"])

    def get_overscan_size(self, ccd=None):
        return (0, 0)

    def get_binnings(self):
        return self._binnings

    def get_readout_modes(self):
        return self._readout_modes

    def _expose(self, image_request):
        self.expose_begin(image_request)

        exptime_s = float(image_request["exptime"])
        status = CameraStatus.OK

        (mode, binning, top, left, width, height) = self._get_readout_mode_info(
            image_request["binning"], image_request["window"]
        )
        bin_factor = self._binning_factors[binning]

        acq = choose_acquisition_mode(
            self["acquisition_mode"], int(image_request["frames"]), exptime_s, height
        )
        # a frame staged by an aborted request must not leak into this one
        self._pending_stream_frame = None

        if acq == "stream":
            return self._expose_stream(
                image_request, exptime_s, bin_factor, (left, top, width, height)
            )

        # a stream left over from an aborted request must not outlive it
        if self.drv.stream_active:
            self.drv.end_stream()

        self.drv.start_exposure(
            exptime_s,
            bin_factor=bin_factor,
            roi=(left, top, width, height),
        )

        self._last_frame_start = dt.datetime.now(dt.UTC).replace(tzinfo=None)

        t = 0.0
        while t < exptime_s:
            if self.abort.is_set():
                status = CameraStatus.ABORTED
                self.drv.cancel_exposure()
                break
            time.sleep(0.1)
            t += 0.1

        self.expose_complete(image_request, status)

    def _expose_stream(self, image_request, exptime_s, bin_factor, roi):
        # one stream per request: keying on the request object (not just the
        # geometry) retires any stream an aborted request left behind
        if self._stream_owner is not image_request or not self.drv.stream_matches(
            exptime_s, bin_factor, roi
        ):
            self.drv.begin_stream(
                exptime_s,
                bin_factor=bin_factor,
                roi=roi,
                queue_length=int(self["stream_queue_length"]),
            )
            self._stream_owner = image_request
            self._stream_frames_left = int(image_request["frames"])

        # first frame of a fresh stream arrives after 3 x exptime (2-deep
        # SDK pipeline); later ones after ~1 x
        frame = self.drv.next_stream_frame(
            3.0 * exptime_s + 30.0, abort_event=self.abort
        )
        if frame is None:  # aborted
            self.drv.end_stream()
            self._stream_owner = None
            self.expose_complete(image_request, CameraStatus.ABORTED)
            return

        self._pending_stream_frame = frame
        # integration start estimated from arrival; the constant transfer
        # latency is not yet calibrated out (DATEARR keeps the raw arrival)
        self._last_frame_start = dt.datetime.fromtimestamp(
            frame.arrival_wall - exptime_s, dt.UTC
        ).replace(tzinfo=None)
        self.expose_complete(image_request, CameraStatus.OK)

    def _readout(self, image_request):
        (mode, binning, top, left, width, height) = self._get_readout_mode_info(
            image_request["binning"], image_request["window"]
        )

        self.readout_begin(image_request)

        frame = self._pending_stream_frame
        self._pending_stream_frame = None
        if frame is not None:
            img = frame.data
            period = self.drv.stream_period()
            image_request.headers += [
                ("ACQMODE", "STREAM", "acquisition mode"),
                ("FRAMEIDX", frame.index, "frame index within the stream"),
                (
                    "DATEARR",
                    dt.datetime.fromtimestamp(frame.arrival_wall, dt.UTC)
                    .replace(tzinfo=None)
                    .isoformat(),
                    "frame arrival time (UTC)",
                ),
                (
                    "FRMPER",
                    round(period, 6) if period is not None else 0.0,
                    "stream frame period fitted from arrivals [s]",
                ),
                ("NDROP", self.drv.stream_dropped, "stream frames dropped so far"),
            ]
        else:
            image_request.headers += [("ACQMODE", "SINGLE", "acquisition mode")]
            try:
                img = self.drv.start_readout(mode.mode, top, left, width, height)
            except Exception:
                self.log.exception("Error during readout")
                self.readout_complete(None, CameraStatus.ABORTED)
                return None

        image = self._save_image(
            image_request,
            img,
            {
                "frame_start_time": self._last_frame_start,
                "frame_temperature": self.get_temperature(),
                "binning_factor": self._binning_factors[binning],
            },
        )

        if frame is not None:
            self._stream_frames_left -= 1
            if self._stream_frames_left <= 0:
                self.drv.end_stream()
                self._stream_owner = None

        self.readout_complete(image.url(), CameraStatus.OK)
        return image
