# SPDX-FileCopyrightText: 2025-present William Schoenell <wschoenell@gmail.com>
# SPDX-License-Identifier: GPL-2.0-or-later
"""Stream (live/video) acquisition tests, hardware-free via the mock SDK.

The mock reproduces the measured live-mode behaviour — a 2-integration
pipeline discard (first frame = 3 x exptime) and a free-running period of
max(exptime, floor) — so these exercise the same sequencing the real SDK
imposes: switch-into-live ordering, reader thread, per-request stream
lifecycle, and the auto mode-selection rule.
"""

import logging
import socket
import threading
import time

import pytest
from astropy.io import fits
from chimera.core.bus import Bus
from chimera.core.manager import Manager
from chimera.core.site import Site

from chimera_qhy.instruments.qhy600 import QHY600, choose_acquisition_mode
from chimera_qhy.instruments.qhy600mdriver import QHY600MDriver
from chimera_qhy.instruments.qhy600sdk import StreamMode


@pytest.mark.parametrize(
    "configured,frames,exptime,rows,expected",
    [
        # config wins outright
        ("single", 100, 0.1, 6422, "single"),
        # a stream never serves a lone frame (3 x exptime pipeline cost)
        ("stream", 1, 600.0, 6422, "single"),
        ("stream", 2, 600.0, 6422, "stream"),
        # auto: 2*texp + 3.8 < N * dead_single(rows)
        ("auto", 100, 2.0, 6422, "stream"),  # occultation burst
        ("auto", 15, 3.0, 6422, "stream"),  # focus sweep
        ("auto", 3, 300.0, 6422, "single"),  # long-exposure science
        ("auto", 1, 0.1, 6422, "single"),
        ("auto", 3, 0.1, 512, "single"),  # small window, few frames
        ("auto", 10, 0.1, 1000, "stream"),
    ],
)
def test_choose_acquisition_mode(configured, frames, exptime, rows, expected):
    assert choose_acquisition_mode(configured, frames, exptime, rows) == expected


def test_choose_acquisition_mode_rejects_unknown():
    with pytest.raises(ValueError):
        choose_acquisition_mode("video", 10, 1.0, 1000)


def test_driver_stream_lifecycle():
    drv = QHY600MDriver(
        logging.getLogger("test"), readout_mode_index=0, gain=10.0, use_mock_sdk=True
    )
    drv.open()
    try:
        drv.begin_stream(0.02, bin_factor=1, roi=(0, 0, 256, 256), queue_length=8)
        assert drv.stream_active
        frames = [drv.next_stream_frame(10.0) for _ in range(3)]
        assert [f.index for f in frames] == [0, 1, 2]
        assert all(f.data.shape == (256, 256) for f in frames)
        # arrivals are strictly ordered and the first paid the pipeline delay
        assert frames[0].arrival_mono < frames[1].arrival_mono
        drv.end_stream()
        assert not drv.stream_active
        # live mode left, single-frame restored: a plain exposure must work
        drv.start_exposure(0.01, bin_factor=1, roi=(0, 0, 128, 128))
        img = drv.start_readout(0, 0, 0, 128, 128)
        assert img.shape == (128, 128)
    finally:
        drv.close()


def test_driver_stream_abort_returns_none():
    drv = QHY600MDriver(
        logging.getLogger("test"), readout_mode_index=0, gain=10.0, use_mock_sdk=True
    )
    drv.open()
    try:
        drv.begin_stream(5.0, bin_factor=1, roi=(0, 0, 64, 64))
        abort = threading.Event()
        abort.set()
        assert drv.next_stream_frame(30.0, abort_event=abort) is None
    finally:
        drv.close()


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture(scope="module")
def camera():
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
        QHY600, "qhy", {"fake": True, "acquisition_mode": "auto"}, start=True
    )
    yield cam
    manager.shutdown()
    bus.shutdown()


def _headers(url):
    path = url.split(",")[0].removeprefix("file://")
    with fits.open(path) as hdul:
        return dict(hdul[0].header)


def test_expose_multi_frame_uses_stream(camera, tmp_path):
    urls = camera.expose(
        frames=5,
        exptime=0.02,
        window="1:256,1:256",
        filename=str(tmp_path / "stream.fits"),
        wait_dome=False,
    )
    assert len(urls) == 5
    headers = [_headers(u) for u in urls]
    assert [h["ACQMODE"] for h in headers] == ["STREAM"] * 5
    assert [h["FRAMEIDX"] for h in headers] == list(range(5))
    assert all("DATEARR" in h and "DATE-OBS" in h for h in headers)
    assert all(h["NDROP"] == 0 for h in headers)


def test_expose_single_frame_stays_single(camera, tmp_path):
    urls = camera.expose(
        frames=1,
        exptime=0.02,
        window="1:256,1:256",
        filename=str(tmp_path / "single.fits"),
        wait_dome=False,
    )
    assert len(urls) == 1
    assert _headers(urls[0])["ACQMODE"] == "SINGLE"


def test_stream_ends_after_request():
    """The stream must not outlive its request (heat, and known camera state)."""
    drv = QHY600MDriver(
        logging.getLogger("test"), readout_mode_index=0, gain=10.0, use_mock_sdk=True
    )
    drv.open()
    try:
        drv.begin_stream(0.02, bin_factor=1, roi=(0, 0, 64, 64))
        drv.next_stream_frame(10.0)
        drv.end_stream()
        assert drv._sdk._cams[drv.state.camera_handle].stream_mode is (
            StreamMode.SINGLE_FRAME
        )
    finally:
        drv.close()
