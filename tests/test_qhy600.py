# SPDX-FileCopyrightText: 2025-present William Schoenell <wschoenell@gmail.com>
# SPDX-License-Identifier: GPL-2.0-or-later
"""Hardware-free tests for the QHY600 camera plugin.

The driver ships a mock QHY SDK (``fake: True``), so the full instrument —
lifecycle, cooling, readout-mode metadata — can be exercised without a camera
or the QHYCCD SDK installed. The interface-level test runs the instrument
inside a real chimera ``Manager``, proxied over the bus, exactly as chimera
would run it.
"""

import socket
import threading
import time

import pytest
from chimera.core.bus import Bus
from chimera.core.manager import Manager
from chimera.core.site import Site

from chimera_qhy.instruments.qhy600 import QHY600
from chimera_qhy.instruments.qhy600mdriver import QHY600MDriver
from chimera_qhy.instruments.qhy600sdk_mock import QhyCcdSdkMock


def test_modules_import_and_instantiate_hardware_free():
    cam = QHY600()
    assert cam["device"] == "USB"
    assert cam["fake"] is False
    assert cam["ccd_width"] == 9600


def test_mock_driver_open_close():
    import logging

    drv = QHY600MDriver(
        logging.getLogger("test"),
        sdk_library_path=None,
        readout_mode_index=0,
        gain=10.0,
        use_mock_sdk=True,
    )
    drv.open()
    assert isinstance(drv._sdk, QhyCcdSdkMock)
    assert drv.has_cooler() is True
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
        "lna",
        {
            "name": "LNA",
            "latitude": "-22 32 04",
            "longitude": "-45 34 57",
            "altitude": "1864",
        },
        start=True,
    )
    cam = manager.add_class(QHY600, "qhy", {"fake": True}, start=True)
    yield cam
    manager.shutdown()
    # also stop the bus: its queue workers are non-daemon threads and would
    # otherwise block interpreter exit
    bus.shutdown()


def test_interface_information(camera):
    assert camera.get_physical_size() == (9600, 6422)
    assert camera.get_pixel_size() == (3.76, 3.76)
    assert camera.get_overscan_size() == (0, 0)
    assert set(camera.get_binnings()) == {"1x1", "2x2", "3x3", "4x4"}
    modes = camera.get_readout_modes()
    assert len(modes) == 1


def test_interface_cooling(camera):
    from chimera.interfaces.camera import CameraFeature

    assert camera.supports(CameraFeature.TEMPERATURE_CONTROL) is True
    camera.start_cooling(-10.0)
    assert camera.is_cooling() is True
    assert camera.get_set_point() == -10.0
    temp = camera.get_temperature()
    assert isinstance(temp, float)
    camera.stop_cooling()
    assert camera.is_cooling() is False


def test_interface_not_exposing(camera):
    assert camera.is_exposing() is False
