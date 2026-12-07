from unittest.mock import Mock

import pytest

import patcherbot.controller


def test_panda_013_default_and_repeated_recording_skip_broken_descriptor(monkeypatch):
    import importlib
    from patcherbot.devices.camera import pco_panda
    vendor = importlib.import_module("pco.camera")
    sdk, rec = Mock(), Mock()
    sdk.open_camera_ex.return_value = {"error": 0}
    sdk.get_camera_name.return_value = {"camera name": "pco.panda 4.2"}
    sdk.get_recording_state.return_value = {"recording state": "on"}
    sdk.get_camera_type.return_value = {"serial number": 17}
    sdk.get_camera_description.side_effect = AssertionError("Unsafe pco 0.1.3 camera descriptor requested")
    sdk.get_roi.return_value = dict(x0=385, y0=385, x1=1664, y1=1664)
    sdk.get_sizes.return_value = dict(x=1280, y=1280)
    rec.recorder_handle.value = None
    rec.create.return_value = {"maximum available images": 40}
    monkeypatch.setattr(pco_panda, "version", lambda package:"0.1.3")
    monkeypatch.setattr(vendor, "sdk", lambda **kwargs:sdk)
    monkeypatch.setattr(vendor, "recorder", lambda *a, **k:rec)
    cam=pco_panda.PandaCamera(interface="USB 3.0")
    assert str(cam) == "pco.panda 4.2, serial: 17"
    sdk.set_metadata_mode.assert_called_once_with("on")
    for _ in range(2):
        cam.record(10,"ring buffer")
        assert cam._Camera__roi == sdk.get_roi.return_value
        assert cam._Camera__number_of_images == 10
        rec.recorder_handle.value = 1
    assert rec.init.call_count==rec.start_record.call_count==2
    assert rec.stop_record.call_count==rec.delete.call_count==1
    sdk.get_camera_description.assert_not_called()
    sdk.get_sizes.return_value = dict(x=640,y=320)
    with pytest.raises(RuntimeError,match="Armed Panda"):
        cam.record(10,"ring buffer")
    assert rec.create.call_count==2


def test_other_binding_version_uses_vendor_recorder(monkeypatch):
    import pco
    from patcherbot.devices.camera import pco_panda
    cam=pco_panda.PandaCamera.__new__(pco_panda.PandaCamera)
    monkeypatch.setattr(pco_panda,"version",lambda package:"2.1.2")
    vendor=Mock(return_value="vendor")
    monkeypatch.setattr(pco.Camera,"record",vendor)
    assert cam.record(10,"ring buffer")=="vendor"
    vendor.assert_called_once_with(10,"ring buffer")
