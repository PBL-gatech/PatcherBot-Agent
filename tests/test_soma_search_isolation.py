"""Regression checks for the native Hunt Search bridge; all inference and devices are fakes."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from patcherbot.controller.phases.hunt_cell import HuntCellPhase
from patcherbot.deepLearning.soma_runtime import pidnet_search_policy as policy
from patcherbot.devices.manipulator.helpers.CellDetectHelper import CellDetectHelper
from patcherbot.devices.manipulator.helpers.Searcher import Searcher


def frames():
    return [np.broadcast_to(np.uint8(i), policy.NATIVE_SHAPE) for i in range(10)]


@pytest.fixture
def service(monkeypatch):
    routed = []
    active = []
    @contextmanager
    def burst():
        active.append(True)
        try:
            yield
        finally:
            active.pop()

    class Worker:
        def __init__(self):
            self.closed = False
            self.fail = False
            self.batches = []

        def detect_cells_batch(self, images, *, include_boxes):
            assert include_boxes
            ids = [int(image[0, 0]) for image in images]
            self.batches.append((ids, bool(active)))
            if self.fail:
                raise RuntimeError("deliberate transfer failure")
            return [[(i, i, .25, (i, i, i + 1, i + 1))] for i in ids]

        def close(self):
            self.closed = True

    def create():
        worker = Worker()
        routed.append(worker)
        return worker

    selected = policy.HuntSearch()
    monkeypatch.setattr(policy, "_create_worker", create)
    monkeypatch.setattr(policy, "pidnet_search_burst", burst)
    monkeypatch.setattr(policy, "shared_search", lambda: selected)
    monkeypatch.setattr(policy, "selected", lambda: True)
    yield routed, selected, active
    selected.close()


def test_selected_preload_exact_order_and_cleanup(service):
    created, selected, active = service
    helper = CellDetectHelper(None)
    helper._ensure_detector = Mock(side_effect=AssertionError("duplicate detector"))
    helper.preload_hunt_search()
    helper.preload_hunt_search()
    images = frames()
    results = helper.detect_search_batch(images, soma_active=True)
    assert len(created) == 1
    assert created[0].batches == [([0]*10, False), (list(range(10)), True)]
    assert [row[0][0] for row in results] == list(range(10))
    assert not active
    selected.close()
    selected.close()
    assert created[0].closed


def test_failed_request_clears_gating_and_rebuilds(service):
    created, selected, active = service
    helper = CellDetectHelper(None)
    helper.preload_hunt_search()
    created[0].fail = True
    with pytest.raises(RuntimeError, match="deliberate transfer failure"):
        helper.detect_search_batch(frames(), soma_active=True)
    assert created[0].closed and selected.worker is None and not active
    assert len(helper.detect_search_batch(frames(), soma_active=True)) == 10
    assert len(created) == 2 and not active


@pytest.mark.parametrize("soma_active,count,enabled,expects_gate", [
    (False,10,True,False),(True,9,True,False),(True,10,False,True)])
def test_other_cases_keep_conventional_batch(service,monkeypatch,soma_active,count,enabled,expects_gate):
    created, _, active = service
    monkeypatch.setattr(policy,"selected",lambda:enabled)
    helper = CellDetectHelper(None)
    images = frames()[:count]
    def normal(received, *, include_boxes):
        assert received is images and include_boxes and bool(active) == expects_gate
        return [[] for _ in images]
    helper.cellDetector = SimpleNamespace(detect_cells_batch=normal)
    assert helper.detect_search_batch(images,soma_active=soma_active) == [[] for _ in images]
    assert not created and not active


def test_unsupported_geometry_keeps_original_data_and_gate(service):
    created, _, active = service
    images = [np.zeros((648, 648),np.uint8)] * 10
    helper = CellDetectHelper(None)
    def normal(original, *, include_boxes):
        assert original is images and include_boxes and active
        return [[] for _ in original]
    helper.cellDetector = SimpleNamespace(detect_cells_batch=normal)
    assert helper.detect_search_batch(images,soma_active=True) == [[] for _ in images]
    assert not created and not active


def test_missing_optional_runtime_and_legacy_partial_preserve_outputs(monkeypatch):
    helper = CellDetectHelper(None)
    monkeypatch.setattr(helper, "_hunt_search_policy", lambda:None)
    answer = tuple(range(10))
    helper.cellDetector = Mock()
    helper.cellDetector.detect_cells_batch.return_value = answer
    images = frames()
    helper.preload_hunt_search()
    assert helper.detect_search_batch(images,soma_active=True) is answer
    helper.cellDetector.detect_cells_batch.assert_called_once_with(images,include_boxes=True)


def test_actual_search_dispatches_captured_images_in_acquisition_order(monkeypatch):
    import importlib
    module=importlib.import_module(Searcher.__module__)
    monkeypatch.setattr(module,"capture_checkpoint",lambda phase:True)
    helper = Mock(spec=CellDetectHelper)
    helper.detect_search_batch.side_effect=lambda images, *, soma_active:[[] for _ in images]
    phase=SimpleNamespace(stage=SimpleNamespace(cellDetectHelper=helper),soma_session=object())
    search=Searcher(None,None,None,None)
    captures=frames()
    monkeypatch.setattr(search,"_capture_step",lambda phase,depth,seen:{"cell_reference_frame":captures[depth]})
    monkeypatch.setattr(search,"_step_cell",lambda *args:None)
    assert search.search_steps(phase,range(10)) == "not_found"
    rows=helper.detect_search_batch.call_args
    assert rows.kwargs == {"soma_active":True}
    assert all(x is y for x,y in zip(rows.args[0],captures))
    helper._ensure_detector.assert_not_called()
