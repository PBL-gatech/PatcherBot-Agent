"""Causal soma decisions shared by the camera worker, Hunt Shift and hardware replay."""
from collections import OrderedDict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from threading import Condition, Lock, Thread
import json
import logging
import math
import time

import numpy as np


_load_lock = Lock()


@lru_cache(maxsize=2)
def _torch_inference(device, path, model_sha256):
    """Keep fixed buffers and CUDA graphs alive across Hunts; the backend serializes scratch access."""
    import torch
    from patcherbot.deepLearning.soma_runtime.fast_soma import infer_fast, prime_fast_cuda

    net = torch.jit.load(str(path), map_location=device).eval()

    def infer(gray, box):
        return infer_fast(net, gray, box)

    backend = "cpu"
    if device.type == "cuda":
        net.to(memory_format=torch.channels_last)
        prime_fast_cuda(net)
        backend = "cuda_graph"
        try:
            from patcherbot.deepLearning.soma_runtime.gpu_soma import prepare_native_cuda
            infer = prepare_native_cuda(net)
            backend = "native_cuda"
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            logging.getLogger(__name__).warning("Native soma encoder unavailable; using CPU features and CUDA graph: %s", error)
    return infer, backend



@lru_cache(maxsize=2)
def _load_inference(device, path, model_sha256):
    manifest=path.with_name("manifest.json")
    if device.type=="cuda" and manifest.exists():
        try:
            profile=json.loads(manifest.read_bytes()).get("accelerator",{})
            if profile.get("name")=="tensorrt_fp32" and profile.get("checkpoint_sha256")==model_sha256:
                from .soma_runtime.tensorrt_soma import prepare_tensorrt
                root=Path(profile["runtime_root"])
                plan=root/"engines"/(profile["model"]+"_fp32.engine")
                if sha256(plan.read_bytes()).hexdigest()!=profile["engine_sha256"]:
                    raise ValueError("Soma TensorRT engine fingerprint differs")
                priority = profile.get("replay_priority")
                native=prepare_tensorrt(profile["model"],"fp32",root,device,profile.get("sparse",False),priority)
                fields = {(1280, 1280): native}
                if profile.get("native_512") and profile["model"] == "original160":
                    from .soma_runtime.subfield_soma import NativeSubfieldSoma
                    narrow = NativeSubfieldSoma(native.net, 512, device=device,replay_priority=priority)
                    # Both captured graphs use the same TensorRT execution context and bindings.
                    narrow.lock = native.lock
                    fields[(512, 512)] = narrow

                def infer(gray, box):
                    runner = fields.get(gray.shape)
                    if runner is None:
                        runner, _ = _torch_inference(device, path, model_sha256)
                    return runner(gray, box)
                return infer,"tensorrt_fp32_sparse" if profile.get("sparse") else "tensorrt_fp32"
        except (ImportError,KeyError,OSError,RuntimeError,ValueError) as error:
            logging.getLogger(__name__).warning("Soma TensorRT unavailable; loading the matching TorchScript: %s",error)
    return _torch_inference(device,path,model_sha256)


def load_tracker(detector=None, device=None):
    """Share immutable weights, while creating a new association history for every selected soma."""
    from patcherbot.deepLearning.soma_runtime.live_soma_tracker import LiveSomaTracker

    path = Path(__file__).with_name("soma_runtime") / "selected.ts"
    manifest_path = path.with_name("manifest.json")
    settings = json.loads(manifest_path.read_bytes()) if manifest_path.exists() else {}
    selected = settings.get("inference_device") if device is None else device
    intel = selected in ("intel", "intel_openvino_fp32")
    watchdog = selected in ("watchdog", "hybrid_rtx_intel_watchdog")
    hybrid = selected in ("hybrid", "hybrid_rtx_intel_search") or watchdog
    with _load_lock:
        digest = sha256(path.read_bytes()).hexdigest()
        if intel:
            from .soma_runtime.intel_service import selected_runner
            infer = selected_runner(manifest_path, settings, digest)
            backend = "intel_openvino_fp32"
        else:
            import torch
            if hybrid:
                device = "cuda"
            device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
            if device.type == "cuda" and device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
            infer, backend = _load_inference(device, path, digest)
            if hybrid:
                from .soma_runtime.hybrid_soma import shared_hybrid
                from .soma_runtime.intel_service import selected_runner
                intel_runner = selected_runner(manifest_path, settings, digest)
                if watchdog:
                    from .soma_runtime.watchdog_soma import shared_watchdog
                    infer = shared_watchdog(infer, intel_runner)
                    backend += "_intel_watchdog"
                else:
                    infer = shared_hybrid(infer, intel_runner)
                    backend += "_intel_search"
    if settings.get("tracking_mode") == "pipelined_contour":
        from .soma_runtime.pipelined_contour import PipelinedContourTracker
        tracker = PipelinedContourTracker(infer, detector=detector,
                                       async_foreground_anchor=settings.get("async_foreground_anchor") is True)
        backend += "_pipelined_contour"
    elif settings.get("tracking_mode") == "verified_contour":
        from .soma_runtime.verified_contour import VerifiedContourTracker
        tracker = VerifiedContourTracker(infer, detector=detector)
        backend += "_verified_contour"
    else:
        tracker = LiveSomaTracker(infer, detector=detector)
    tracker.inference_runner = infer
    tracker.inference_backend = backend
    tracker.model_sha256 = digest
    if intel or hybrid:
        tracker.inference_healthy = infer.healthy
    tracker.target_policy = settings.get("target_policy")
    return tracker


@lru_cache(maxsize=2)
def _warm_native_runner(infer):
    # Exercise the exact cached native path once. The dummy result never enters a tracker or camera.
    infer(np.zeros((1280, 1280), dtype=np.uint8), (540, 540, 740, 740))


def preload_soma_for_config(config):
    if (getattr(config, "mode", None) != "Adaptive" or not getattr(config, "hunt_soma_tracking", False)
            or not getattr(config, "hunt_soma_preload", False)):
        return None
    started = time.perf_counter()
    tracker = load_tracker()
    try:
        with _load_lock:
            _warm_native_runner(getattr(tracker, "inference_runner", tracker.infer))
            health = getattr(tracker, "inference_healthy", None)
            if health is not None and not health():
                raise RuntimeError("Soma inference worker failed during preload")
        return dict(backend=tracker.inference_backend, model_sha256=tracker.model_sha256,
                    ready_ms=1000*(time.perf_counter()-started))
    finally:
        tracker.close()


def _hold(reason, **fields):
    return dict(fields, status="hold", reason=reason, xy=None, optical_eligible_xy=None)


def _inside(result):
    point, origin, mask = (result.get(key) for key in ("xy", "origin_xy", "mask"))
    if point is None or origin is None or mask is None:
        return False
    local = np.asarray(point, dtype=float) - origin
    if local.shape != (2,) or not np.isfinite(local).all():
        return False
    x, y = np.rint(local).astype(int)
    return 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and bool(mask[y, x])


def _timing_fields(frame_id, timing):
    timing = dict(timing or {})
    if timing.get("clock") != "perf_counter":
        # Search snapshots retain legacy monotonic timestamps for their other consumers.
        # Historical images without a QPC pair can seed appearance but cannot authorize motion.
        timing = dict(timing, acquired_at=timing.get("acquired_qpc"),
                      retrieval_started_at=timing.get("retrieval_qpc"),
                      available_at=timing.get("available_qpc"), clock="perf_counter")
    acquired = timing.get("acquired_at")
    basis = "acquired_at" if acquired is not None else "retrieval_started_at"
    def number(key):
        try:
            return float(timing[key])
        except (KeyError, TypeError, ValueError):
            return None

    return dict(frame_id=int(frame_id), timing=timing, timestamp_basis=timing.get("timestamp_basis"),
                age_basis=basis, evidence_at=number(basis), available_at=number("available_at"))


class SomaTrackingSession:
    """One selected soma for one Hunt. Camera callbacks exchange references, never run inference."""

    def __init__(self, tracker=None, *, detector=None, device=None, max_age_s=0.033, clock=time.perf_counter):
        if not math.isfinite(max_age_s) or max_age_s <= 0:
            raise ValueError("Soma decision age must be finite and positive")
        from patcherbot.deepLearning.soma_runtime.soma_contrast_guard import SomaContrastGuard

        self.tracker = tracker if tracker is not None else load_tracker(detector, device)
        self._interior = None
        if getattr(self.tracker, "target_policy", None) == "anchored_interior_v1":
            from .soma_runtime.anchored_target import AnchoredInteriorTarget
            self._interior = AnchoredInteriorTarget()
        self._contrast = SomaContrastGuard(.70)
        self._contrast_frame = None
        self.max_age_s, self.clock = max_age_s, clock
        self._state, self._processing = Condition(), Lock()
        self._camera = self._worker = self._pending = None
        self._closed = self._moving = self._seeded = False
        self._roi_lease = self._roi_tracker = None
        self._roi_disabled = False
        self._reserved = None
        self._last_id = -1
        self._evidence_by_frame = OrderedDict()
        self._expected_xy = None
        self._settled_at = float("-inf")
        self._latest = _hold("awaiting accepted Search box")
        self._callback = self.offer_frame
        self.offered = self.replaced = self.processed = 0

    @property
    def seeded(self):
        with self._state:
            return self._seeded

    def start(self, camera):
        profile = getattr(camera, "soma_shift_roi_profile", None)
        prime_roi = getattr(self.tracker, "prime_roi", None)
        if profile and prime_roi is not None:
            try:
                prime_roi(int(profile["side"]))
            except (KeyError, OSError, ValueError, RuntimeError) as error:
                self._roi_disabled = True
                logging.getLogger(__name__).warning("Private Shift backend unavailable; using full field: %s", error)
        with self._state:
            if self._closed or self._worker is not None:
                raise RuntimeError("Soma camera session is closed or already running")
            self._worker = Thread(target=self._run, name="HuntSomaFrames", daemon=True)
            self._worker.start()
            self._camera = camera
        try:
            camera.subscribe_soma_frames(self._callback)
        except Exception:
            self.close()
            raise

    def offer_frame(self, frame_id, gray, timing):
        """Camera owns immutable image storage for the lifetime of the queued reference."""
        with self._state:
            if self._closed or self._moving:
                return
            if self._pending is not None and frame_id <= self._pending[0]:
                return
            self.offered += 1
            self.replaced += int(self._pending is not None)
            self._pending = (frame_id, gray, timing)
            self._state.notify_all()

    def _run(self):
        from .soma_runtime.pco_event import CapturePriority

        priority = CapturePriority()
        try:
            self._consume_frames()
        finally:
            priority.close()

    def _consume_frames(self):
        while True:
            with self._state:
                self._state.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                frame = self._pending
                self._pending = None
            try:
                self.process_frame(*frame)
            except Exception as error:
                with self._state:
                    if not self._closed and frame[0] >= self._last_id:
                        self._latest = _hold(f"frame processing failed: {error}", frame_id=frame[0])
                        self._state.notify_all()

    def _age_checked(self, result, not_before=None, require_acquisition=False, require_optical=False):
        health = getattr(self.tracker, "inference_healthy", None)
        if health is not None and not health():
            return _hold("soma inference worker unavailable", **_details(result))
        lease = result.get("roi_lease")
        if lease is not None and (lease is not self._roi_lease or not lease.eligible()):
            return _hold("private Shift field revoked", **_details(result))
        evidence, available = result.get("evidence_at"), result.get("available_at")
        now = self.clock()
        if result["status"] != "target":
            if evidence is not None and math.isfinite(evidence) and evidence <= now:
                return dict(result, age_s=now - evidence)
            return dict(result)
        if (evidence is None or available is None or not math.isfinite(evidence) or
                not math.isfinite(available) or evidence > available or available > now):
            return _hold("invalid monotonic camera timing", **_details(result))
        age = now - evidence
        if require_acquisition and result["age_basis"] != "acquired_at":
            return _hold("camera exposure age unbounded", age_s=age, **_details(result))
        if age > self.max_age_s:
            return _hold("stale camera frame", age_s=age, **_details(result))
        if not_before is not None and evidence < not_before:
            return _hold("awaiting post-settle frame", age_s=age, **_details(result))
        if not _inside(result):
            return _hold("target outside current soma outline", **_details(result))
        if require_optical and result.get("optical_eligible_xy") is None:
            return _hold(result.get("contrast_reason", "optical evidence unavailable"),
                         visual_xy=result["xy"], contrast_ratio=result.get("contrast_ratio"),
                         age_s=age, **_details(result))
        return dict(result, age_s=age)

    def decision(self, *, not_before=None, require_acquisition=False, require_optical=False):
        """Current image-supported native XY, or HOLD; age uses measured acquisition or host retrieval."""
        with self._state:
            return self._age_checked(self._latest, not_before, require_acquisition, require_optical)

    def try_shift_roi(self, settled, stationary):
        """Use only recent post-settle wide identity as a locator. A new private exposure must authorize XY."""
        camera = self._camera
        if self._roi_disabled or camera is None or not getattr(camera, "soma_shift_roi_profile", None):
            return False
        with self._processing:
            with self._state:
                value = self._latest
                stamp = value.get("evidence_at")
                if (self._roi_lease is not None or self._closed or self._moving or not self._seeded
                        or value.get("status") != "target" or stamp is None
                        or not settled <= stamp <= self.clock() <= stamp+.25
                        or value.get("age_basis") != "acquired_at" or value.get("optical_eligible_xy") is None
                        or not _inside(value) or self.tracker.anchor is None):
                    return False
            # Snapshotting an isolated tracker can involve IPC. Keep the acquisition mailbox available.
            lease = None
            try:
                source = self.tracker
                snapshot = getattr(source, "snapshot_for_roi", None)
                if snapshot is not None:
                    source = snapshot()
                if source is None or not hasattr(source, "bank") or getattr(source, "holds", True):
                    return False
                lease = camera.open_shift_roi(self._callback, source.anchor, stationary)
                if lease is None:
                    return False
                from .soma_roi_tracker import ShiftRoiTracker
                local = ShiftRoiTracker(source, lease)
            except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
                if lease is not None:
                    lease.cancel()
                self._roi_disabled = True
                logging.getLogger(__name__).warning("Private Shift initialization unavailable; using full field: %s", error)
                return False
            with self._state:
                if self._closed or self._moving or self.clock() > stamp+.25:
                    lease.cancel()
                    return False
                self._roi_tracker, self._roi_lease = local, lease
                self._latest = _hold("awaiting measured private Shift field", frame_id=value["frame_id"])
            return True

    def cancel_shift_roi(self):
        with self._state:
            if self._roi_lease is not None:
                self._roi_lease.cancel()
                self._roi_lease = self._roi_tracker = None

    def point_for_frame(self, frame_id):
        """Associate a subsequent PIDNet box only with image support on its exact Search frame."""
        with self._state:
            entry = self._evidence_by_frame.get(frame_id)
            return None if entry is None else entry[0]

    def confirm_search(self, frame_id):
        """Update contrast only from a later independently accepted PIDNet box on its own tracked frame."""
        with self._processing, self._state:
            entry = self._evidence_by_frame.get(frame_id)
            if (self._closed or self._moving or entry is None or
                    (self._contrast_frame is not None and frame_id <= self._contrast_frame)):
                return False
            if not self._contrast.confirm_value(entry[1], same_cell_confirmed=True):
                return False
            self._contrast_frame = frame_id
            self._latest = dict(self._latest, optical_eligible_xy=None,
                                contrast_reason="awaiting post-confirmation frame")
            self._state.notify_all()
            return True

    def _optical_result(self, gray, visual):
        from patcherbot.deepLearning.soma_runtime.soma_contrast_guard import soma_contrast

        optical = self._contrast.evaluate(gray, visual)
        if visual["status"] == "target" and self._contrast.reference is None:
            # Save this scalar for a later, independent Search acceptance on this exact image.
            optical["contrast"] = soma_contrast(gray, visual.get("mask"), visual.get("origin_xy"))
        return dict(visual, **optical)

    def wait_for_change(self, previous_frame, timeout_s):
        with self._state:
            self._state.wait_for(lambda: self._closed or self._latest.get("frame_id") != previous_frame,
                                 timeout=timeout_s)

    def _publish(self, result, fields):
        if self._interior is not None:
            result = self._interior.apply(result, fields.get("roi_lease"))
        result = dict(result, **fields, processed_at=self.clock())
        with self._state:
            if not self._closed:
                self._latest = result
                if result["status"] == "target" and "roi_lease" not in result and _inside(result):
                    self._evidence_by_frame[result["frame_id"]] = (result["xy"], result.get("contrast"))
                    if len(self._evidence_by_frame) > 512:
                        self._evidence_by_frame.popitem(last=False)
                self.processed += 1
                self._state.notify_all()
            return self._age_checked(self._latest)

    def seed(self, frame_id, gray, box_xyxy, timing, *, image_delta_xy=None):
        """Initialize from an exact accepted Search image. Historical seeds can anchor fresh updates."""
        fields = _timing_fields(frame_id, timing)
        with self._processing:
            with self._state:
                if self._closed or self._moving:
                    return dict(self._latest)
                self._seeded = False
                self._pending = None
                self._evidence_by_frame.clear()
                self._latest = _hold("initializing accepted Search box")
            if self._interior is not None:
                self._interior.reset()
            self._contrast.reset()
            self._contrast_frame = None
            stamp = fields["evidence_at"]
            opts = {"stamp": stamp if stamp is not None else float("-inf")} if getattr(self.tracker, "uses_capture_timestamps", False) else {}
            result = self.tracker.start(gray, box_xyxy, frame_id=frame_id, **opts)
            if result["status"] == "target":
                center = (np.asarray(box_xyxy[:2]) + box_xyxy[2:]) / 2
                if not _inside(result) or not (_inside(dict(result, xy=center)) or
                        np.all(np.asarray(result["xy"]) >= box_xyxy[:2]) and
                        np.all(np.asarray(result["xy"]) < box_xyxy[2:])):
                    self.tracker.reset()
                    result = _hold("outline does not support accepted Search box")
            if self._contrast.confirm(gray, result, same_cell_confirmed=True):
                self._contrast_frame = frame_id
            result = self._optical_result(gray, result)
            with self._state:
                self._seeded = result["status"] == "target"
                self._last_id = int(frame_id)
                self._expected_xy = (np.asarray(self.tracker.anchor) + np.asarray(image_delta_xy)
                                     if self._seeded and image_delta_xy is not None else None)
            return self._publish(result, fields)

    def process_frame(self, frame_id, gray, timing):
        """Synchronous native frame update used both in the live mailbox worker and rig verification."""
        fields = _timing_fields(frame_id, timing)
        with self._processing:
            with self._state:
                if self._closed or self._moving:
                    return _hold(self._latest["reason"], processed_at=self.clock(), **fields)
                if frame_id <= self._last_id:
                    return _hold("out-of-order frame", processed_at=self.clock(), **fields)
                self._last_id = int(frame_id)
                seeded = self._seeded
            if not seeded:
                return self._publish(_hold("awaiting accepted Search box"), fields)
            evidence, available = fields["evidence_at"], fields["available_at"]
            now = self.clock()
            if (evidence is None or available is None or not math.isfinite(evidence) or
                    not math.isfinite(available) or not evidence <= available <= now):
                result = _hold("invalid monotonic camera timing")
            elif evidence < self._settled_at:
                result = _hold("awaiting post-settle frame")
            elif now - evidence > self.max_age_s:
                result = _hold("stale camera frame", age_s=now - evidence)
            else:
                if timing.get("field_kind") == "stationary_shift_roi":
                    lease = timing.get("roi_lease")
                    roi_tracker = self._roi_tracker
                    if (lease is None or lease is not self._roi_lease or roi_tracker is None
                            or timing.get("native_xyxy") != lease.geometry.rect
                            or timing.get("wide_shape") != lease.geometry.wide_shape):
                        return _hold("private frame outside current Shift", **fields)
                    result = roi_tracker.update(gray, frame_id, self._optical_result)
                    fields.update(roi_lease=lease, native_xyxy=lease.geometry.rect, field_kind="stationary_shift_roi")
                else:
                    opts = {"stamp": evidence} if getattr(self.tracker, "uses_capture_timestamps", False) else {}
                    visual = self.tracker.update(gray, frame_id=frame_id, expected_xy=self._expected_xy, **opts)
                    result = self._optical_result(gray, visual)
                    if visual["status"] == "target":
                        self._expected_xy = None
            return self._publish(result, fields)

    def begin_stage_move(self, not_before):
        """Reserve one fresh decision and stop consuming moving frames until encoder settlement."""
        with self._processing, self._state:
            result = self._age_checked(self._latest, not_before, require_acquisition=True, require_optical=True)
            if result["status"] == "target":
                self._moving = True
                self._reserved = result
                if self._roi_lease is not None:
                    self._roi_lease.capture_paused.set()
                self._pending = None
                self._latest = _hold("stage movement in progress", frame_id=result["frame_id"])
            return result

    def reserved_decision(self, result):
        """Repeat the age and mask checks at the calibrated stage's dispatch boundary."""
        if not self._state.acquire(blocking=False):
            return _hold("tracking state busy")
        try:
            if self._closed or not self._moving or result is not self._reserved:
                return _hold("no reserved stage correction")
            return self._age_checked(result, require_acquisition=True, require_optical=True)
        finally:
            self._state.release()

    def end_stage_move(self, image_delta_xy):
        """Project the last anchor by measured stage motion, then require new visual support."""
        with self._processing, self._state:
            if self._closed:
                return
            if self.tracker.anchor is not None:
                anchor = self.tracker.anchor
                if (self._roi_tracker is not None and self._reserved is not None
                        and self._reserved.get("roi_lease") is self._roi_lease):
                    anchor = self._roi_tracker.local.anchor + self._roi_tracker.origin
                self._expected_xy = np.asarray(anchor) + np.asarray(image_delta_xy)
            self.cancel_shift_roi()
            if self._interior is not None:
                self._interior.reset()
            self._settled_at = self.clock()
            self._latest = _hold("awaiting post-settle frame")
            self._moving = False
            self._reserved = None

    def close(self):
        self.cancel_shift_roi()
        with self._state:
            if self._closed:
                return
            self._closed = True
            self._seeded = False
            self._latest = _hold("closed")
            self._pending = None
            self._state.notify_all()
        try:
            if self._camera is not None:
                self._camera.unsubscribe_soma_frames(self._callback)
        finally:
            if self._worker is not None:
                self._worker.join()
            with self._processing:
                self.tracker.close()


def _details(result):
    return {key: result.get(key) for key in ("frame_id", "timing", "timestamp_basis", "age_basis",
                                               "evidence_at", "available_at", "processed_at")}
