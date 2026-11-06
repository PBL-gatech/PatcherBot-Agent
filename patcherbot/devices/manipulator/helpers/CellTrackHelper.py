from __future__ import annotations

import logging
from pathlib import Path
import threading
from typing import Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

try:
    from patcherbot.deepLearning.PatchMatcher import (
        ImageInput,
        MatcherConfig,
        PatchMatcher,
    )
    from patcherbot.deepLearning.cellSegmentor import CellSegmentor2
    from patcherbot.deepLearning.trackModel.PointTracker import PointTracker1
except ModuleNotFoundError:  # pragma: no cover - allow standalone execution
    import sys

    repo_root = Path(__file__).resolve().parents[4]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from patcherbot.deepLearning.PatchMatcher import (
        ImageInput,
        MatcherConfig,
        PatchMatcher,
    )
    from patcherbot.deepLearning.cellSegmentor import CellSegmentor2
    from patcherbot.deepLearning.trackModel.PointTracker import PointTracker1

try:
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover - optional dependency
    plt = None

__all__ = ["CellTrackHelper"]


class CellTrackHelper:
    """
    Fuse LightGlue keypoint matching with SAM2 segmentation to recover a robust
    cell centroid in the current camera frame.

    Workflow:
        1. Segment the template (reference) image to estimate the true cell centroid.
        2. Use LightGlue (PatchMatcher) to stitch the template onto the current frame.
        3. Offset the matched target by the reference centroid offset.
        4. Re-run segmentation around the LightGlue prediction (with jittered seeds)
           and return the most plausible centroid. Fall back to the coarse target if
           segmentation fails.
    """

    # Offsets (in px) applied around the LightGlue prediction. Keep small so the
    # segmentor does not drift to unrelated structures during long moves.
    _DEFAULT_SEGMENTATION_OFFSETS: Tuple[Tuple[float, float], ...] = (
        (0.0, 0.0),
        (18.0, 0.0),
        (-18.0, 0.0),
        (0.0, 18.0),
        (0.0, -18.0),
    )
    _SHARED_INIT_LOCK = threading.Lock()
    _SHARED_SEGMENTOR: Optional[CellSegmentor2] = None
    _SHARED_MATCHERS: dict[Tuple[Tuple[str, str], ...], PatchMatcher] = {}

    def __init__(
        self,
        stage,
        camera,
        use_ai_features: bool | None = None,
        **matcher_kwargs: object,
    ) -> None:
        """
        Initialize the CellTrackHelper.

        Args:
            stage: Stage controller used for positioning (not directly used in this class).
            camera: Camera object providing image dimensions (must expose width and height).
            use_ai_features: Whether to enable AI-based matching and segmentation.
                Defaults to True if not provided.
            **matcher_kwargs: Additional keyword arguments forwarded to PatchMatcher.

        """
        self.stage = stage
        self.camera = camera
        self.width = int(getattr(camera, "width", 0) or 0)
        self.height = int(getattr(camera, "height", 0) or 0)
        self.segmentor = self._get_shared_segmentor()
        self._matcher = self._get_shared_matcher(dict(matcher_kwargs))
        self._template_centroid_cache: dict[
            Tuple[int, int, int, float, float], np.ndarray
        ] = {}
        self._fast_tracker: Optional[PointTracker1] = None
        self._last_tracked_point: Optional[np.ndarray] = None
        self.last_tracking_status: dict[str, object] = {"status": "idle", "method": None}
        self.last_match_evidence = {"independent": False, "refined": False}

    @staticmethod
    def template_evidence(stage, observation, phase, expected, *, use_centroid, info):
        """Refresh phase.cell_template_evidence on a stationary SEARCH frame.

        Read the phase cell template and image-space prompt; record the matched
        calibration-space reference without selecting or moving a motor.
        """
        phase.cell_template_evidence = None
        image = observation.get('camera_image')
        if image is None:
            return
        try:
            helper = stage._ensure_cell_track_helper()
            match = helper.find_centroid(phase.cell[1], image,
                use_centroid=use_centroid,
                prompt_point=phase.cell_template_point, expected_point=expected,
                reference_stage_xy=lambda: np.asarray(observation['deep_learning'].get(
                    'source_positions', {}).get('stage_xy', observation['stage_positions'][:2]))[:2])
            point, phase.cell_template_evidence = (None, None) if match is None else match
            evidence = getattr(helper, 'last_match_evidence', {})
            info(f'Cell template: evidence={evidence}; xy={point}; '
                                 'stage fallback is not counted as an independent template match')
        except Exception as error:
            info(f'Cell template unavailable: {error}; using calibration and detector evidence')


    @staticmethod
    def cell_shift_options(stage, observation, phase, *, use_centroid, info, warning):
        """Return device centering options, or False while awaiting fresh evidence.

        Read and update the phase cell reference, template, and recheck evidence.
        Source-frame image pixels are projected to current-stage image pixels;
        cell_focus_z retains the calibrated microscope micrometre convention.
        """
        detection, image = observation.get('cell_detection'), observation.get('camera_image')
        options = {}
        if detection is not None and image is not None:
            source_xy = np.asarray(observation['deep_learning'].get('source_positions', {}).get(
                'stage_xy', observation['stage_positions'][:2]))[:2]
            anchored = getattr(phase, 'mode', None) == 'Adaptive' and hasattr(phase, 'bounded_cell_target')
            expected = (phase.expected_cell_xy(source_xy) if anchored else
                        (stage.M @ source_xy + stage.r0)[:2] - phase.cell[0][:2])
            CellTrackHelper.template_evidence(stage, observation, phase, expected, use_centroid=use_centroid, info=info)
            template = phase.cell_template_evidence
            template_xy = None if template is None else (stage.M @ source_xy + stage.r0)[:2] - template
            recheck = phase.cell_shift_recheck
            phase.cell_shift_recheck = None
            frame = observation['deep_learning'].get('source_frame', observation.get('observation_id'))
            ambiguous = False
            if template_xy is not None:
                points = [np.asarray(detection[:2]), expected, template_xy]
                gaps = [np.linalg.norm(stage.pixels_to_um_relative(points[i] - points[j])[:2])
                        for i in range(3) for j in range(i)]
                ambiguous = min(gaps) > stage.focusHelper.TIP_STABILITY_UM
                if ambiguous and frame is not None and recheck is None:
                    phase.cell_shift_recheck = (frame, np.asarray(detection[:2]).copy())
                    info('Cell SHIFT: all three estimates disagree; requesting one fresh settled observation before motion')
                    return False
            _, fused = CellTrackHelper.fuse_candidates(stage, [detection], expected, template_xy)
            if recheck is not None:
                stable = np.linalg.norm(stage.pixels_to_um_relative(
                    np.asarray(detection[:2]) - recheck[1])[:2]) <= stage.focusHelper.TIP_STABILITY_UM
                if frame is None or frame == recheck[0] or observation['deep_learning'].get('stale', False) or not stable:
                    fused = expected.copy()
                    warning('Cell SHIFT: recheck lacks fresh stable evidence for the selected cell; retaining calibration estimate')
            if ambiguous and not anchored:
                correction = fused - expected
                distance = np.linalg.norm(stage.pixels_to_um_relative(correction)[:2])
                if distance > stage.focusHelper.TIP_STABILITY_UM:
                    fused = expected + correction * (stage.focusHelper.TIP_STABILITY_UM / distance)
                warning('Cell SHIFT: no agreeing pair; model correction limited to 5 um from calibration estimate')
            if anchored:
                fused = phase.bounded_cell_target(fused, source_xy)
            reference = np.array(phase.cell[0], dtype=float, copy=True)
            reference[:2] = (stage.M @ source_xy + stage.r0)[:2] - fused
            reference[2] = phase.cell_focus_z
            phase.cell = (reference, np.asarray(image).copy(), np.append(source_xy, phase.cell_focus_z))
            phase.tracked_cell_reference = reference[:2].copy()
            phase.cell_template_point = fused.copy()
            current_xy = fused + (stage.M @ (np.asarray(stage.position())[:2] - source_xy))[:2]
            options['detected_px'] = current_xy
            info(f'Cell SHIFT consensus: prior_xy={expected}; template_xy={template_xy}; '
                f'detector_xy={detection[:2]}; detector_confidence={detection[2]}; '
                f'fused_source_xy={fused}; current_xy={current_xy}; z={reference[2]}; '
                'weights=confidence and pairwise spatial support, not calibrated probabilities')
        else:
            recheck = phase.cell_shift_recheck
            phase.cell_shift_recheck = None
            if getattr(phase, 'mode', None) == 'Adaptive' and hasattr(phase, 'expected_cell_xy'):
                options['detected_px'] = phase.expected_cell_xy(np.asarray(stage.position())[:2])
                warning('Cell SHIFT: missing detector or source image; retaining original selected anchor')
            elif recheck is not None:
                options['detected_px'] = (stage.M @ np.asarray(stage.position())[:2] + stage.r0)[:2] - phase.cell[0][:2]
                warning('Cell SHIFT: recheck missing detector or source image; retaining calibration estimate')
            else:
                info('Cell SHIFT consensus unavailable: missing detector or source image; using existing template centering')

        return options


    @staticmethod
    def fuse_candidates(stage, candidates, expected_xy, template_xy=None, previous_xy=None):
        """Select a detected soma and combine spatially supported XY estimates.

        Reliability weights are heuristics, not calibrated probabilities. The
        calibrated stage supplies image geometry and the shared stability scale.
        """
        scale_um = stage.focusHelper.TIP_STABILITY_UM
        def support(point, reference):
            try:
                offset = np.subtract(np.asarray(point, dtype=float).reshape(-1)[:2],
                                     np.asarray(reference, dtype=float).reshape(-1)[:2])
                distance = np.linalg.norm(stage.pixels_to_um_relative(np.r_[offset, 0.])[:2])
                return 1.0 / (1.0 + (distance / scale_um) ** 2) if np.isfinite(distance) else 0.0
            except (TypeError, ValueError):
                return 0.0

        references = [(expected_xy, 0.35)]
        if template_xy is not None:
            references.append((template_xy, 1.0))

        def rank(candidate):
            xy = np.asarray(candidate[:2])
            evidence = sum(weight * support(xy, point) for point, weight in references)
            if previous_xy is not None:
                evidence += 0.5 * support(xy, previous_xy)
            return float(candidate[2]) * evidence

        selected = max(candidates, key=rank, default=None)
        if selected is None:
            return None, None
        xy = np.asarray(selected[:2], dtype=float)
        confidence = max(float(selected[2]), 1e-6)
        points = [xy] + [np.asarray(point, dtype=float) for point, _ in references]
        reliability = [confidence] + [weight for _, weight in references]
        # A confident source must still be supported by a different source.
        weights = [quality * sum(support(point, other)
                                 for j, other in enumerate(points) if j != i)
                   for i, (point, quality) in enumerate(zip(points, reliability))]
        return selected, np.average(points, axis=0, weights=weights)

    @classmethod
    def _matcher_key(cls, matcher_kwargs: dict[str, object]) -> Tuple[Tuple[str, str], ...]:
        if not matcher_kwargs:
            return ()
        return tuple(sorted((str(key), repr(value)) for key, value in matcher_kwargs.items()))

    @classmethod
    def _get_shared_segmentor(cls) -> CellSegmentor2:
        if cls._SHARED_SEGMENTOR is not None:
            return cls._SHARED_SEGMENTOR
        with cls._SHARED_INIT_LOCK:
            if cls._SHARED_SEGMENTOR is None:
                logging.info("CellTrackHelper: initializing shared SAM2 segmentor.")
                cls._SHARED_SEGMENTOR = CellSegmentor2()
        return cls._SHARED_SEGMENTOR

    @classmethod
    def _get_shared_matcher(cls, matcher_kwargs: dict[str, object]) -> PatchMatcher:
        key = cls._matcher_key(matcher_kwargs)
        cached = cls._SHARED_MATCHERS.get(key)
        if cached is not None:
            return cached
        with cls._SHARED_INIT_LOCK:
            cached = cls._SHARED_MATCHERS.get(key)
            if cached is None:
                if matcher_kwargs:
                    logging.info(
                        "CellTrackHelper: initializing shared LightGlue matcher with kwargs=%s.",
                        matcher_kwargs,
                    )
                else:
                    logging.info("CellTrackHelper: initializing shared LightGlue matcher.")
                cached = PatchMatcher(**matcher_kwargs)
                cls._SHARED_MATCHERS[key] = cached
        return cached

    # ------------------------------------------------------------------ #
    def reset_tracking(self) -> None:
        """Clear online tracking state between hunt attempts or selected cells."""
        if self._fast_tracker is not None:
            self._fast_tracker.reset()
            self._fast_tracker.clear_points()
        self._fast_tracker = None
        self._last_tracked_point = None
        self.last_tracking_status = {"status": "idle", "method": None}

    def track_cell(
        self,
        cell: object,
        image: ImageInput,
        *,
        expected_point: Optional[Tuple[float, float]] = None,
        prompt_point: Optional[Tuple[float, float]] = None,
        use_centroid: bool = True,
        mode: str = "fast",
        max_fast_jump_px: float = 80.0,
        load_conf: Optional[MatcherConfig] = None,
        offsets: Optional[Sequence[Tuple[float, float]]] = None,
        max_refine_distance: float = 120.0,
        **preprocess: object,
    ) -> Optional[np.ndarray]:
        """
        Track a selected cell with segmentation on every frame.

        Optical flow is only used to predict the next current-frame segmentation
        prompt. The returned point always comes from the cell-body segmentation
        path in ``find_centroid``.

        ``cell`` is expected to be the queued cell tuple used by the stage:
        ``(cell_coords, reference_image, position)``. The returned point is in
        current-frame pixel coordinates.
        """
        try:
            _cell_coords, reference_image, _position = cell  # type: ignore[misc]
        except (TypeError, ValueError):
            logging.error("CellTrackHelper: expected cell tuple (coords, image, position).")
            self.last_tracking_status = {"status": "invalid_cell", "method": None}
            return None

        curr_np = self._ensure_numpy(image)
        if curr_np is None:
            self.last_tracking_status = {"status": "invalid_image", "method": None}
            return None

        mode = str(mode or "fast").lower()
        if mode not in {"fast", "cellbody", "hybrid"}:
            logging.warning("CellTrackHelper: unknown tracking mode %r; using fast.", mode)
            mode = "fast"

        flow_prompt = None
        if mode in {"fast", "hybrid"} and self._last_tracked_point is not None:
            flow_prompt = self._flow_prompt(curr_np, max_fast_jump_px=max_fast_jump_px)

        return self._track_cell_body(
            reference_image,
            curr_np,
            use_centroid=True,
            prompt_point=prompt_point,
            expected_point=flow_prompt if flow_prompt is not None else expected_point,
            method="flow_prompt+cellbody" if flow_prompt is not None else "cellbody",
            load_conf=load_conf,
            offsets=offsets,
            max_refine_distance=max_refine_distance,
            **preprocess,
        )

    def _track_cell_body(
        self,
        reference_image: ImageInput,
        image: np.ndarray,
        *,
        use_centroid: bool,
        prompt_point: Optional[Tuple[float, float]],
        expected_point: Optional[Tuple[float, float]],
        method: str,
        load_conf: Optional[MatcherConfig],
        offsets: Optional[Sequence[Tuple[float, float]]],
        max_refine_distance: float,
        **preprocess: object,
    ) -> Optional[np.ndarray]:
        point = self.find_centroid(
            reference_image,
            image,
            use_centroid=use_centroid,
            prompt_point=prompt_point,
            expected_point=expected_point,
            load_conf=load_conf,
            offsets=offsets,
            max_refine_distance=max_refine_distance,
            **preprocess,
        )
        if point is None:
            self.last_tracking_status = {"status": "lost", "method": method}
            return None

        point = np.asarray(point, dtype=np.float32).reshape(-1)[:2]
        if not self._valid_point(point, image.shape[1], image.shape[0]):
            self.last_tracking_status = {"status": "invalid", "method": method}
            return None

        self._prime_fast_tracker(image, point)
        self._last_tracked_point = point.copy()
        self.last_tracking_status = {"status": "ok", "method": method}
        return point.astype(np.float32, copy=False)

    def _flow_prompt(
        self,
        image: np.ndarray,
        *,
        max_fast_jump_px: float,
    ) -> Optional[np.ndarray]:
        if self._fast_tracker is None or self._last_tracked_point is None:
            self.last_tracking_status = {"status": "unprimed", "method": "fast"}
            return None

        try:
            result = self._fast_tracker.update(
                image,
                points=self._last_tracked_point.reshape(1, 2),
            )
        except Exception as exc:
            logging.error("CellTrackHelper: fast tracking failed: %s", exc)
            self.last_tracking_status = {"status": "error", "method": "fast"}
            return None

        if result.points_px is None:
            self.last_tracking_status = {"status": "lost", "method": "fast"}
            return None

        point = np.asarray(result.points_px, dtype=np.float32).reshape(-1, 2)[0]
        height, width = image.shape[:2]
        if not self._valid_point(point, width, height):
            self.last_tracking_status = {"status": "invalid", "method": "fast"}
            return None

        jump_px = float(np.linalg.norm(point - self._last_tracked_point))
        if jump_px > float(max_fast_jump_px):
            self.last_tracking_status = {"status": "jump_rejected", "method": "fast"}
            return None

        return point.astype(np.float32, copy=False)

    def _prime_fast_tracker(self, image: np.ndarray, point: np.ndarray) -> None:
        self._fast_tracker = PointTracker1(compute_scores_enabled=False)
        self._fast_tracker.set_points(point.reshape(1, 2))
        self._fast_tracker.update(image, points=point.reshape(1, 2))

    @staticmethod
    def _valid_point(point: np.ndarray, width: int, height: int) -> bool:
        point = np.asarray(point, dtype=np.float32).reshape(-1)
        if point.size < 2 or not np.isfinite(point[:2]).all():
            return False
        return CellTrackHelper._point_within(point[:2], width, height)

    def find_centroid(
        self,
        reference_image: ImageInput,
        image: ImageInput,
        use_centroid: bool = True,
        *,
        prompt_point: Optional[Tuple[float, float]] = None,
        expected_point: Optional[Tuple[float, float]] = None,
        reference_stage_xy=None,
        load_conf: Optional[MatcherConfig] = None,
        offsets: Optional[Sequence[Tuple[float, float]]] = None,
        max_refine_distance: float = 120.0,
        **preprocess: object,
    ) -> Optional[np.ndarray | Tuple[np.ndarray, Optional[np.ndarray]]]:
        """
        Return the estimated cell centroid (in pixels) for *image*.

        Args:
            reference_image: Template captured when the user queued the cell.
            image: Current camera frame.
            use_centroid: When ``True`` (default) run SAM segmentation to recover a
                refined centroid. When ``False`` skip segmentation and return the
                LightGlue match directly.
            prompt_point: Optional positive point (x, y) used to seed the template
                segmentation (when enabled). Defaults to the template centre.
            expected_point: Optional prediction (x, y) of the cell position in the
                current frame, typically derived from stage bookkeeping. Used to
                gate LightGlue outliers and as an extra seed for refinement.
            reference_stage_xy: When supplied, return (point, independent reference)
                using this lazy sampled-position reader; unsuccessful matches stay None.
            load_conf: Configuration forwarded to ``PatchMatcher``.
            offsets: Extra seed offsets (px) for the refinement segmentation step.
            max_refine_distance: Reject segmentation results that stray further than
                this distance (px) from the LightGlue target.
            **preprocess: Forwarded to ``PatchMatcher.find_target``.
        """
        if not self.use_ai_features:
            raise NotImplementedError("AI features disabled; LightGlue/SAM2 matching unavailable.")
        tmpl_np = self._ensure_numpy(reference_image)
        self.last_match_evidence = {"independent": False, "refined": False}
        curr_np = self._ensure_numpy(image)
        if tmpl_np is None or curr_np is None:
            logging.error("CellTrackHelper: expected numpy arrays for matching.")
            return None

        tmpl_height, tmpl_width = tmpl_np.shape[:2]
        curr_height, curr_width = curr_np.shape[:2]
        tmpl_center = np.array([tmpl_width / 2.0, tmpl_height / 2.0], dtype=np.float32)
        if prompt_point is not None:
            prompt_raw = np.array(prompt_point, dtype=np.float32).reshape(-1)
            if prompt_raw.size < 2:
                logging.error(
                    "CellTrackHelper: prompt_point must have at least two values, got %s",
                    prompt_raw,
                )
                return None
            prompt = prompt_raw[:2]
        else:
            prompt = tmpl_center.copy()

        expected: Optional[np.ndarray] = None
        if expected_point is not None:
            expected_raw = np.array(expected_point, dtype=np.float32).reshape(-1)
            if expected_raw.size < 2:
                logging.error(
                    "CellTrackHelper: expected_point must have at least two values, got %s",
                    expected_raw,
                )
                return None
            expected = self._clamp_point(expected_raw[:2], curr_width, curr_height)

        # Step 1: Segment template to obtain the true centroid.
        reference_centroid: Optional[np.ndarray] = None
        if use_centroid:
            cache_key = (
                id(reference_image),
                int(tmpl_height),
                int(tmpl_width),
                float(prompt[0]),
                float(prompt[1]),
            )
            cached = self._template_centroid_cache.get(cache_key)
            if cached is not None:
                reference_centroid = np.array(cached, dtype=np.float32, copy=True)
            else:
                reference_centroid = self._segment_centroid(tmpl_np, prompt)
                if reference_centroid is not None:
                    if len(self._template_centroid_cache) > 512:
                        self._template_centroid_cache.clear()
                    self._template_centroid_cache[cache_key] = np.asarray(
                        reference_centroid,
                        dtype=np.float32,
                    )
        if reference_centroid is None:
            reference_centroid = prompt

        ref_offset = reference_centroid - tmpl_center

        # Step 2: LightGlue matching to locate the template in the live frame.
        current_center = np.array([curr_width / 2.0, curr_height / 2.0], dtype=np.float32)
        current_center_tuple = (float(current_center[0]), float(current_center[1]))
        try:
            matcher = self._ensure_matcher()
            match = matcher.find_target(
                self._prepare_match_tensor(tmpl_np),
                self._prepare_match_tensor(curr_np),
                current_center=current_center_tuple,
                load_conf=load_conf,
                **preprocess,
            )
        except NotImplementedError:
            raise
        except Exception as exc:  # pragma: no cover - external dependency
            logging.error("CellTrackHelper: LightGlue matching failed: %s", exc)
            return None

        translation = match.get("translation")
        if translation is not None:
            translation = np.asarray(translation, dtype=np.float32)
            coarse_point = reference_centroid + translation
        else:
            target_point = match.get("target_point")
            if target_point is None:
                logging.error("CellTrackHelper: LightGlue result missing 'target_point'.")
                return None
            coarse_point = np.asarray(target_point, dtype=np.float32) + ref_offset
        coarse_point = self._clamp_point(coarse_point, curr_width, curr_height)
        independent_match = True

        offsets_to_use: Iterable[Tuple[float, float]] = (
            offsets if offsets is not None else self._DEFAULT_SEGMENTATION_OFFSETS
        )
        dynamic_offsets: list[Tuple[float, float]] = list(offsets_to_use)

        if expected is not None:
            delta_expected = float(np.linalg.norm(coarse_point - expected))
            if delta_expected > max_refine_distance:
                logging.warning(
                    "CellTrackHelper: LightGlue prediction deviates from stage estimate by %.1f px; falling back to stage prediction.",
                    delta_expected,
                )
                coarse_point = expected.copy()
                independent_match = False
            else:
                offset_vec = expected - coarse_point
                if np.any(np.abs(offset_vec) > 1e-3):
                    dynamic_offsets.insert(0, (float(offset_vec[0]), float(offset_vec[1])))

        offsets_for_refine: Tuple[Tuple[float, float], ...] = tuple(dynamic_offsets)

        # Step 3: Re-run segmentation around the coarse prediction if requested.
        if use_centroid:
            refined = self._refine_with_segmentation(
                curr_np,
                coarse_point,
                offsets_for_refine,
                max_refine_distance=max_refine_distance,
            )
            final_point = refined if refined is not None else coarse_point
        else:
            final_point = coarse_point
        self.last_match_evidence = {"independent": independent_match,
                                   "refined": bool(use_centroid and refined is not None)}
        point = final_point.astype(np.float32)
        reference = None
        if reference_stage_xy is not None and independent_match:
            reference = (
                self.stage.M @ reference_stage_xy() + self.stage.r0)[:2] - np.asarray(point[:2])
        return point if reference_stage_xy is None else (point, reference)

    # ------------------------------------------------------------------ #
    def _ensure_matcher(self) -> PatchMatcher:
        """
        Lazily initialize and return the PatchMatcher instance.

        Returns:
            PatchMatcher: Initialized matcher instance.

        Raises:
            NotImplementedError: If AI features are disabled or matcher initialization fails.
        """
        if not self.use_ai_features:
            raise NotImplementedError("AI features disabled; LightGlue matching unavailable.")
        if self._matcher_error is not None:
            raise NotImplementedError(f"LightGlue is not available: {self._matcher_error}") from self._matcher_error
        if self._matcher is None:
            try:
                self._matcher = PatchMatcher(**self._matcher_kwargs)
            except Exception as exc:  # pragma: no cover - external dependency
                self._matcher_error = exc
                raise NotImplementedError(f"LightGlue is not available: {exc}") from exc
        return self._matcher

    def _ensure_segmentor(self) -> CellSegmentor2:
        """
        Lazily initialize and return the CellSegmentor2 instance.

        Returns:
            CellSegmentor2: Initialized segmentation model.

        Raises:
            NotImplementedError: If AI features are disabled or segmentor initialization fails.
        """
        if not self.use_ai_features:
            raise NotImplementedError("AI features disabled; SAM2 segmentation unavailable.")
        if self._segmentor_error is not None:
            raise NotImplementedError(f"SAM2 is not available: {self._segmentor_error}") from self._segmentor_error
        if self.segmentor is None:
            try:
                self.segmentor = CellSegmentor2()
            except Exception as exc:  # pragma: no cover - external dependency
                self._segmentor_error = exc
                raise NotImplementedError(f"SAM2 is not available: {exc}") from exc
        return self.segmentor

    def _refine_with_segmentation(
        self,
        image: np.ndarray,
        coarse_point: np.ndarray,
        offsets: Iterable[Tuple[float, float]],
        *,
        max_refine_distance: float,
    ) -> Optional[np.ndarray]:
        """Return the closest valid centroid around the coarse prediction."""
        try:
            self._prime_segmentor(image)
        except NotImplementedError:
            raise
        except Exception as exc:
            logging.error("CellTrackHelper: unable to prepare segmentor: %s", exc)
            return None

        best_candidate: Optional[np.ndarray] = None
        best_distance: Optional[float] = None

        for dx, dy in offsets:
            seed = coarse_point + np.array([dx, dy], dtype=np.float32)
            if not self._point_within(seed, image.shape[1], image.shape[0]):
                continue

            centroid = self._segment_from_seed(seed)
            if centroid is None:
                continue

            distance = float(np.linalg.norm(centroid - coarse_point))
            if distance > max_refine_distance:
                continue

            if best_distance is None or distance < best_distance:
                best_candidate = centroid
                best_distance = distance

        return best_candidate

    # ------------------------------------------------------------------ #
    def _segment_centroid(
        self,
        image: np.ndarray,
        seed_point: np.ndarray,
    ) -> Optional[np.ndarray]:
        """
        Convenience wrapper for single-pass segmentation on *image*.
       
        Args:
            image: Image to segment.
            seed_point: Seed point used for segmentation.

        Returns:
            Optional[np.ndarray]: Computed centroid if segmentation succeeds, otherwise None.

        Raises:
            NotImplementedError: If segmentation is unavailable.
        """
        try:
            self._prime_segmentor(image)
        except NotImplementedError:
            raise
        except Exception as exc:
            logging.error("CellTrackHelper: could not load template for segmentation: %s", exc)
            return None
        return self._segment_from_seed(seed_point)

    def _prime_segmentor(self, image: np.ndarray) -> None:
        """
        Load *image* into the SAM2 predictor.
        
        Args:
            image: Image to load into the segmentor.

        Returns:
            None

        Raises:
            NotImplementedError: If segmentation is unavailable.
        """
        segmentor = self._ensure_segmentor()
        prepped = self._prepare_for_segmentation(image)
        segmentor.load_image(image=prepped)
        segmentor.set_image()

    def _segment_from_seed(self, seed_point: np.ndarray) -> Optional[np.ndarray]:
        """Run SAM2 once and return its centroid."""
        point = np.asarray(seed_point, dtype=np.float32)
        if point.shape != (2,):
            point = point.reshape(2)

        pts = np.array([point], dtype=np.float32)
        labels = np.array([1], dtype=np.int32)

        try:
            mask = segmentor.single_prediction(
                input_point=pts,
                input_label=labels,
                multimask_output=False,
            )
        except Exception as exc:  # pragma: no cover - external dependency
            logging.error("CellTrackHelper: SAM2 segmentation failed: %s", exc)
            return None

        if mask is None:
            logging.warning("CellTrackHelper: SAM2 returned no mask.")
            return None


        return self._compute_centroid(mask)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _compute_centroid(mask: np.ndarray) -> Optional[np.ndarray]:
        """
        Return centroid `[cx, cy]` (float32) or `None` if mask is empty.
        
        Args:
            mask: Segmentation mask.

        Returns:
            Optional[np.ndarray]: Centroid [x, y] if valid, otherwise None.
        """
        if mask.ndim == 3:
            mask = mask[0]

        mask_bool = np.asarray(mask > 0)
        mask_bool = np.squeeze(mask_bool)
        if mask_bool.ndim != 2:
            logging.warning("CellTrackHelper: unexpected mask shape %s.", mask_bool.shape)
            return None
        size = int(np.count_nonzero(mask_bool))
        if size == 0:
            logging.warning("CellTrackHelper: segmentation mask has zero area.")
            return None
        if size < 5:
            logging.warning("CellTrackHelper: SAM2 mask too small (%d px).", size)
            return None

        height, width = mask_bool.shape[:2]
        image_area = height * width
        if image_area > 0 and size > image_area * 0.25:
            percentage = 100.0 * size / float(image_area)
            # logging.warning(
            #     "CellTrackHelper: SAM2 mask too large (%d px, %.1f%% of image).",
            #     size,
            #     percentage,
            # )
            return None

        mask_uint8 = mask_bool.astype(np.uint8)
        moments = cv2.moments(mask_uint8)
        if moments["m00"] == 0.0:
            logging.warning("CellTrackHelper: segmentation mask has zero area.")
            return None
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        return np.array([cx, cy], dtype=np.float32)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _prepare_match_tensor(image: np.ndarray) -> torch.Tensor:
        """
        Convert image to a 3xHxW float tensor in [0, 1] for LightGlue.
        
        Args:
            image: Input image.

        Returns:
            torch.Tensor: Image tensor formatted for matching.
        """
        rgb = CellTrackHelper._ensure_rgb(image)
        arr = rgb.astype(np.float32)
        if arr.max() > 1.0:
            dtype_max = {
                np.uint8: 255.0,
                np.uint16: 65535.0,
            }.get(arr.dtype.type, float(arr.max()))
            arr /= dtype_max if dtype_max > 0 else 255.0
        arr = np.clip(arr, 0.0, 1.0)
        tensor = torch.from_numpy(arr.transpose(2, 0, 1))  # C, H, W
        return tensor

    @staticmethod
    def _prepare_for_segmentation(image: np.ndarray) -> np.ndarray:
        """
        Return a uint8 BGR image suitable for SAM2.
        
        Args:
            image: Input image.

        Returns:
            np.ndarray: Image converted to uint8 BGR format.
        """
        bgr = CellTrackHelper._ensure_bgr(image)
        if bgr.dtype == np.uint16:
            bgr = (bgr / 257.0).astype(np.uint8)
        elif bgr.dtype != np.uint8:
            arr = bgr.astype(np.float32)
            if arr.max() > 1.0:
                arr /= arr.max()
            bgr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        return bgr

    @staticmethod
    def _ensure_numpy(image: ImageInput) -> Optional[np.ndarray]:
        """
        Convert supported image inputs into numpy arrays.
        
        Args:
            image: Input image (numpy array or torch tensor).

        Returns:
            Optional[np.ndarray]: Converted numpy array, or None if unsupported.
        """
        if isinstance(image, np.ndarray):
            return image
        if isinstance(image, torch.Tensor):
            tensor = image.detach().cpu()
            if tensor.ndim == 3:
                tensor = tensor.permute(1, 2, 0)
            elif tensor.ndim == 2:
                tensor = tensor.unsqueeze(-1)
            return tensor.numpy()
        logging.error("CellTrackHelper: unsupported image type %s", type(image))
        return None

    @staticmethod
    def _ensure_rgb(image: np.ndarray) -> np.ndarray:
        """
        Ensure *image* is an RGB array (H, W, 3).
        
        Args:
            image: Input image.

        Returns:
            np.ndarray: Image in RGB format.

        Raises:
            ValueError: If image shape is unsupported.
        """
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        if image.ndim == 3 and image.shape[2] == 1:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        if image.ndim == 3 and image.shape[2] == 3:
            # Assume input already RGB/BGR; LightGlue is agnostic to channel order.
            return image
        raise ValueError(f"Unsupported image shape for RGB conversion: {image.shape}")

    @staticmethod
    def _ensure_bgr(image: np.ndarray) -> np.ndarray:
        """
        Ensure *image* is a BGR array (H, W, 3).
        
        Args:
            image: Input image.

        Returns:
            np.ndarray: Image in BGR format.

        Raises:
            ValueError: If image shape is unsupported.
        """
        if image.ndim == 2:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.ndim == 3 and image.shape[2] == 1:
            return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.ndim == 3 and image.shape[2] == 3:
            return image
        raise ValueError(f"Unsupported image shape for BGR conversion: {image.shape}")

    @staticmethod
    def _clamp_point(point: np.ndarray, width: int, height: int) -> np.ndarray:
        """
        Clamp a point to image bounds.
        
        Args:
            point: Point to clamp.
            width: Image width.
            height: Image height.

        Returns:
            np.ndarray: Clamped point within bounds.
        """
        x = float(np.clip(point[0], 0.0, max(width - 1, 0)))
        y = float(np.clip(point[1], 0.0, max(height - 1, 0)))
        return np.array([x, y], dtype=np.float32)

    @staticmethod
    def _point_within(point: np.ndarray, width: int, height: int) -> bool:
        """
        Check that *point* lies inside image bounds.
        
        Args:
            point: Point to check.
            width: Image width.
            height: Image height.

        Returns:
            bool: True if point lies within bounds, otherwise False.
        """
        x, y = float(point[0]), float(point[1])
        return 0.0 <= x < width and 0.0 <= y < height


class CellTrackTester:
    """Minimal harness to visualise CellTrackHelper on a pair of images."""

    class _MockStage:
        """Placeholder stage; CellTrackHelper does not use it in offline tests."""

        def __init__(self) -> None:
            self.name = "MockStage"

    class _MockCamera:
        """Simple camera stub exposing image dimensions."""

        def __init__(self, width: int, height: int) -> None:
            self.width = width
            self.height = height

    def __init__(
        self,
        reference_image: Path | str,
        current_image: Path | str,
        *,
        features: str = "superpoint",
        offsets: Optional[Sequence[Tuple[float, float]]] = None,
        max_refine_distance: float = 120.0,
    ) -> None:
        """
        Initialize the CellTrackTester.

        Args:
            reference_image: Path to the template/reference image.
            current_image: Path to the current frame image.
            features: Feature extractor type for PatchMatcher.
            offsets: Optional segmentation seed offsets.
            max_refine_distance: Maximum allowed refinement distance in pixels.
        """
        self.reference_path = Path(reference_image)
        self.current_path = Path(current_image)
        self.reference_image = self._load_image(self.reference_path)
        self.current_image = self._load_image(self.current_path)

        height, width = self.current_image.shape[:2]
        self._camera = self._MockCamera(width, height)
        self._stage = self._MockStage()

        matcher_kwargs = {}
        if features:
            matcher_kwargs["features"] = features

        self.helper = CellTrackHelper(self._stage, self._camera, **matcher_kwargs)
        self.offsets = tuple(offsets) if offsets is not None else None
        self.max_refine_distance = max_refine_distance

    # ------------------------------------------------------------------ #
    def run(self) -> None:
        """Execute LightGlue + SAM2 pipeline and plot overlays."""
        prompt = np.array(
            [self.reference_image.shape[1] / 2.0, self.reference_image.shape[0] / 2.0],
            dtype=np.float32,
        )

        ref_mask, ref_centroid = self._segment_template(prompt)
        if ref_centroid is None:
            logging.warning("CellTrackTester: template segmentation failed.")
        else:
            logging.info("Template centroid: (%.2f, %.2f)", ref_centroid[0], ref_centroid[1])

        ref_centre = ref_centroid if ref_centroid is not None else prompt
        match_info = self._compute_lightglue(ref_mask, ref_centre)
        coarse_point = match_info["coarse_point"]
        logging.info("Coarse target (LightGlue + offset): (%.2f, %.2f)", coarse_point[0], coarse_point[1])

        current_mask, refined_centroid = self._segment_current(coarse_point)
        if refined_centroid is not None:
            logging.info("Refined centroid: (%.2f, %.2f)", refined_centroid[0], refined_centroid[1])
        else:
            logging.warning("CellTrackTester: current-frame segmentation failed.")

        self._display_results(
            reference_mask=ref_mask,
            warped_mask=match_info.get("warped_mask"),
            current_mask=current_mask,
            overlay_image=match_info.get("overlay"),
            reference_centroid=ref_centroid,
            coarse_point=coarse_point,
            refined_centroid=refined_centroid,
        )

    # ------------------------------------------------------------------ #
    def _compute_lightglue(
        self,
        reference_mask: Optional[np.ndarray],
        reference_centroid: np.ndarray,
    ) -> dict:
        """
        Compute LightGlue matching and generate overlay outputs.

        Args:
            reference_mask: Optional segmentation mask of the template image.
            reference_centroid: Centroid of the reference object.

        Returns:
            dict: Dictionary containing match data, coarse_point, overlay image,
            and optionally warped_mask.
        """
        tmpl_np = self.reference_image
        curr_np = self.current_image

        tmpl_height, tmpl_width = tmpl_np.shape[:2]
        curr_height, curr_width = curr_np.shape[:2]
        tmpl_center = np.array([tmpl_width / 2.0, tmpl_height / 2.0], dtype=np.float32)

        ref_offset = reference_centroid - tmpl_center

        current_center = np.array([curr_width / 2.0, curr_height / 2.0], dtype=np.float32)
        current_center_tuple = (float(current_center[0]), float(current_center[1]))
        matcher = self.helper._ensure_matcher()
        match = matcher.find_target(
            self.helper._prepare_match_tensor(tmpl_np),
            self.helper._prepare_match_tensor(curr_np),
            current_center=current_center_tuple,
        )

        translation_vec = match.get("translation")
        if translation_vec is not None:
            translation_arr = np.asarray(translation_vec, dtype=np.float32)
            coarse_point = reference_centroid + translation_arr
            translation = translation_arr
        else:
            target_point = np.asarray(match["target_point"], dtype=np.float32)
            coarse_point = target_point + ref_offset
            translation = coarse_point - reference_centroid

        coarse_point = self.helper._clamp_point(coarse_point, curr_width, curr_height)
        warp_matrix = np.float32(
            [
                [1.0, 0.0, float(translation[0])],
                [0.0, 1.0, float(translation[1])],
            ]
        )
        warped_template = cv2.warpAffine(
            tmpl_np,
            warp_matrix,
            (curr_width, curr_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        overlay = (
            0.5 * curr_np.astype(np.float32) + 0.5 * warped_template.astype(np.float32)
        )
        overlay = np.clip(overlay, 0.0, 255.0).astype(np.uint8)

        warped_mask = None
        if reference_mask is not None:
            if reference_mask.ndim == 3:
                reference_mask = reference_mask[0]
            translation = coarse_point - reference_centroid
            warp_matrix = np.float32([[1.0, 0.0, translation[0]], [0.0, 1.0, translation[1]]])
            warped_mask = cv2.warpAffine(
                reference_mask.astype(np.uint8),
                warp_matrix,
                (curr_width, curr_height),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )

        return {
            "match": match,
            "coarse_point": coarse_point,
            "overlay": overlay,
            "warped_mask": warped_mask,
        }

    def _segment_template(
        self,
        prompt_point: np.ndarray,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Segment the template image to recover mask + centroid.
        
        Args:
            prompt_point: Seed point for segmentation.

        Returns:
            Tuple[Optional[np.ndarray], Optional[np.ndarray]]: Mask and centroid.
        """
        try:
            self.helper._prime_segmentor(self.reference_image)
        except Exception as exc:  # pragma: no cover - external dependency
            logging.error("CellTrackTester: failed to prepare template for segmentation: %s", exc)
            return None, None

        pts = np.array([prompt_point], dtype=np.float32)
        labels = np.array([1], dtype=np.int32)

        segmentor = self.helper._ensure_segmentor()
        mask = segmentor.single_prediction(
            input_point=pts,
            input_label=labels,
            multimask_output=False,
        )
        if mask is None:
            return None, None

        centroid = self.helper._compute_centroid(mask)
        return mask, centroid

    def _segment_current(
        self,
        coarse_point: np.ndarray,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Segmentation refinement around the LightGlue target in the current frame.
        
        Args:
            coarse_point: Initial centroid estimate.

        Returns:
            Tuple[Optional[np.ndarray], Optional[np.ndarray]]: Best mask and centroid.
        """
        try:
            self.helper._prime_segmentor(self.current_image)
        except Exception as exc:  # pragma: no cover - external dependency
            logging.error("CellTrackTester: failed to prepare current image for segmentation: %s", exc)
            return None, None

        offsets = self.offsets or self.helper._DEFAULT_SEGMENTATION_OFFSETS
        best_mask: Optional[np.ndarray] = None
        best_centroid: Optional[np.ndarray] = None
        best_distance: Optional[float] = None

        curr_height, curr_width = self.current_image.shape[:2]
        for dx, dy in offsets:
            seed = coarse_point + np.array([dx, dy], dtype=np.float32)
            if not self.helper._point_within(seed, curr_width, curr_height):
                continue

            pts = np.array([seed], dtype=np.float32)
            labels = np.array([1], dtype=np.int32)
            segmentor = self.helper._ensure_segmentor()
            mask = segmentor.single_prediction(
                input_point=pts,
                input_label=labels,
                multimask_output=False,
            )
            if mask is None:
                continue

            centroid = self.helper._compute_centroid(mask)
            if centroid is None:
                continue

            distance = float(np.linalg.norm(centroid - coarse_point))
            if distance > self.max_refine_distance:
                continue

            if best_distance is None or distance < best_distance:
                best_mask = mask
                best_centroid = centroid
                best_distance = distance

        return best_mask, best_centroid

    # ------------------------------------------------------------------ #
    def _display_results(
        self,
        *,
        reference_mask: Optional[np.ndarray],
        warped_mask: Optional[np.ndarray],
        current_mask: Optional[np.ndarray],
        overlay_image: Optional[np.ndarray],
        reference_centroid: Optional[np.ndarray],
        coarse_point: np.ndarray,
        refined_centroid: Optional[np.ndarray],
    ) -> None:
        """
        Display matching and segmentation results.

        Args:
            reference_mask: Mask of reference image.
            warped_mask: Warped reference mask.
            current_mask: Mask of current image.
            overlay_image: Overlay image.
            reference_centroid: Reference centroid.
            coarse_point: Coarse centroid estimate.
            refined_centroid: Refined centroid.
        """
        template_overlay = self._overlay_mask(self.reference_image.copy(), reference_mask, color=(0, 165, 255))
        if reference_centroid is not None:
            self._draw_marker(template_overlay, reference_centroid, color=(0, 140, 255))
        overlay_with_mask = None
        if overlay_image is not None:
            overlay_bgr = overlay_image.copy()
            overlay_with_mask = self._overlay_mask(overlay_bgr, warped_mask, color=(0, 255, 0))
            self._draw_marker(overlay_with_mask, coarse_point, color=(255, 200, 0))
            if refined_centroid is not None:
                self._draw_marker(overlay_with_mask, refined_centroid, color=(0, 255, 255))

        current_overlay = self._overlay_mask(self.current_image.copy(), current_mask, color=(0, 255, 0))
        self._draw_marker(current_overlay, coarse_point, color=(255, 200, 0))
        if refined_centroid is not None:
            self._draw_marker(current_overlay, refined_centroid, color=(0, 255, 255))

        print("--- CellTrackTester ---")
        print(f"Template path: {self.reference_path}")
        print(f"Current path : {self.current_path}")
        print(f"Coarse centroid : {coarse_point}")
        if refined_centroid is not None:
            print(f"Refined centroid: {refined_centroid}")
        if reference_centroid is not None:
            print(f"Reference centroid: {reference_centroid}")

        if plt is None:
            logging.warning("Matplotlib not available; skipping visualisation.")
            return

        images = [
            ("Template + mask", template_overlay),
            ("Stitched overlay", overlay_with_mask if overlay_with_mask is not None else template_overlay),
            ("Current + refined mask", current_overlay),
        ]

        fig, axes = plt.subplots(1, len(images), figsize=(15, 5))
        if not isinstance(axes, np.ndarray):
            axes = np.array([axes])

        for ax, (title, img) in zip(axes, images):
            ax.imshow(self._bgr_to_rgb(img))
            ax.set_title(title)
            ax.axis("off")

        summary = f"Coarse: ({coarse_point[0]:.1f}, {coarse_point[1]:.1f})"
        if refined_centroid is not None:
            summary += f" | Refined: ({refined_centroid[0]:.1f}, {refined_centroid[1]:.1f})"
        fig.suptitle(summary)
        plt.tight_layout()
        plt.show()

    # ------------------------------------------------------------------ #
    @staticmethod
    def _overlay_mask(
        image: np.ndarray,
        mask: Optional[np.ndarray],
        *,
        color: Tuple[int, int, int] = (0, 255, 0),
        alpha: float = 0.4,
    ) -> np.ndarray:
        """
        Overlay *mask* onto *image* using the provided colour.
        
        Args:
            image: Base image.
            mask: Mask to overlay.
            color: Overlay color.
            alpha: Blending factor.

        Returns:
            np.ndarray: Image with overlay applied.
        """
        output = image.copy()
        if mask is None:
            return output

        if mask.ndim == 3:
            mask_2d = mask[0]
        else:
            mask_2d = mask

        if mask_2d.dtype != np.uint8:
            mask_bool = mask_2d.astype(np.float32) > 0.0
        else:
            mask_bool = mask_2d > 0

        if not np.any(mask_bool):
            return output

        colour_layer = np.zeros_like(output, dtype=np.float32)
        colour_layer[:] = color

        blended = output.astype(np.float32)
        blended[mask_bool] = (
            blended[mask_bool] * (1.0 - alpha) + colour_layer[mask_bool] * alpha
        )
        blended = np.clip(blended, 0.0, 255.0)
        return blended.astype(np.uint8)

    @staticmethod
    def _load_image(path: Path) -> np.ndarray:
        """
        Load an image from disk.

        Args:
            path: Path to image file.

        Returns:
            np.ndarray: Loaded image.

        Raises:
            FileNotFoundError: If image cannot be loaded.
        """
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"Unable to load image from {path}")
        return img

    @staticmethod
    def _bgr_to_rgb(image: np.ndarray) -> np.ndarray:
        """
        Convert a BGR image to RGB.

        Args:
            image: BGR image.

        Returns:
            np.ndarray: RGB image.
        """
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _draw_marker(image: np.ndarray, point: Optional[np.ndarray], color: Tuple[int, int, int]) -> None:
        """
        Draw a marker on an image.

        Args:
            image: Image to draw on.
            point: Location to draw marker.
            color: Marker color.
        """
        if point is None:
            return
        x, y = int(round(point[0])), int(round(point[1]))
        cv2.drawMarker(
            image,
            (x, y),
            color,
            markerType=cv2.MARKER_TILTED_CROSS,
            markerSize=16,
            thickness=2,
            line_type=cv2.LINE_AA,
        )


if __name__ == "__main__":
    # DEFAULT_CUR = Path(r"C:\Users\sa-forest\Documents\GitHub\LightGlue\ex_data\88602_1760469071.915733.webp")
    # DEFAULT_CUR = Path(r"C:\Users\sa-forest\Documents\GitHub\LightGlue\ex_data\106826_1760469696.866317.webp")

    DEFAULT_REF = Path(r"C:\Users\sa-forest\Documents\GitHub\LightGlue\ex_data\cell_4.webp")
    DEFAULT_CUR = Path(r"C:\Users\sa-forest\Documents\GitHub\LightGlue\ex_data\36712_1760473097.769556.webp")

    tester = CellTrackTester(DEFAULT_REF, DEFAULT_CUR, features="superpoint")
    tester.run()
