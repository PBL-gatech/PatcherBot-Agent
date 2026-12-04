"""Collision guard: the active pipette stays on its own side of every other
tip, and no two pipette axes cross.

The rules
---------
Seen from above (XY only, Z ignored), for the pipette being moved (the
*active* pipette) and each other pipette, both of these must hold:

**Tip line.**

1. draw the line joining the two tips;
2. draw the line perpendicular to it through the *other* pipette's tip;
3. the active tip is on one side of that line; it may be moved
   *automatically* to any point on that same side, keeping at least
   ``collision_tolerance_um`` from the line.

Because the line goes through the other tip, the active pipette can come up
to ``collision_tolerance_um`` of the other tip but never get beyond it.

**Axes.** Each pipette is treated as a segment (practically a ray) of
``AXIS_LENGTH_UM`` starting at its tip and running back along its axis
towards its manipulator. The axis direction comes from the pipette's
calibration (its manipulator x axis, which the pipette lies along), i.e. the
same frame the tips are placed in. Everywhere along a move, the active
pipette's axis must stay at least ``collision_tolerance_um`` from every other
pipette's axis, so neither pipette can cross the other's shaft. The whole
area swept by the active axis during the move is checked, not just the end
point, so a move cannot jump over another shaft.

With several other pipettes, the move must satisfy both rules for each of them.

* A pipette that already breaks a rule (e.g. after a manual jog: past a
  tip line, or with its axis crossing or too close to another axis) may still
  be moved as long as the move doesn't make things worse; retreating
  always works.
* Manual moves (keyboard jogs, raise/lower) run inside ``guard.manual()``
  and are never checked.
* A pipette the guard can't place (not calibrated, or no known tip
  position yet) is left out: its own moves aren't checked and it doesn't
  restrict the others. ``status()`` lists such pipettes so the GUI can warn.

Where pipettes are
------------------
Positions are compared in the *stage frame*, in um: camera pixels minus the
stage reference position, converted with the stage calibration. The
manipulators ride on the stage, so a fixed tip keeps its coordinates when
the stage moves. A tip is placed the same way the camera overlay places it:
from an anchor (latest confirmed tip detection, then trusted detection,
then "tip at the image centre when pipette and stage are at home") plus the
pipette calibration matrix for the displacement since. The calibration
offset ``r0`` is never used, because it is unreliable after calibration.

Where it is enforced
--------------------
``GuardedPipetteDevice`` wraps each pipette's manipulator device; every
discrete and velocity move command, from any code path (interface
commands, patch phases, calibration helpers, cleaning, home/safe moves),
passes through it.
"""
import contextlib
import logging
import threading

import numpy as np

from .errors import AutopatchError

__all__ = ["CollisionError", "WorkspaceGuard", "GuardedPipetteDevice", "AXIS_LENGTH_UM",
           "boundary_margin", "move_allowed", "axis_clearance", "swept_axis_clearance",
           "axis_move_allowed"]

LOGGER = logging.getLogger(__name__)

# Length (um, XY) of the segment standing in for each pipette's axis, from its
# tip back towards its manipulator. More than the size of the bath.
AXIS_LENGTH_UM = 10000.0


class CollisionError(AutopatchError):
    """A pipette was asked to move past another pipette's tip or across its axis."""


# ------------------------------------------------------------------
# Tip line (pure functions)
# ------------------------------------------------------------------
def boundary_margin(active, other, point, tolerance):
    """Signed distance (um) from ``point`` to the limit set by ``other``'s tip.

    The limit is the line through ``other``'s tip perpendicular to the line
    joining the tips, moved ``tolerance`` towards the active side. Positive =
    on the active side with room to spare; negative = that far past the limit.
    """
    active, other, point = (np.asarray(v, dtype=float)[:2] for v in (active, other, point))
    offset = other - active
    distance = float(np.linalg.norm(offset))
    if distance < 1e-9:
        # Coincident tips: no direction to draw the line along; fall back to
        # plain distance from the other tip.
        return float(np.linalg.norm(point - other)) - tolerance
    return float(np.dot(other - point, offset / distance)) - tolerance


def move_allowed(active, target, other, tolerance):
    """True if moving the active tip from ``active`` to ``target`` stays on its
    side of ``other``'s tip line, or at least doesn't go further past it."""
    before = boundary_margin(active, other, active, tolerance)
    after = boundary_margin(active, other, target, tolerance)
    return after >= 0 or (before < 0 and after >= before - 1e-9)


# ------------------------------------------------------------------
# Axes (pure functions). An axis is the segment from a tip, along its unit
# shaft direction (towards the manipulator), of length AXIS_LENGTH_UM.
# ------------------------------------------------------------------
def _xy(v):
    return np.asarray(v, dtype=float).reshape(-1)[:2]


def _cross(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


def _point_segment_distance(p, a, b):
    ab = b - a
    length2 = float(np.dot(ab, ab))
    t = 0.0 if length2 < 1e-18 else min(1.0, max(0.0, float(np.dot(p - a, ab)) / length2))
    return float(np.linalg.norm(p - (a + t * ab)))


def _segments_intersect(a0, a1, b0, b1, eps=1e-9):
    """True if the segments touch or cross (collinear overlap included)."""
    d1, d2 = _cross(b1 - b0, a0 - b0), _cross(b1 - b0, a1 - b0)
    d3, d4 = _cross(a1 - a0, b0 - a0), _cross(a1 - a0, b1 - a0)
    if ((d1 > eps and d2 < -eps) or (d1 < -eps and d2 > eps)) and \
            ((d3 > eps and d4 < -eps) or (d3 < -eps and d4 > eps)):
        return True
    # Touching / collinear cases: an end point lies on the other segment.
    return min(_point_segment_distance(a0, b0, b1), _point_segment_distance(a1, b0, b1),
               _point_segment_distance(b0, a0, a1), _point_segment_distance(b1, a0, a1)) <= eps


def _segment_distance(a0, a1, b0, b1):
    if _segments_intersect(a0, a1, b0, b1):
        return 0.0
    return min(_point_segment_distance(a0, b0, b1), _point_segment_distance(a1, b0, b1),
               _point_segment_distance(b0, a0, a1), _point_segment_distance(b1, a0, a1))


def _axis(tip, shaft, length):
    tip = _xy(tip)
    return tip, tip + length * _xy(shaft)


def axis_clearance(active, active_shaft, other, other_shaft, length=AXIS_LENGTH_UM):
    """Signed clearance (um) between the active and the other pipette's axes.

    Positive: the distance between the two axes. Negative: the axes cross,
    by how far back from the nearer tip the crossing lies (i.e. how deep one
    pipette is over the other's shaft).
    """
    a0, a1 = _axis(active, active_shaft, length)
    b0, b1 = _axis(other, other_shaft, length)
    if not _segments_intersect(a0, a1, b0, b1):
        return _segment_distance(a0, a1, b0, b1)
    da, db = a1 - a0, b1 - b0
    denom = _cross(da, db)
    if abs(denom) > 1e-9 * length * length:
        s = _cross(b0 - a0, db) / denom            # fraction along the active axis
        t = _cross(b0 - a0, da) / denom            # fraction along the other axis
        return -min(max(s, 0.0), max(t, 0.0)) * length
    # Collinear and overlapping: depth = overlap length.
    unit = da / length
    ends = sorted((float(np.dot(b0 - a0, unit)), float(np.dot(b1 - a0, unit))))
    return -max(0.0, min(length, ends[1]) - max(0.0, ends[0]))


def _convex_hull(points):
    """Counter-clockwise convex hull (monotone chain) of 2D points."""
    pts = sorted({(round(float(p[0]), 9), round(float(p[1]), 9)) for p in points})
    if len(pts) <= 2:
        return [np.array(p) for p in pts]

    def half(sequence):
        chain = []
        for p in sequence:
            while len(chain) >= 2 and _cross(np.subtract(chain[-1], chain[-2]),
                                             np.subtract(p, chain[-2])) <= 0:
                chain.pop()
            chain.append(p)
        return chain

    lower, upper = half(pts), half(reversed(pts))
    return [np.array(p) for p in lower[:-1] + upper[:-1]]


def swept_axis_clearance(active_path, active_shaft, other, other_shaft, length=AXIS_LENGTH_UM):
    """Unsigned clearance (um) between the other pipette's axis and the area
    swept by the active pipette's axis while its tip moves anywhere within the
    convex hull of ``active_path`` (0 if they touch)."""
    shaft = _xy(active_shaft)
    tips = [_xy(p) for p in active_path]
    hull = _convex_hull(tips + [tip + length * shaft for tip in tips])
    b0, b1 = _axis(other, other_shaft, length)
    edges = list(zip(hull, hull[1:] + hull[:1])) if len(hull) > 2 else [(hull[0], hull[-1])]
    if len(hull) > 2 and all(_cross(q - p, b0 - p) >= 0 for p, q in edges):
        return 0.0                                  # other tip inside the swept area
    return min(_segment_distance(p, q, b0, b1) for p, q in edges)


def axis_move_allowed(active_path, active_shaft, other, other_shaft, tolerance,
                      length=AXIS_LENGTH_UM):
    """True if moving the active tip from ``active_path[0]`` through the rest of
    ``active_path`` (anywhere within their convex hull) keeps its axis at least
    ``tolerance`` from the other axis, or, if it is already closer than that
    (or crossing), doesn't make any end point worse."""
    start, targets = active_path[0], active_path[1:]
    before = axis_clearance(start, active_shaft, other, other_shaft, length)
    if before >= tolerance:
        return swept_axis_clearance(active_path, active_shaft, other, other_shaft,
                                    length) >= tolerance
    return all(axis_clearance(target, active_shaft, other, other_shaft, length) >= before - 1e-9
               for target in targets)


def _clip_polygon(polygon, normal, limit):
    """The part of convex ``polygon`` (list of XY arrays) where ``normal . p <= limit``."""
    clipped = []
    for index, start in enumerate(polygon):
        end = polygon[(index + 1) % len(polygon)]
        start_excess = float(np.dot(normal, start)) - limit
        end_excess = float(np.dot(normal, end)) - limit
        if start_excess <= 0:
            clipped.append(start)
        if (start_excess < 0 < end_excess) or (end_excess < 0 < start_excess):
            clipped.append(start + (end - start) * (start_excess / (start_excess - end_excess)))
    return clipped


def _usable(unit):
    return bool(getattr(unit, "calibrated", False)) and not getattr(unit, "must_be_recalibrated", False)


class WorkspaceGuard:
    """Keeps the active pipette on its side of every other tip (see the module docstring).

    calibrated_units: ``{pipette_key: CalibratedUnit}``.
    calibrated_stage: the shared ``CalibratedStage``.
    config: the shared calibration config (collision_tolerance_um,
        collision_velocity_lookahead_s).
    home_anchor: optional ``f(key) -> (image_xy, home_um, home_stage_xy) or None``.
    camera: optional, only to word directions ("to its right") as displayed.
    on_blocked: optional ``f(message)`` called before a CollisionError is raised.
    """

    def __init__(self, calibrated_units, calibrated_stage, config, home_anchor=None,
                 camera=None, on_blocked=None):
        self.units = calibrated_units
        self.stage = calibrated_stage
        self.config = config
        self.home_anchor = home_anchor
        self.camera = camera
        self.on_blocked = on_blocked
        # On/off lives in config.collision_guard_enabled when the config has
        # it (Calibration tab > Collision, saved in the YAML); else here.
        self._enabled = True
        self._local = threading.local()
        self._warned = set()

    # ---------------- settings ----------------
    @property
    def tolerance(self):
        return float(getattr(self.config, "collision_tolerance_um", 100.0))

    @property
    def lookahead_s(self):
        return float(getattr(self.config, "collision_velocity_lookahead_s", 0.5))

    @property
    def enabled(self):
        return bool(getattr(self.config, "collision_guard_enabled", self._enabled))

    def set_enabled(self, enabled):
        self._enabled = bool(enabled)
        if hasattr(self.config, "collision_guard_enabled"):
            self.config.collision_guard_enabled = self._enabled
        self._warned.discard("disabled")
        if not self.enabled:
            LOGGER.warning("Collision guard switched OFF: automatic pipette moves are not checked")
        else:
            LOGGER.info("Collision guard switched ON")

    @contextlib.contextmanager
    def manual(self):
        """Moves made inside this block (keyboard jogs etc.) are not checked."""
        self._local.depth = getattr(self._local, "depth", 0) + 1
        try:
            yield
        finally:
            self._local.depth -= 1

    def is_manual(self):
        return getattr(self._local, "depth", 0) > 0

    def should_check(self, key):
        """Quick test (no device access) whether moves of ``key`` need checking."""
        if len(self.units) < 2 or self.is_manual():
            return False
        if not self.enabled:
            self._warn_once("disabled", "Collision guard is OFF; automatic pipette moves are not checked")
            return False
        return True

    # ---------------- locating pipettes ----------------
    def _stage_matrix(self):
        return np.asarray(self.stage.M, dtype=float)[:2, :2]

    def _stage_pixels(self, stage_xy):
        """Stage reference position (pixels, XY) when the stage is at ``stage_xy`` um."""
        stage_xy = np.asarray(stage_xy, dtype=float).reshape(-1)[:2]
        return self._stage_matrix() @ stage_xy + np.asarray(self.stage.r0, dtype=float).reshape(-1)[:2]

    def _anchor(self, key):
        """``(stage-frame tip XY px, manipulator um)`` for one known tip position, or None."""
        unit = self.units[key]
        candidates = [getattr(unit, "_tip_reference", None),
                      getattr(unit, "_trusted_tip_reference", None)]
        if self.home_anchor is not None:
            candidates.append(self.home_anchor(key))
        for anchor in candidates:
            if anchor is None:
                continue
            tip, position, stage_xy = anchor
            tip = np.asarray(tip, dtype=float).reshape(-1)[:2]
            position = np.asarray(position, dtype=float).reshape(-1)
            stage_xy = np.asarray(stage_xy, dtype=float).reshape(-1)
            if (tip.shape == (2,) and position.size >= 2 and stage_xy.size >= 2
                    and np.isfinite(tip).all() and np.isfinite(position).all()
                    and np.isfinite(stage_xy[:2]).all()):
                return tip - self._stage_pixels(stage_xy), position
        return None

    def unlocated_reason(self, key):
        """Why ``key`` can't be placed (None if it can). No device access."""
        if not getattr(self.stage, "calibrated", False):
            return "the stage is not calibrated"
        unit = self.units[key]
        if not getattr(unit, "calibrated", False):
            return "it is not calibrated"
        matrix = np.asarray(unit.M, dtype=float)
        if matrix.shape[0] < 2 or matrix.shape[1] < 2 or not np.isfinite(matrix[:2, :2]).all():
            return "its calibration matrix is invalid"
        if self._anchor(key) is None:
            return "its tip position is unknown (detect the pipette or store its home position)"
        return None

    def locate(self, key, position_um):
        """Tip of ``key`` at manipulator ``position_um``, in stage-frame um (XY), or None."""
        if self.unlocated_reason(key) is not None:
            return None
        tip_px, anchor_um = self._anchor(key)
        position_um = np.asarray(position_um, dtype=float).reshape(-1)
        matrix = np.asarray(self.units[key].M, dtype=float)[:2, :2]
        stage_frame_px = tip_px + matrix @ (position_um[:2] - anchor_um[:2])
        return np.linalg.solve(self._stage_matrix(), stage_frame_px)

    def shaft_direction(self, key):
        """Unit XY vector (stage-frame um) from ``key``'s tip back towards its
        manipulator, or None. The pipette lies along its manipulator's x axis
        (+x drives the tip forward), so the shaft points along -x as measured
        by the calibration."""
        if self.unlocated_reason(key) is not None:
            return None
        x_axis_px = np.asarray(self.units[key].M, dtype=float)[:2, 0]
        x_axis = np.linalg.solve(self._stage_matrix(), x_axis_px)
        length = float(np.linalg.norm(x_axis))
        return None if length < 1e-12 or not np.isfinite(length) else -x_axis / length

    def cell_location(self, cell):
        """A queued cell (``stage_reference_px - image_px``) in stage-frame um (XY)."""
        cell = np.asarray(cell, dtype=float).reshape(-1)
        if cell.size < 2 or not np.isfinite(cell[:2]).all():
            raise CollisionError(f"Cell position {cell} needs finite x and y")
        return np.linalg.solve(self._stage_matrix(), -cell[:2])

    def status(self):
        """``{"enabled", "unlocated": {key: reason}}``; no device access."""
        unlocated = {}
        if len(self.units) > 1:
            for key in self.units:
                reason = self.unlocated_reason(key)
                if reason is not None:
                    unlocated[key] = reason
        return {"enabled": self.enabled, "unlocated": unlocated}

    def allowed_region(self, key, stage_xy, image_size):
        """Where ``key``'s tip may be moved automatically, in camera image pixels.

        For the camera overlay. ``stage_xy`` is the current stage XY (um) and
        ``image_size`` the camera's ``(width, height)``. The region is the part
        of the image on ``key``'s side of every other located pipette's limit,
        tolerance included (the same rule as the move checks); being convex,
        it is one polygon. Reads the pipettes' positions.

        Returns None when there aren't two pipettes, otherwise a dict:

        * ``reason``: why ``key`` can't be placed (then nothing else is set), else None;
        * ``allowed``: polygon vertices (unflipped image px); empty if no part
          of the image is allowed;
        * ``tip``: ``key``'s tip (image px);
        * ``others``: ``{other_key: tip (image px)}``;
        * ``inside``: whether ``key``'s tip is currently within the region
          (a tip already past a limit may still move, as long as it doesn't go further).
        """
        if len(self.units) < 2:
            return None
        reason = self.unlocated_reason(key)
        if reason is not None:
            return {"reason": reason}
        matrix = self._stage_matrix()
        offset = self._stage_pixels(stage_xy)

        def to_um(pixel):
            return np.linalg.solve(matrix, np.asarray(pixel, dtype=float) - offset)

        def to_pixel(um):
            return matrix @ um + offset

        width, height = (float(size) for size in image_size)
        pad = 2.0  # so the image edges of the region fall just outside the picture
        polygon = [to_um(corner) for corner in ((-pad, -pad), (width + pad, -pad),
                                                (width + pad, height + pad), (-pad, height + pad))]
        seed = self.locate(key, self.units[key].position())
        tolerance = self.tolerance
        inside = True
        others = {}
        for other_key, (other, shaft) in self._seeds(key).items():
            others[other_key] = to_pixel(other)
            normals = boundary_normals(seed, other, shaft)
            # Coincident tips have no line to draw (the checks fall back to a
            # distance); leave them out of the picture.
            for normal in normals:
                polygon = _clip_polygon(polygon, normal, float(np.dot(normal, other)) - tolerance)
            if normals and boundary_margin(seed, other, seed, tolerance, shaft) < 0:
                inside = False
        return {"reason": None, "allowed": [to_pixel(vertex) for vertex in polygon],
                "tip": to_pixel(seed), "others": others, "inside": inside}

    def _seeds(self, mover):
        """``{key: (tip XY, shaft direction)}`` for every located pipette except ``mover``."""
        seeds = {}
        for key, unit in self.units.items():
            if key == mover or self.unlocated_reason(key) is not None:
                continue
            seeds[key] = (self.locate(key, unit.position()), self.shaft_direction(key))
        return seeds

    # ---------------- checks ----------------
    def _warn_once(self, tag, message):
        if tag not in self._warned:
            self._warned.add(tag)
            LOGGER.warning(message)

    def _mover_seed(self, key, current_um):
        reason = self.unlocated_reason(key)
        if reason is not None:
            self._warn_once(("unlocated", key, reason),
                            f"Collision guard can't check {key}'s moves: {reason}")
            return None
        self._warned = {tag for tag in self._warned if not (isinstance(tag, tuple) and tag[1] == key)}
        return self.locate(key, current_um)

    def _direction_word(self, from_um, to_um):
        """Where ``to_um`` is relative to ``from_um`` in the camera image."""
        delta_px = self._stage_matrix() @ (np.asarray(to_um, dtype=float) - np.asarray(from_um, dtype=float))
        dx, dy = float(delta_px[0]), float(delta_px[1])
        if getattr(self.camera, "flipped", False):
            dx = -dx
        if abs(dx) >= abs(dy):
            return "to its right" if dx > 0 else "to its left"
        return "below it" if dy > 0 else "above it"

    def _block(self, message):
        LOGGER.error(message)
        if self.on_blocked is not None:
            try:
                self.on_blocked(message)
            except Exception:
                LOGGER.exception("Collision guard could not report a blocked move")
        raise CollisionError(message)

    def _check_points(self, key, current_um, targets_um, what):
        """Check moving ``key``'s tip from ``current_um`` to anywhere within the
        box spanned by it and ``targets_um`` (all checked as end points; the
        axis rule also covers the whole swept area)."""
        seed = self._mover_seed(key, current_um)
        if seed is None:
            return
        tolerance = self.tolerance
        targets = [self.locate(key, target_um) for target_um in targets_um]
        seeds = self._seeds(key)

        # Tip line.
        worst = None
        for target in targets:
            for other_key, (other, _shaft) in seeds.items():
                if move_allowed(seed, target, other, tolerance):
                    continue
                overshoot = -boundary_margin(seed, other, target, tolerance)
                if worst is None or overshoot > worst[0]:
                    worst = (overshoot, other_key, other, target)
        if worst is not None:
            overshoot, other_key, other, target = worst
            self._block(
                f"Collision guard stopped {key}: {what} would take it {overshoot:.0f} um past "
                f"the limit at {other_key}'s tip, which is {self._direction_word(target, other)} in "
                f"the camera image. {key} must stay on its own side of the line through "
                f"{other_key}'s tip, at least {tolerance:.0f} um short of it. "
                f"Move {other_key} away first, or switch off the collision guard (status-bar shield) "
                f"(debugging only).")

        # Axes.
        shaft = self.shaft_direction(key)
        if shaft is None:
            return
        path = [seed] + targets
        for other_key, (other, other_shaft) in seeds.items():
            if other_shaft is None or axis_move_allowed(path, shaft, other, other_shaft, tolerance):
                continue
            closest = min(axis_clearance(target, shaft, other, other_shaft) for target in targets)
            if closest < 0:
                detail = f"its axis would cross {other_key}'s axis ({-closest:.0f} um back from the tip)"
            else:
                closest = min(closest, swept_axis_clearance(path, shaft, other, other_shaft))
                detail = (f"its axis would come within {closest:.0f} um of {other_key}'s axis "
                          f"(or cross it on the way)" if closest > 0 else
                          f"its axis would cross {other_key}'s axis on the way")
            self._block(
                f"Collision guard stopped {key}: {what} is not allowed, {detail}. Pipette axes "
                f"(each tip back {AXIS_LENGTH_UM:.0f} um towards its manipulator) must stay at least "
                f"{tolerance:.0f} um apart. {other_key}'s tip is "
                f"{self._direction_word(seed, other)} in the camera image. Move {other_key} away "
                f"first, or switch off the collision guard (status-bar shield) (debugging only).")

    def check_move(self, key, current_um, target_um):
        """Check a discrete move of ``key`` from ``current_um`` to ``target_um``.

        Manipulator axes don't move in a straight line, so every corner of the
        XY box between start and target is checked (the path stays inside it).
        """
        if not self.should_check(key):
            return
        current = np.asarray(current_um, dtype=float).reshape(-1)
        target = np.asarray(target_um, dtype=float).reshape(-1)
        corners = [target]
        for x, y in ((current[0], target[1]), (target[0], current[1])):
            corner = target.copy()
            corner[0], corner[1] = x, y
            corners.append(corner)
        self._check_points(key, current, corners, "this move")

    def check_velocity(self, key, current_um, velocity_um_s):
        """Check a velocity command by projecting it ``collision_velocity_lookahead_s`` ahead."""
        if not self.should_check(key):
            return
        velocity = np.asarray(velocity_um_s, dtype=float).reshape(-1)
        if velocity.size < 2 or not np.any(velocity[:2]):
            return  # stops and pure Z motion are always allowed
        current = np.asarray(current_um, dtype=float).reshape(-1)
        ahead = current.copy()
        ahead[:2] = current[:2] + velocity[:2] * self.lookahead_s
        self._check_points(key, current, [ahead], "this velocity command")

    def check_cell(self, key, cell):
        """Raise CollisionError if ``cell`` lies past another pipette's tip."""
        if not self.should_check(key):
            return
        seed = self._mover_seed(key, self.units[key].position())
        if seed is None:
            return
        point = self.cell_location(cell)
        tolerance = self.tolerance
        shaft = self.shaft_direction(key)
        for other_key, (other, other_shaft) in self._seeds(key).items():
            margin = boundary_margin(seed, other, point, tolerance)
            if margin < 0:
                self._block(
                    f"{key} may not patch this cell: it is {-margin:.0f} um past the limit at "
                    f"{other_key}'s tip ({other_key} is {self._direction_word(point, other)} in the "
                    f"camera image; tolerance {tolerance:.0f} um). Patch it with {other_key}, move "
                    f"{other_key} away first, or switch off the collision guard (status-bar shield) "
                    f"(debugging only).")
            if shaft is None or other_shaft is None:
                continue
            clearance = axis_clearance(point, shaft, other, other_shaft)
            if clearance < tolerance:
                where = (f"its axis would cross {other_key}'s axis" if clearance < 0 else
                         f"its axis would be only {clearance:.0f} um from {other_key}'s axis")
                self._block(
                    f"{key} may not patch this cell: {where} (tolerance {tolerance:.0f} um; "
                    f"{other_key} is {self._direction_word(point, other)} in the camera image). "
                    f"Patch it with {other_key}, move {other_key} away first, or switch off the "
                    f"collision guard (status-bar shield) (debugging only).")


class GuardedPipetteDevice:
    """A pipette's manipulator device with every move checked by a WorkspaceGuard.

    Installed in place of ``unit.dev`` on both the raw ManipulatorUnit and the
    CalibratedUnit of a pipette, so calibration helpers, phases and interface
    commands all go through it. ``raw`` is the wrapped device; anything that
    isn't a move command is passed straight to it.
    """

    def __init__(self, dev, pipette_key, axes, guard):
        object.__setattr__(self, "raw", dev)
        object.__setattr__(self, "pipette_key", pipette_key)
        object.__setattr__(self, "axes", [int(axis) for axis in axes])
        object.__setattr__(self, "guard", guard)

    def __getattr__(self, name):
        return getattr(self.raw, name)

    def __setattr__(self, name, value):
        setattr(self.raw, name, value)

    def __repr__(self):
        return f"GuardedPipetteDevice({self.raw!r}, {self.pipette_key!r})"

    # ---- helpers ----
    def _current(self):
        return np.asarray(self.raw.position_group(self.axes), dtype=float).reshape(-1)

    def _index(self, axis):
        try:
            return self.axes.index(int(axis))
        except (TypeError, ValueError):
            return None

    def _check(self, make_target):
        if not self.guard.should_check(self.pipette_key):
            return
        current = self._current()
        self.guard.check_move(self.pipette_key, current, make_target(current.copy()))

    def _check_velocity(self, velocity, axes):
        if not self.guard.should_check(self.pipette_key):
            return
        velocity = np.asarray(velocity, dtype=float).reshape(-1)
        unit_velocity = np.zeros(len(self.axes))
        if axes is None:
            unit_velocity[:min(len(velocity), len(self.axes))] = velocity[:len(self.axes)]
        else:
            for value, axis in zip(velocity, np.atleast_1d(axes)):
                index = self._index(axis)
                if index is not None:
                    unit_velocity[index] = value
        try:
            self.guard.check_velocity(self.pipette_key, self._current(), unit_velocity)
        except CollisionError:
            self._stop()
            raise

    def _stop(self):
        """Stop this pipette's axes. Devices differ: Scientifica's ``stop()``
        takes no axis, fake/base manipulators take one axis at a time."""
        try:
            self.raw.stop()
        except TypeError:
            for axis in self.axes:
                self.raw.stop(axis)

    # ---- discrete moves ----
    def absolute_move(self, x, axis, *args, **kwargs):
        def target(current):
            index = self._index(axis)
            if index is not None:
                current[index] = float(x)
            return current
        self._check(target)
        return self.raw.absolute_move(x, axis, *args, **kwargs)

    def absolute_move_group(self, x, axes, *args, **kwargs):
        def target(current):
            for value, axis in zip(np.asarray(x, dtype=float).reshape(-1), np.atleast_1d(axes)):
                index = self._index(axis)
                if index is not None:
                    current[index] = value
            return current
        self._check(target)
        return self.raw.absolute_move_group(x, axes, *args, **kwargs)

    def relative_move(self, x, axis, *args, **kwargs):
        def target(current):
            index = self._index(axis)
            if index is not None:
                current[index] += float(x)
            return current
        self._check(target)
        return self.raw.relative_move(x, axis, *args, **kwargs)

    def relative_move_group(self, x, axes, *args, **kwargs):
        def target(current):
            for value, axis in zip(np.asarray(x, dtype=float).reshape(-1), np.atleast_1d(axes)):
                index = self._index(axis)
                if index is not None:
                    current[index] += value
            return current
        self._check(target)
        return self.raw.relative_move_group(x, axes, *args, **kwargs)

    # ---- velocity moves ----
    def absolute_move_group_velocity(self, vel, *args, **kwargs):
        axes = kwargs.get("axes", args[0] if args else None)
        self._check_velocity(vel, axes)
        return self.raw.absolute_move_group_velocity(vel, *args, **kwargs)

    def relative_move_group_velocity(self, vel, *args, **kwargs):
        axes = kwargs.get("axes", args[0] if args else None)
        self._check_velocity(vel, axes)
        return self.raw.relative_move_group_velocity(vel, *args, **kwargs)
