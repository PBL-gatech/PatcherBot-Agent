# Motion calibration and inactive-pipette DAQ behaviour: audit

**State audited:** branch `MultiNIDaq` at `9602ecd`, clean tree, read-only (no code changed).
**Rig assumed:** Norwich 2-pipette config ([Norwich_multiple_rig.json](../rig_setup/rig_configs/Norwich_multiple_rig.json) + [Norwich_cal.yaml](../rig_setup/cal_configs/Norwich_cal.yaml)), NiDAQ + MultiClampAmplifier.
Line numbers are for `9602ecd`; search for the function name if they drift.

---

## 0. Short answers

| Question | Answer |
|---|---|
| Is the stage calibration shared by both pipettes? | **Yes.** There is exactly one `CalibratedStage`, and every pipette's `CalibratedUnit`, every `AutoPatcher`, and the collision guard hold a reference to that same object. One "Calibrate Stage" serves every pipette. |
| Where is each pipette's calibration stored? | **In memory:** `PipetteInterface.calibrated_units["pipette_<n>"]` (`.M`, `.Minv`, `.r0`, `.r0_inv`, `.z_calibration`). **On disk:** `experiments/Data/calibration_data/<session start YYYY_MM_DD-HH_MM>/calibration.pickle`, under `record["pipettes"]["pipette_<n>"]["manip"]` (plus that pipette's home/safe/bath). **Hard-coded geometry** (angles, flips, k, cleaning order, safe offset) is in the calibration YAML under `pipettes: pipette_<n>:`. |
| Is it routed correctly to the motion controls? | **Per-pipette routing is correct.** Each `AutoPatcher` owns its own `CalibratedUnit`. That unit reads only its own YAML entry (through `PipetteConfigView`) and its own measured matrix. **But the main stage-follow move in `locate_cell` doesn't use the measured pipette calibration at all.** It uses only the YAML geometry (`k · Rz · flips`). The measured matrix comes in afterwards, through image-based centering. If the YAML geometry is wrong, the pipette is sent the wrong way and centering has to rescue it. A mismatch only produces a warning. |
| What do inactive pipettes do during protocols? | **They are not recorded, and their holding/command is not guaranteed to be zero.** Pipettes not ticked for a protocol get no input channels in the protocol's DAQ tasks, so no data. Their DAQ command output is left at whatever sample was playing when the live test pulse was stopped: 0 V or +10 mV. Their amplifier keeps whatever mode and holding it last had, which can be −70 mV with holding enabled. Outside protocols, every selected pipette receives and records the live test pulse, so it is not at zero command then either. |

---

## Part A: Motion control and calibration

### A.1 The three kinds of calibration

| Kind | What it is | Where it lives | Set by |
|---|---|---|---|
| **Geometry (hard-coded)** | Per pipette: `stage_x_axis_flip`, `stage_y_axis_flip`, `pipette_z_rotation`, `pipette_y_rotation`, `pipette_k_scale`, `clean_move_order`, `safe_position_delta_um` ([multipipette_helper.py:405-415](../patcherbot/utils/multipipette_helper.py#L405-L415)) | `pipettes: pipette_<n>:` in the calibration YAML, e.g. [Norwich_cal.yaml](../rig_setup/cal_configs/Norwich_cal.yaml) | Hand-edited / fitted from Follow Stage trials |
| **Stage calibration** | 2×2 matrix `M` (stage µm → camera px) plus offset `r0` | `PipetteInterface.calibrated_stage` (one object) | "Calibrate Stage" → `CalibratedStage.calibrate` ([calibratedunit.py:1060-1088](../patcherbot/devices/manipulator/calibratedunit.py#L1060-L1088)), optical flow while the stage moves |
| **Pipette calibration** | 3×3 matrix `M` (pipette manipulator µm → camera px; the XY block is fitted, Z is a placeholder 1) plus offset `r0` | `PipetteInterface.calibrated_units[key]`, one per pipette | "Calibrate Pipette" → `CalibratedUnit.calibrate_pipette` ([calibratedunit.py:376-390](../patcherbot/devices/manipulator/calibratedunit.py#L376-L390)), detector-tracked tip vs. encoder over 10 small X/Y steps, fitted with `cv2.estimateAffine2D` ([PipetteCalHelper.py:834-889](../patcherbot/devices/manipulator/helpers/PipetteCalHelper.py#L834-L889)) |

Saved positions (home, home_stage, safe, safe_stage, bath, rinse) are also per pipette. They are raw manipulator/stage coordinates, not a transform.

### A.2 Construction: how the objects are wired

```
rig JSON + cal YAML
   │  RigConfigManager.load_config  → _load_overlay_configs  (YAML → CalibrationConfig → dict)
   │  RigConfigManager.build_devices → _validate_pipette_geometry (every selected pipette needs all 7 geometry values)
   │     pipette_controller[i] → ManipulatorUnit  keyed "pipette_<i>"           (rig_config.py:683-694)
   │     stage_controller      → ManipulatorUnit([1,2]) + Microscope(axis 3)
   ▼
PipetteInterface.__init__                                                       (interface/pipettes.py:59-148)
   calibration_config = CalibrationConfig(...)          ← ONE shared config object
   calibrated_stage   = CalibratedStage(stage, config=calibration_config)       ← ONE stage   (L93)
   for key, unit in pipette_units:
       view = PipetteConfigView(calibration_config, key)                        ← per-pipette view (L108)
       calibrated_units[key] = CalibratedUnit(unit, calibrated_stage, ..., config=view)  (L109-115)
   collision_guard = WorkspaceGuard(calibrated_units, calibrated_stage, ...)    (L128-131)
   each unit.dev wrapped in GuardedPipetteDevice                                 (L132-137)
   ▼
AutoPatchInterface.__init__ → MultiPipettePatcher.from_devices                   (interface/patch.py:63-75)
   for key, calibrated_unit in calibrated_units:
       AutoPatcher(amplifier[key], daq.for_pipette(key), pressure[key],
                   calibrated_unit, calibrated_stage=calibrated_stage, pipette_key=key)   (controller/multi_patch.py:38-65)
```

Commands from the GUI act on the **active** pipette. `PipetteInterface.calibrated_unit` is a property returning `calibrated_units[active_pipette]` ([pipettes.py:177-180](../patcherbot/interface/pipettes.py#L177-L180)). `AutoPatchInterface.current_autopatcher` returns `autopatchers[active_pipette]` ([interface/patch.py:102-105](../patcherbot/interface/patch.py#L102-L105)). Both look the key up on every call, so switching pipettes re-targets every button. Switching is refused while a task runs.

### A.3 Q1: Is the stage calibration shared?

**Yes.** Evidence:

- One `CalibratedStage` is built ([pipettes.py:93-94](../patcherbot/interface/pipettes.py#L93-L94)) and passed as `stage` to every `CalibratedUnit` ([pipettes.py:109-115](../patcherbot/interface/pipettes.py#L109-L115)). Each unit's `self.stage` is therefore the same object ([calibratedunit.py:63-68](../patcherbot/devices/manipulator/calibratedunit.py#L63-L68)).
- The same object goes to every `AutoPatcher` as `calibrated_stage` ([multi_patch.py:52-62](../patcherbot/controller/multi_patch.py#L52-L62)) and to the collision guard.
- "Calibrate Stage" runs `self.calibrated_stage.calibrate` with no pipette involved ([pipettes.py:569-573](../patcherbot/interface/pipettes.py#L569-L573)). The result is written once, as `record["stage"]` in the pickle, and loaded once on read ([pipettes.py:339](../patcherbot/interface/pipettes.py#L339), [pipettes.py:428](../patcherbot/interface/pipettes.py#L428)).
- The stage uses the shared `CalibrationConfig` directly (not a per-pipette view). Its parameters (`stage_diag_move`, `frame_lag`, `autofocus_dist`…) are top-level.

Small caveats (none break the sharing):

- `stage_x_axis_flip` / `stage_y_axis_flip` sit in the "Stage Calibration" editor category, but they are **per-pipette** values. They are read only by `CalibratedUnit.rotate` (the pipette's stage→manipulator map), not by the stage calibration. The names are misleading. Behaviour is correct.
- `finish_calibration` writes `self.stage.pipette_cal_position` on the shared stage ([calibratedunit.py:555](../patcherbot/devices/manipulator/calibratedunit.py#L555)). With two pipettes the second calibration overwrites the first. Nothing reads this attribute, so it's harmless dead state.
- After "Calibrate Stage", each pipette's measured matrix still holds. The pipette matrix maps manipulator motion to pixels, which doesn't depend on the stage calibration. A stage *re*-calibration doesn't require re-running pipette calibration, though `check_calibration_geometry` uses both.

### A.4 Q2: Where is each pipette's calibration stored?

**In memory (live session):**

| Data | Location |
|---|---|
| Measured matrix | `calibrated_units[key].M`, `.Minv`, `.r0`, `.r0_inv` (set in `finish_calibration`, [calibratedunit.py:544-585](../patcherbot/devices/manipulator/calibratedunit.py#L544-L585)) |
| Optional Z model | `calibrated_units[key].z_calibration` |
| Geometry | `calibration_config.pipettes[key]`, read through `calibrated_units[key].config` (a `PipetteConfigView`, [multipipette_helper.py:498-561](../patcherbot/utils/multipipette_helper.py#L498-L561)). Per-pipette fields resolve to that pipette's entry only, never another pipette's and never the top-level values. A missing geometry value raises instead of silently falling back. |
| Saved positions | Three copies, kept in sync by the interface: `PipetteInterface._saved_positions[key]` (what gets written to file), `autopatchers[key].home_position` etc. (what the controller moves to), and `calibrated_units[key].config.home_position` etc. (the YAML-shaped mirror) |
| Tip anchors | `calibrated_units[key]._tip_reference` / `_trusted_tip_reference` (latest confirmed detection + the positions it was taken at) |

**On disk:**

- Written by `PipetteInterface.write_calibration` ([pipettes.py:297-364](../patcherbot/interface/pipettes.py#L297-L364)). It is triggered by `store_calibration_positions` (the second step of the "Calibrate Pipette" button sequence, [gui/patch.py:1016-1020](../patcherbot/gui/patch.py#L1016-L1020)) and by "Store Cleaning Position".
- Path: `experiments/Data/calibration_data/<YYYY_MM_DD-HH_MM of app start>/calibration.pickle`. Each write in a session **overwrites** that same file.
- Layout (version 2):
  ```
  {
    'version': 2,
    'pipettes': {
       'pipette_0': {'manip': {'M', 'r0', 'up_direction', 'z_calibration'}, 'home': [6], 'safe': [6], 'bath': [3]|None},
       'pipette_1': {...},
    },
    'stage': {'M', 'r0', 'up_direction'},
    'floor_Z': float|None,
    'saved_at': ISO time,
    # legacy keys = copy of pipette_0's entry (manip/home/safe/bath), for rig replay / dataset builders
  }
  ```
- A pipette is written only if it is calibrated **and** has home and safe set. The active pipette missing either raises. Another pipette missing them is dropped with a warning ([pipettes.py:311-334](../patcherbot/interface/pipettes.py#L311-L334)). Pipettes present in a loaded file but not selected this session are carried over unchanged.
- **Reload** ("Load Calibration" → `read_calibration`, [pipettes.py:392-478](../patcherbot/interface/pipettes.py#L392-L478)) restores `M` for each pipette. It sets `r0 = 0` and `must_be_recalibrated = True` ([calibratedunit.py:901-922](../patcherbot/devices/manipulator/calibratedunit.py#L901-L922)), so the absolute pixel offset is not trusted after reload; the anchor-based paths below don't need it. It then runs `check_calibration_geometry`.

**Geometry is not written back** to the YAML by any calibration step. It changes only if you edit the file or use Save in the parameter editor.

### A.5 Q3: Is the calibration routed correctly downstream?

Each `AutoPatcher` holds the unit for its own pipette (`self.calibrated_unit`), set once at construction. Every phase method uses `self.calibrated_unit` and `self.calibrated_stage`, so **a pipette's phases always use that pipette's matrix and geometry plus the shared stage**. Pipettes don't get mixed up.

What matters is *which* calibration each motion step uses. Using `locate_cell` ([controller/patch.py:1383-1453](../patcherbot/controller/patch.py#L1383-L1453)) as the main example:

| Step in `locate_cell` | Calibration used | Code |
|---|---|---|
| `move_to_safe_space`, `move_to_home_space` | **None.** Raw manipulator/stage coordinates saved for this pipette | [patch.py:1488-1559](../patcherbot/controller/patch.py#L1488-L1559) |
| `fine_calibrate_pipette` (×4 during locate) | **Measured pipette matrix** (`Minv`) on a detector pixel error: `center_pipette → direct_pipette` | [patch.py:398-412](../patcherbot/controller/patch.py#L398-L412), [calibratedunit.py:402-491](../patcherbot/devices/manipulator/calibratedunit.py#L402-L491) |
| Stage moves to the cell | **Stage calibration** (`CalibratedStage.safe_move` → `pixels_to_um`) | [patch.py:1406-1408](../patcherbot/controller/patch.py#L1406-L1408) |
| **Pipette follows the stage to the cell** | **YAML geometry only.** The stage displacement since home (raw µm; the stage calibration round trip cancels out) goes through `CalibratedUnit.rotate(disp, 2)` = `k_scale · Rz(pipette_z_rotation) · flips · disp` | [patch.py:1410-1420](../patcherbot/controller/patch.py#L1410-L1420), [calibratedunit.py:318-373](../patcherbot/devices/manipulator/calibratedunit.py#L318-L373) |
| `move_group_down` | **None.** Raw microscope Z and raw manipulator axis 2 | [patch.py:1561-1574](../patcherbot/controller/patch.py#L1561-L1574) |
| Final tip confirmation | Pipette + stage matrices, relative only, from an anchor (`reference_position(anchor=...)`) | [patch.py:1439-1450](../patcherbot/controller/patch.py#L1439-L1450) |

Other consumers:

- **Follow Stage** (the calibration-check button) uses the same `rotate()`, so it tests exactly what `locate_cell` uses ([calibratedunit.py:629-641](../patcherbot/devices/manipulator/calibratedunit.py#L629-L641)).
- **find_pipette / approach_cell / hunt_cell** use `pixels_to_um_relative` / `um_to_pixels_relative` of this pipette's unit and the shared stage, always relative to a tip anchor. The absolute offset `r0` of the pipette is never used.
- **Collision guard** uses the stage `M` plus each pipette's `M` (relative from anchors) and ignores `r0` on purpose ([collision.py:38-46](../patcherbot/controller/collision.py#L38-L46)).
- **Safe-position offset** (`store_calibration_positions`) uses this pipette's `pipette_y_rotation` and `safe_position_delta_um` ([interface/patch.py:756-786](../patcherbot/interface/patch.py#L756-L786)).

**Conclusion:** routing is correct per pipette, with three things to know.

1. **The open-loop XY move to the cell trusts the YAML, not the measured calibration.** The measured pipette matrix `M_p` and stage matrix `M_s` already give the stage→manipulator map directly: `G = inv(M_p[:2,:2]) @ M_s`. `check_calibration_geometry` computes exactly that and compares it to the YAML handedness, angle (±15°) and scale (±25%) ([pipettes.py:583-643](../patcherbot/interface/pipettes.py#L583-L643)). It only logs a warning, after Calibrate Pipette and after Load Calibration. `locate_cell` keeps using the YAML numbers either way. Then `fine_calibrate_pipette` corrects the residual with the measured matrix, so a small YAML error is absorbed. A large one (wrong flip, ~180° off) sends the pipette away from the cell and may take it out of view.
2. **`center_pipette` detection is not gated to this pipette.** `direct_pipette` runs `pipetteDetector.detect_pipette(img)` on the whole frame, with no expected position or radius ([calibratedunit.py:421-422](../patcherbot/devices/manipulator/calibratedunit.py#L421-L422)). The Observer path *is* gated, with an expected position from the anchor plus `pipette_detection_radius_um`. If the other pipette's tip is in view during `locate_cell`, centering can lock onto it and move the wrong distance. `_warn_other_tips_in_view` exists, but it runs only before Calibrate Pipette, not before `locate_cell`.
3. **The absolute pixel transform after a fresh calibration looks wrong (secondary path only).** The fit is `px = A·enc + t`, but `finish_calibration` stores `r0 = −t` ([calibratedunit.py:564-565](../patcherbot/devices/manipulator/calibratedunit.py#L564-L565)). `reference_position()` also adds the stage's absolute reference, which wasn't subtracted at fit time. So `um_to_pixels` / `pixels_to_um` without an anchor are off by roughly 2t plus the stage offset. This affects only paths that call them without an anchor: `CalibratedUnit.safe_move`/`reference_move` (the "Move pipette to position" command), the manipulator GUI's "show tip" overlay ([gui/manipulator.py:227](../patcherbot/gui/manipulator.py#L227)), and `recalibrate_pipette`. The autopatch phases and the collision guard avoid them. Worth a quick bench check if you rely on click-to-move.

### A.6 Suggested checks on the rig

- After Calibrate Pipette on each pipette, look for `"Follow Stage and locate_cell move pipette_<n> with the calibration-file values"` warnings in the log. Any such warning means the YAML geometry disagrees with the measured matrix.
- Run Follow Stage on each pipette. The tip should stay on the same image point. This is the direct test of what `locate_cell` uses.
- Run `locate_cell` on pipette_1 with pipette_0 parked in view. Check whether the first `center_pipette` logs a correction toward pipette_0's tip.

---

## Part B: DAQ, and what inactive pipettes do

### B.1 Architecture in one pass

- **One `NiDAQ`** serves every selected pipette. The rig JSON gives a channel set per pipette (`read` = amplifier command monitor, `resp` = amplifier response, `cmd` = AO into the amplifier's external command). Norwich: pipette_0 `ai19/ai17/ao0`, pipette_1 `ai23/ai21/ao3`.
- The DAQ is built with **only the pipettes selected at startup** (`pipette_keys` from the selected pipette controllers, [rig_config.py:660-663](../rig_setup/rig_config.py#L660-L663)).
- **Live stream** (always on unless a protocol pauses it): one continuous AI task holding every selected pipette's read+resp channels. It is paired with one continuous, regenerating AO task holding every selected pipette's cmd channel, triggered off the AI start trigger ([DAQ.py:1286-1349](../patcherbot/devices/amplifier/DAQ.py#L1286-L1349)). Every pipette gets **the same** test pulse: 0 / 0.5 V at 40 Hz, 50% duty ([DAQ.py:1137-1153](../patcherbot/devices/amplifier/DAQ.py#L1137-L1153), [DAQ.py:690-724](../patcherbot/devices/amplifier/DAQ.py#L690-L724)). At 20 mV/V external command sensitivity ([DAQ.py:1091](../patcherbot/devices/amplifier/DAQ.py#L1091)), that is a **10 mV** step.
- **`DAQAcquisitionThread`** reads every selected pipette each cycle and stores the latest packet per pipette in a `deque(maxlen=1)` ([DAQ.py:93-132](../patcherbot/devices/amplifier/DAQ.py#L93-L132)).
- **Amplifier:** `MultiClampAmplifier` hands each pipette its own headstage (`for_pipette`) ([multiclamp.py:783-823](../patcherbot/devices/amplifier/multiclamp.py#L783-L823)).
- **Per-pipette handle:** each `AutoPatcher` gets `daq.for_pipette(key)`, a `PipetteDAQView`. It fills in `pipettes=[key]` when the caller doesn't pass it.

### B.2 Three meanings of "inactive"

| Case | Example | DAQ channels? |
|---|---|---|
| **(1) Not selected at startup** | Rig has 2 pipettes; the selector picked 1 | None, ever. Its AO line is never driven by this program and its inputs are never read |
| **(2) Selected but not the active pipette** | Patching on pipette_0; pipette_1 idle | In the live stream (test pulse + reads) |
| **(3) Not part of the protocol run** | "Run Protocols" with pipette_1's boxes unticked; or protocols at the end of `patch()` on pipette_0 | Excluded from protocol tasks (details below) |

Two protocol entry points matter for case 3:

- **"Run Protocols" button** → `MultiPipettePatcher.run_protocol_matrix` with the per-pipette checkbox selections ([interface/patch.py:316-333](../patcherbot/interface/patch.py#L316-L333), [multi_patch.py:158-203](../patcherbot/controller/multi_patch.py#L158-L203)). Per protocol, only the ticked pipettes are prepared, acquired and finished.
- **End of an autopatch** → `AutoPatcher.run_protocols` → `_run_daq_steps` through that pipette's view ([patch.py:926-947](../patcherbot/controller/patch.py#L926-L947), [patch.py:1000-1008](../patcherbot/controller/patch.py#L1000-L1008)). Only the patching pipette is in the protocol, and every other pipette is case 3.

### B.3 Between protocols (live stream)

- **Command:** every selected pipette, active or not, receives the 10 mV, 40 Hz test pulse continuously. **Inactive pipettes are not at zero command.**
- **Recording:** every selected pipette is read each cycle. The GUI's `PipetteEphysPanel.refresh` plots each pipette's latest packet. When recording is on, it writes that pipette's last packet (one 25 ms test-pulse trace + resistance + pressure) to its own recorder at the GUI refresh rate ([gui/graph.py:785-832](../patcherbot/gui/graph.py#L785-L832)). So inactive pipettes *are* recorded here, as periodic test-pulse snapshots, not a continuous trace.
- **Amplifier:** whatever state it was last left in (see B.5).

### B.4 During each protocol

Abbreviations: **sel** = pipettes in the protocol, **unsel** = selected-at-startup pipettes not in it.

| Protocol (DAQ method) | Live stream | unsel: recorded? | unsel: DAQ command | sel: DAQ command note |
|---|---|---|---|---|
| Membrane test, `voltage_protocol` (`getDataFromVoltageProtocol`, [DAQ.py:572-634](../patcherbot/devices/amplifier/DAQ.py#L572-L634)) | Thread parked, **tasks keep streaming** | **No.** Reads include only `collecting` (sel) pipettes | **Test pulse keeps playing** (shared AO task) | Same test pulse |
| Leak subtraction + V-sweep, `voltage_sweep_protocol` (`getLeakSubtraction`, `getVoltageClampSweep`, [DAQ.py:1735-1736](../patcherbot/devices/amplifier/DAQ.py#L1735-L1736), [DAQ.py:1869-1870](../patcherbot/devices/amplifier/DAQ.py#L1869-L1870)) | `pause_acquisition` stops the AO **mid-wave**, then `_close_tasks`. New tasks are built with `keys=sel` only | **No.** Not in the AI task | **Frozen at the last live sample: 0 V or 0.5 V (= +10 mV)** for the whole protocol\* | Driven by the protocol waves |
| Current steps, `current_protocol` (`getDataFromCurrentProtocol`, [DAQ.py:2018-2025](../patcherbot/devices/amplifier/DAQ.py#L2018-L2025)) | Same as above | **No** | **Frozen, 0 V or +10 mV**\* | Driven; a sel pipette that runs out of steps gets explicit 0 V |
| Holding, `holding_protocol` (`getDataFromHoldingProtocol`, [DAQ.py:2067-2120](../patcherbot/devices/amplifier/DAQ.py#L2067-L2120)) | `pause_acquisition` stops the AO **mid-wave** (not closed). AI-only finite task with `keys=sel` | **No** | **Frozen, 0 V or +10 mV**\* | **Also frozen, 0 V or +10 mV**\*, on top of the amplifier holding. No AO task drives it |
| Optogenetic (`getDataFromOptogeneticProtocol`, [DAQ.py:2122-2288](../patcherbot/devices/amplifier/DAQ.py#L2122-L2288)) | Same as holding | **No** | **Frozen, 0 V or +10 mV**\* | **Also frozen**\* |

\* The code never sets the AO idle-output behaviour and never writes 0 V before stopping the live AO task. On most NI multifunction boards an AO line keeps its last value after its task stops or is cleared. Whether it lands at 0 V or 0.5 V depends on where the 40 Hz wave was at the moment of `ao_task.stop()`, roughly a coin flip. The comment at [DAQ.py:1639-1644](../patcherbot/devices/amplifier/DAQ.py#L1639-L1644) says unrequested pipettes' command "stays at 0 V", but nothing in the code enforces that. **Verify on hardware** (see B.7).

Also during protocols:

- **GUI recorder writes stale data.** The live deque isn't updated while the thread is parked or the tasks are replaced. `PipetteEphysPanel.refresh` keeps re-plotting and, when recording, re-writing each pipette's **last pre-protocol packet** for the length of the protocol. A minute-long holding protocol therefore leaves a run of identical "recorded" rows for the inactive pipette. That isn't real data.
- **Protocol result files** (EPhysLogger, written from the protocol graphs) exist only for pipettes that took part. They come from per-pipette state fields that unselected pipettes never fill.

### B.5 Amplifier state of inactive pipettes

`prepare_<protocol>` / `finish_<protocol>` run only for the pipettes in the run ([multi_patch.py:182-202](../patcherbot/controller/multi_patch.py#L182-L202)). Nothing touches the other headstages. Nothing at startup or on becoming inactive sets an idle headstage to "holding off" or 0. So an inactive pipette's amplifier holding is **history-dependent**:

| Last thing that pipette did | Amplifier left in |
|---|---|
| Nothing this session | Whatever MultiClamp Commander was set to |
| `finish_voltage_protocol` | V-clamp, **holding enabled at `vclamp_hold` (−70 mV default)** ([patch.py:1047-1054](../patcherbot/controller/patch.py#L1047-L1054)) |
| `finish_voltage_sweep_protocol` | Holding value set back to `vclamp_hold`; enable state left as prepare set it (enabled) ([patch.py:1083-1086](../patcherbot/controller/patch.py#L1083-L1086)) |
| `finish_holding_protocol` / `finish_optogenetic_protocol` | V-clamp, holding *value* `vclamp_hold`; enable state unchanged ([patch.py:1183-1188](../patcherbot/controller/patch.py#L1183-L1188), [patch.py:1307-1310](../patcherbot/controller/patch.py#L1307-L1310)) |
| `finish_current_protocol` | Holding **disabled**, back to V-clamp ([patch.py:1160-1167](../patcherbot/controller/patch.py#L1160-L1167)) |
| Gigaseal success | **Holding enabled** at the gigaseal holding ([gigaseal.py:317-320](../patcherbot/controller/phases/gigaseal.py#L317-L320)) |
| `escape` | Holding **disabled** (`stop_patch`, [patch.py:801-803](../patcherbot/controller/patch.py#L801-L803), [multiclamp.py:452-460](../patcherbot/devices/amplifier/multiclamp.py#L452-L460)) |

The total command on an inactive headstage is therefore *amplifier holding (often −70 mV, enabled)* + *DAQ external command (10 mV test pulse, or frozen 0/+10 mV)*.

### B.6 Against the desired behaviour

| Desired for inactive pipettes | Current behaviour |
|---|---|
| **No holding potential** | **Not met.** Amplifier holding is never cleared for inactive headstages and is often left enabled at −70 mV by an earlier protocol or gigaseal. The DAQ command carries the test pulse between protocols and a frozen 0 V or +10 mV during most protocols. |
| **Record data during protocols, even if not patched** | **Not met.** Unselected pipettes are left out of every protocol's AI task. Between protocols they are recorded only as periodic test-pulse snapshots. During protocols the GUI recorder repeats a stale packet. |

### B.7 What would close the gap (for planning; nothing implemented)

The plumbing mostly exists already:

- **Record everyone:** build the protocol AI tasks with *every selected* pipette (`self.pipette_keys`) instead of `keys`. Process only `keys`, and store raw traces for the rest under a separate per-pipette field (e.g. `passive_protocol_data`). `_split_rows` already handles any key list.
- **Zero command on everyone else:** build the protocol AO tasks with every selected pipette as well. Pass `_ao_block` a dict `{key: wave}`; it already writes 0 V for keys mapped to `None` ([DAQ.py:1215-1229](../patcherbot/devices/amplifier/DAQ.py#L1215-L1229)). Separately, write a 0 V block to the live AO task before stopping it in `pause_acquisition`, so the "frozen" level is 0 for everyone, including the selected pipettes in the holding and opto protocols.
- **No amplifier holding on inactive headstages:** in `run_protocol_matrix` (and `AutoPatcher.run_protocols`), call `switch_holding(False)` (and probably `voltage_clamp()` or I=0, depending on what "passive" should mean) on headstages not in the run. Restore them afterwards if needed.
- **Stop stale rows:** have the GUI recorder skip writing when the live packet hasn't changed (e.g. carry a cycle counter in the packet).
- **Decide the between-protocol policy:** should idle pipettes keep receiving the 10 mV test pulse? (Useful for resistance monitoring; not "no command".) If not, give the live AO task per-pipette waves with `None` for idle pipettes.

**Bench checks before changing anything:**

1. Tick only pipette_0, run Voltage Sweep, and watch pipette_1's command in MultiClamp Commander or on a scope on `ao3`. Repeat a few times; you should see it sit at 0 or +10 mV, varying run to run.
2. Run the Holding protocol on pipette_0 alone and scope `ao0`. It should also sit at 0 or +10 mV for the whole minute.
3. Check pipette_1's headstage holding light / Commander value after running protocols on it, then using only pipette_0.
4. With recording on, run a Holding protocol and inspect pipette_1's graph-recorder rows for the repeated packet.

---

## Appendix: key code locations

| Topic | Location |
|---|---|
| Per-pipette geometry fields, `PipetteConfigView`, validation | [multipipette_helper.py:400-561](../patcherbot/utils/multipipette_helper.py#L400-L561) |
| Units/stage/guard construction | [interface/pipettes.py:59-148](../patcherbot/interface/pipettes.py#L59-L148) |
| Write / read calibration pickle | [interface/pipettes.py:297-478](../patcherbot/interface/pipettes.py#L297-L478) |
| Geometry-vs-measured check | [interface/pipettes.py:583-643](../patcherbot/interface/pipettes.py#L583-L643) |
| `rotate()` (YAML geometry map) | [calibratedunit.py:318-373](../patcherbot/devices/manipulator/calibratedunit.py#L318-L373) |
| Pipette calibration fit → `M`, `r0` | [PipetteCalHelper.py:834-889](../patcherbot/devices/manipulator/helpers/PipetteCalHelper.py#L834-L889), [calibratedunit.py:544-585](../patcherbot/devices/manipulator/calibratedunit.py#L544-L585) |
| Stage calibration | [calibratedunit.py:1060-1088](../patcherbot/devices/manipulator/calibratedunit.py#L1060-L1088) |
| `locate_cell` | [controller/patch.py:1383-1453](../patcherbot/controller/patch.py#L1383-L1453) |
| GUI button sequences | [gui/patch.py:1015-1050](../patcherbot/gui/patch.py#L1015-L1050) |
| One AutoPatcher per pipette; protocol matrix | [controller/multi_patch.py](../patcherbot/controller/multi_patch.py) |
| Live test-pulse thread | [DAQ.py:26-177](../patcherbot/devices/amplifier/DAQ.py#L26-L177) |
| NiDAQ task setup / AO block | [DAQ.py:1182-1349](../patcherbot/devices/amplifier/DAQ.py#L1182-L1349) |
| Protocols | [DAQ.py:1639-2288](../patcherbot/devices/amplifier/DAQ.py#L1639-L2288) |
| Amplifier prepare/finish per protocol | [controller/patch.py:1000-1310](../patcherbot/controller/patch.py#L1000-L1310) |
| Live panel recording | [gui/graph.py:785-832](../patcherbot/gui/graph.py#L785-L832) |
