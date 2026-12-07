# Baby hand → orca_core: measured joint ranges (handoff)

> **Updated 2026-12-07** for the newest Fusion model (Hand-Assembly-v2 v24, finger parts Index v43 / Middle v51 / Pinkie v35 / Thumb v29). Wrist adapter = **WristAdapter_V2 version 1** (94.6 mm tall, the one in use), not Fusion's newer version 2. See section 0 for what changed.

## 0. Changes since the 2026-11-27 package

- **Kinematics unchanged.** All joint axes and pivot points of the four fingers, the thumb base (cmc) and the wrist are identical within 0.08° / 0.005 mm. Joint names, zero points and signs are unchanged.
- **Joint ranges unchanged** (re-measured with the same method; differences ≤ 0.06°). The YAML values below are the new measurement.
- **Parts changed:** every PP/IP phalanx and the thumb AP/PP/DP gained ~20–27 mm³ (a feature on the back side, bbox ~2.6 mm larger). Carpal −50 mm³ (engraving). Knuckle links (AP-L) and thumb base (T-TP) unchanged. → new meshes and masses.
- **Wrist adapter: unchanged, still WristAdapter_V2 version 1** (94.6 mm tall, the adapter actually used; mesh, mass and `native_to_hand_matrix_cm` identical to the 2026-11-27 package). Fusion has a newer version 2 (30 Nov, 10 mm shorter below the ear bores, same bores and footprint); it is **not** used. The wrist range was measured with both versions and is identical (−57.44..34.62), because the stop is carpal vs the adapter's ear region, which did not change.
- **⚠ Fix: thumb pose in the old export was wrong.** In the 2026-11-27 `hand_model.json`/meshes the thumb was not actually at ORCA zero: Fusion silently left `thumb_cmc` at its saved CAD position, which is **ORCA thumb_cmc = −33.35°**. So the old thumb meshes (`thumb_tp/ap/pp/dp`) and the `thumb_abd`, `thumb_mcp`, `thumb_dip` axes were rotated 33.35° about the cmc axis. The new export verifies every joint value (thumb_cmc is 0.021° off, recorded in `export_pose_offset_from_orca_zero_deg`). **Anything built from the old export (MJCF/URDF, retargeting, kinematics) must be rebuilt from the new `hand_model.json`.** The joint ranges were never affected.

**Goal:** adapt the ORCA hand software ([orcahand/orca_core](https://github.com/orcahand/orca_core)) to a ~0.5× scaled "baby" version of the ORCA v2 hand.
This file contains the measured joint ranges (`joint_roms`) and neutral positions in orca_core's format, how they were obtained, and what is still unverified.

## 1. Values to use (ORCA v2 convention)

Degrees. 0 = straight finger / CAD pose, flexion positive, abduction positive = towards the pinky side.
Same joint names as `orca_core/models/v2/orcahand-right/config.yaml`.

```yaml
joint_roms:
  wrist: [-57.44, 34.62]        # ORCA v2: [-64.46, 38.51]
  thumb_cmc: [-46.29, 33.33]    # ORCA v2: [-40.86, 29.43]  (zero point chosen, see 4.)
  thumb_abd: [-20.12, 56.63]    # ORCA v2: [-14.72, 53.97]
  thumb_mcp: [-28.44, 104.00]   # ORCA v2: [-21.26, 103.93]
  thumb_dip: [-16.50, 105.69]   # ORCA v2: [-12.57, 106.29]
  index_abd: [-28.12, 27.69]    # ORCA v2: [-22.07, 28.64]
  index_mcp: [-28.44, 104.00]   # ORCA v2: [-22.75, 103.69]
  index_pip: [-16.50, 101.19]   # ORCA v2: [-9.01, 106.43]
  middle_abd: [-28.69, 27.44]   # ORCA v2: [-28.6, 24.72]
  middle_mcp: [-28.31, 103.69]  # ORCA v2: [-24.91, 100]
  middle_pip: [-16.50, 101.19]  # ORCA v2: [-12.5, 106.93]
  ring_abd: [-26.00, 28.13]     # ORCA v2: [-27.31, 21.48]
  ring_mcp: [-28.31, 103.69]    # ORCA v2: [-23.74, 101.55]
  ring_pip: [-16.50, 101.19]    # ORCA v2: [-12.8, 104.21]
  pinky_abd: [-28.12, 28.13]    # ORCA v2: [-30.86, 27.76]
  pinky_mcp: [-30.44, 101.81]   # ORCA v2: [-21.4, 100.76]
  pinky_pip: [-16.81, 98.31]    # ORCA v2: [-12.62, 108.4]

neutral_position:   # unchanged ORCA v2 orcahand-right values; all lie inside the ranges above
  wrist: -20
  thumb_cmc: 0
  thumb_abd: 50
  thumb_mcp: 33
  thumb_dip: 18
  index_abd: -14
  index_mcp: 2
  index_pip: 6
  middle_abd: -4
  middle_mcp: 2
  middle_pip: 4
  ring_abd: 10
  ring_mcp: -2
  ring_pip: 8
  pinky_abd: 22
  pinky_mcp: -4
  pinky_pip: -2
```

## 2. Where this goes in orca_core (as understood, verify in the repo)

- v2 models live in `orca_core/models/v2/<model>/config.yaml`; shared joint ranges are in `orca_core/models/v2/shared.yaml` (`joint_roms`, "for every hardware version").
- `hand_config.py` merges `shared.yaml` *under* the model config (`_deep_merge`), so `joint_roms` / `neutral_position` in the model's own `config.yaml` override the shared values. Suggested: create a new model folder for the baby hand (copy `orcahand-right`) and put the block above into its `config.yaml`.
- `BaseHandConfig.validate()` requires a ROM for every joint in `joint_ids` and rejects unknown joints; `clamp_joint_positions()` clamps joint commands to the ROM (verified in code).
- **Not verified yet:** how calibration uses `joint_roms` (whether motor end stops are mapped onto the ROM ends). This decides whether the values should be used as-is (current assumption: yes, no safety margin) or shrunk by a margin. Check the calibration code before relying on it.
- `shared.yaml` also has `joint_motor_travel_v21` (motor-shaft degrees per joint range). It depends on spool/tendon geometry and will likely differ on the scaled hand; calibration measures the real travel, but the defaults may need adjusting.

## 3. How the values were measured

Source: Fusion 360 project "Task X - Skin", folder `Hand-V2`:
`Hand-Assembly-v2` (carpal body `DorsalShell` + finger sub-assemblies `Index-v2.2`, `Middle-v2.2:1` (middle), `Middle-v2.2:2` (ring), `Pinkie-v2.2`, `Thumb-v2.2`) and, for the wrist, `Hand-Wrist-Assembly` (= Hand-Assembly-v2 + `WristAdapter_V2`; measured with version 1 on 27 Nov and version 2 on 7 Dec, same result).

- Collision sweep through the Fusion API: each revolute joint rotated in 2° steps both ways, Fusion interference check at every step, first contact refined by bisection to ~0.06°. Limit = last angle with < 0.2 mm³ new overlap. No safety margin.
- **Each finger "alone in the carpal":** a joint only counts collisions between its own finger and the carpal; other fingers are ignored (they would otherwise collide with each other first). Hidden reference bodies (`REF_*`) were ignored.
- All other joints stayed in the flat CAD pose during each sweep.
- Wrist: hand rotated about the carpal pivot axis inside the adapter ears; limit = carpal (`DorsalShell`) touching the adapter body. Fingers do not hit the adapter earlier.
- What stops each joint: abd = knuckle link vs carpal slot; MCP = proximal phalanx vs knuckle link; PIP/DIP = distal vs proximal phalanx; thumb_abd = T-AP vs T-TP; thumb_cmc and wrist = carpal/thumb base vs DorsalShell/adapter.
- Directions were verified geometrically (+5° probe of fingertip movement) and with images. In Fusion, finger MCP/PIP flexion is negative → ORCA = −Fusion for those joints.

Plausibility: flexion ranges match ORCA v2 within 0–5° (expected: the parts are scaled ORCA geometry and scaling keeps angles). Hyperextension is ~5° larger than ORCA's (ORCA's numbers are measured on real hardware with tendons/tolerances).

## 4. Confidence and open points

| Joints | Confidence | Why |
|---|---|---|
| all MCP / PIP / thumb_mcp / thumb_dip | high | clean contacts, sign verified twice, close to ORCA |
| finger abduction | fairly high | clean contacts; "positive = towards pinky" inferred from ORCA neutral values (index −14, pinky +22 = spread), not documented |
| wrist | fairly high | clean contacts; same asymmetry pattern as ORCA; gear parts / motor not in the assembly (could limit earlier) |
| thumb_abd | medium | range measured; 0 = CAD pose and sign inferred from ORCA's range pattern + probe |
| thumb_cmc | low | total range 79.6° measured; **zero point chosen** so the range splits like ORCA (58 % / 42 %); "positive = towards palm" is an assumption |

Only CAD solids collide: tendons, springs, screws and anything not modelled are not included. Expect the printed hand to reach a few degrees less, mainly in hyperextension.

## 5. Kinematic model export (for orca_sim / MJCF / URDF, retargeting, RL)

Delivered with this file (`baby_hand_model_export.zip`):

- `hand_model.json` - full kinematic + inertial description
- `meshes/*.stl` - 18 binary STL files (mm), **all in the hand frame** (verified 2026-12-07: mesh centre of mass matches Fusion's within 0.006 mm, volume within 0.12 %)
- `orca_zero_pose.png` - the pose all data refers to

**Frame:** "hand frame" = Hand-Assembly-v2 root frame with every joint at ORCA zero. +Z = finger direction, +Y = palm side, +X = pinky side (right hand). Units: mm, deg, kg, inertia kg·m² about the centre of mass.

**Joints** (`joints[]`, 17 incl. `wrist`): `parent`, `child`, `point_on_axis_mm`, `axis_orca_positive` (unit vector, right-hand rule: rotating the child by +q about this axis through that point = ORCA angle q), `range_deg`, `neutral_deg`. Axes were measured from the real motion of each child link (+10° probe), not read from joint settings.
Tree: `wrist_adapter` →(wrist)→ `carpal` → `<finger>_ap` (abd) → `<finger>_pp` (mcp) → `<finger>_ip` (pip) for index/middle/ring/pinky; thumb: `carpal` → `thumb_tp` (cmc) → `thumb_ap` (abd) → `thumb_pp` (mcp) → `thumb_dp` (dip).
Wrist: axis −X through (2.5, 0.939, −27.25) mm (carpal pivot), adapter placement verified in Fusion (no overlap at zero).

**Links** (`links{}`): `stl`, `mass_kg` / `principal_moments_kg_m2` (Fusion material = default *Steel*, 7850 kg/m³ - **not the real material**), `mass_kg_print` / `principal_moments_kg_m2_print` (rescaled to solid PLA, 1240 kg/m³), `com_mm`, `principal_axes` (rows = axes of the three moments), `volume_mm3`, `bbox_mm`. For `wrist_adapter`, COM/axes/bbox are in the adapter's own design frame - map with `native_to_hand_matrix_cm` (4×4 row-major, translation in cm; adapter version 1: rotation −90° about Z + translation (2.5, 0.939, −115.375) mm, ear-bore axis at native z = 88.125 mm); its STL is already in the hand frame. `export_pose_offset_from_orca_zero_deg` lists the tiny residual joint offsets of the exported pose (≤ 0.021°).

**Building an MJCF from this:** put each body frame at its joint's `point_on_axis_mm` with world-aligned orientation (body pos = own point − parent's point), joint `axis` = `axis_orca_positive`, `range` = `range_deg` (convert to rad if the file uses radians - orca_sim's v2 `right.mjcf` does), mesh `pos` = −(body's world point) so the hand-frame STL lands correctly, `inertial` from `com_mm` (minus body point) + principal moments/axes. Scale mm → m. Copy naming/actuator structure from `orca_sim/src/orca_sim/models/v2/right.mjcf`.

**Masses / real material:** printed parts are not solid. Best: weigh each printed part and scale that link's mass and inertia by `measured_mass / mass_kg` (inertia scales the same way for a uniform fill; infill makes it only approximate). Otherwise use the PLA values with an effective density for your infill.

**Not in the CAD (must come from elsewhere):** tendons/spools (motor↔joint ratio, `joint_motor_travel`), motor/actuator parameters, friction/damping/contact parameters, wrist gear parts and motor.

## 6. Suggested next steps

1. Read orca_core's calibration code to confirm how `joint_roms` is used (margin or not).
2. Create the baby-hand model config with the values above (keep `wrist`).
3. On the real hand, command each joint slightly positive and check the direction, especially abduction, thumb_cmc, thumb_abd and wrist.
4. Run calibration and compare the measured ranges with these values.
