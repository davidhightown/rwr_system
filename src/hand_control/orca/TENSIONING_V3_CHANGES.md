# Tensioning v3 and lower calibration current for the baby hand (9 Dec 2026)

## Why

We ran `tensioning_v2.py --hand baby` and then calibration twice. Both times the result was the same:
- The tendons ended up slacker than before.
- The motors and spools were pulled towards the top of the tower and are now tilted sideways.

`tensioning_v2.py` uses orca_core's `run_tension`. Before it holds the motors, it winds every finger motor at the same time: first in one direction until the motor stalls, then in the other. It winds with `calibration_current`, which was 800 mA. Each direction runs until the motors stall or for up to 20 s.

The tendon force is the motor torque divided by the spool radius. The baby hand's spools are 8.2 mm in diameter, against 18 mm on the official ORCA v2. So the same current pulls about 18 / 8.2 = 2.2 times harder on a tendon. On the baby hand, 800 mA pulled about 1.8 times as hard as the official ORCA's 900 mA, and that force acted on all 16 finger motors at the same time.

## Scaling rule

Each current is scaled so that a tendon gets the same force as on the official ORCA v2:

    current = ORCA v2 current x spool_diameter_mm / 18 mm = ORCA v2 current x 0.456   (baby hand)

orca_core's default for Feetech motors is 900 mA, both for holding (`max_current`) and for calibration (`calibration_current`). Scaled: 900 x 0.456 = 410 mA.

This assumes the motor torque is proportional to the current. That holds only approximately, and the small joints also have a different amount of friction. Treat 410 mA as a starting point, not as a measured value.

## Changes

| File | Change | Before | After |
|---|---|---|---|
| `src/hand_control/orca/tensioning_v3.py` | New script. It calls `hand.tension(move_motors=False)`: no winding, only holding. | (v2: winds both ways, then holds) | holds only |
| `src/hand_control/orca/tensioning_v3.py` | Holding current = 900 mA x `spool_diameter_mm` / 18 mm, limited to `safety_max_current_ma`. `--hold-current` overrides it for one run. | v2 baby: 900 mA (`max_current`) | **410 mA** |
| `configs/orcahand_baby/right/config.yaml` | New key `spool_diameter_mm`. rwr_system reads it; orca_core ignores it. Configs without the key count as 18 mm. | – | `8.2` |
| `configs/orcahand_baby/right/config.yaml` | `calibration_current`: drives every joint, the wrist included, into its end stops. It is also v2's winding current. | 800 mA | **410 mA** |
| `configs/orcahand_baby/right/config.yaml` | `calibration_retry_current`: re-drives a joint that stopped short, at 1.5 x `calibration_current` (orca_core's own rule). It must stay above `calibration_current`. | 900 mA | **615 mA** |
| `configs/orcahand_baby/right/config.yaml` | New key `wrist_calibration_current`. The wrist motor has the **original 18 mm spool**, and its wrist-side gear is 0.74x the original radius. Before this, the wrist used the fingers' 410 mA, which gave 46 % of the ORCA's tendon force and 34 % of its wrist torque. It stopped after 16–18° of motor travel in both runs of 9 Dec. 900 mA restores the ORCA's tendon force on the same spool. The original wrist torque would take 900 / 0.74 = 1216 mA, which is above `safety_max_current_ma`. `calibration_current_ma:=` doesn't change this value. | 410 mA (followed `calibration_current`) | **900 mA** |
| `configs/orcahand_baby/right/config.yaml` | `max_current`: the operating current-limit of every motor except the wrist. Scaled to the spools like the others, as agreed with the team on 9 Dec. It's the current used by the controller, policies, demos and evaluations, unless they override it. | 900 mA | **410 mA** |
| `configs/orcahand_baby/right/config.yaml` | New key `wrist_max_current`: the wrist motor's own operating current-limit. orca_core has only one `max_current` for all motors, so rwr_system's hand controller writes this one to the wrist afterwards. It's limited to `safety_max_current_ma`. | 900 mA (as `max_current`) | **900 mA** |
| `configs/orcahand_baby/right/config.yaml` | `wrist_max_current` and `wrist_calibration_current` raised by 100 mA after the slider check, a small step of about +11 % force. The ceiling stays at `safety_max_current_ma` 1200 mA. | 900 mA | **1000 mA** |
| `configs/orcahand_baby/right/config.yaml` | `joint_to_motor_map`: the signs of the four finger abductions flipped. In the slider check they moved opposite to the sliders. This restores the signs from before 27 Nov. `thumb_abd` is unchanged. The abductions need a new calibration afterwards. | index −15, middle 6, ring −7, pinky 12 | **index 15, middle −6, ring 7, pinky −12** |
| `configs/orcahand_baby/right/config.yaml`, `tensioning_v3.py` | New key `tension_hold_current` (11 Dec): v3's holding current, replacing the scaled 410 mA. At 410 mA the motors gave way under the ratchet. Applies to every motor, the wrist included (18 mm spool, which the 410 mA held too weakly anyway). The winding (`--wind`) keeps the scaled 410 mA by default. `--hold-current` still overrides it for one run. | 410 mA (scaled) | **1000 mA** |
| `src/hand_control/orca/hand_controller_v2.py` | Reads `wrist_max_current`. After `init_joints`, which writes one `max_current` to every motor, the new `_set_max_currents` writes a list with one value per motor: the finger current (`max_current_ma` or `max_current`) on every motor and `wrist_max_current` on the wrist. A `max_current_ma` override, for example a demo yaml's `max_current`, now only changes the fingers when `wrist_max_current` is set. Without the key, nothing changes: every motor gets one value, as before. | | |
| `src/hand_control/hand_control_node.py` | The start-up log line also shows the wrist's current. | | |
| `experiments/cfgs/demo_baby.yaml`, `README.md` (demo `max_current`) | The comments say that `max_current` is the fingers' limit and that the wrist keeps `wrist_max_current`. | | |
| `src/hand_control/README.md`, `README.md` | Point to `tensioning_v3.py` for the baby hand and link to this file. | v2 | v3 |

## Unchanged, on purpose

- **`tensioning_v2.py`** is unchanged, so it still works for the full-size ORCA v2 hand. On the baby hand it now winds at 410 mA, because it reads the lowered `calibration_current`.
- **`max_current`**: at first this file left it unchanged. It was later lowered to 410 mA for the fingers, with the wrist kept at 900 mA (see the table above), as agreed with the team. Policies trained or tuned at 900 mA may behave differently at 410 mA. The simulation isn't fit to either value.
- **Scripts that use orca_core directly** (`chirp.py`, `chirp_all.py`, `motor_check.py`) don't go through the hand controller, so they don't read `wrist_max_current`.
  - `chirp.py` and `chirp_all.py` drive the fingers at `max_current` (410 mA). Since 10 Dec they also write `wrist_max_current` (1000 mA) to the wrist after `init_joints`, as the hand controller does; before, the wrist ran at 410 mA in the chirps.
  - `motor_check.py` uses its own `--current` (700 mA by default) on the motor it checks.
- **`safety_max_current_ma: 1200`** is unchanged. It is the ceiling for every current a script sets, and v3's holding current is limited to it too.
- **The full-size `orcahand_v2` config** is unchanged. It has no `spool_diameter_mm`, so v3 counts it as 18 mm and holds at 900 mA. That is orca_core's default, below the 1200 mA that v2 used.

## How to use it

1. Straighten the tilted motors and spools, and check the mounts before you tension again.
2. Run `python src/hand_control/orca/tensioning_v3.py --hand baby`. Turn each top spool clockwise with the ratchet until the tendon feels firm. Press Ctrl+C when you're done.
   - To wind the tendons taut first, as v2 does, add `--wind` (10 Dec). The finger joints then open until the motors stall, then close (up to 20 s each way), before the hold. The winding goes by joint, not by motor: orca_core's winding turns every finger motor the same way and ignores `joint_to_motor_map`'s signs. On the full-size hand only 3 of the 16 finger joints are inverted, so its fingers open and close almost together; on the baby hand 10 of 16 are, so v2's winding closed some joints while it opened others. v3 turns each motor in its joint's direction, with orca_core's stall test, time limit and gradual release. They wind at `--wind-current`, by default the scaled current (410 mA, against the 800 mA that tilted the tower on 9 Dec; since 11 Dec not the 1000 mA hold); it can't be above the holding current. Try `--wind --wind-current 300` first and press Ctrl+C if a motor or spool starts to lift.
3. Calibrate: `ros2 launch hand_control orcahand_v2_controller_launch.yaml hand:=baby calibrate:=true calibrate_wrist:=true`.
   - Rebuild first if `install/` doesn't symlink the config: `colcon build --symlink-install --packages-select hand_control`.
4. If a joint stops short of its end stop (a short-travel warning, or its travel far below that of similar joints):
   - First check that its tendon isn't over-tensioned.
   - Then try a higher current for one run: `calibration_current_ma:=500`, then 600.
   - Record the value that works here and in `config.yaml`.

## Calibration runs of 9 Dec (WSL, usbip)

Runs 1 and 2 used `calibration_current` 410 mA, and the wrist also ran at 410 mA. Before the second run, `tensioning_v3.py` was used.

| Run | Problems |
|---|---|
| 1 | `ring_mcp` stopped at 15° (the other MCPs reached about 120°). The wrist reached 16°. Motor 5 (`thumb_dip`) failed its zero reset (`result=-6`, RX timeout). |
| 2 | `ring_mcp` reached 131°. `pinky_mcp` stopped at 56°. The wrist reached 18°. Motors 2, 3, 8 and 12 failed their zero reset. Their travels in `calibration.yaml` are run 1's values carried over, identical to 0.01°, not new measurements. |

| 3 | Fingers at 410 mA, **wrist at 900 mA** (`wrist_calibration_current`), and `max_current` set to 410 mA for the fingers and 900 mA for the wrist. `calibration.yaml` was deleted first. **All 17 joints calibrated. No zero resets failed and no sync reads failed.** Wrist 98.3° (before: 16–18°). MCPs 129 / 124 / 142 / 116°. PIPs 145 / 107 / 122 / 94° (a wide spread, to check with the sliders). Abductions 52 / 40 / 48 / 56°. Thumb cmc 81°, abd 45°, mcp 132°, dip 112°. |

A read-only link test after run 2 (510 pings and 300 full-hand sync reads, with the hand idle) lost no packets. The slowest reply took 28 ms, against the SDK's 50 ms timeout. So the zero-reset timeouts only happen under calibration load, and their cause is still open: power under load, the EEPROM write behind the command, or usbip under heavy traffic. Delete `calibration.yaml` before each run, so that motors that fail show up as missing instead of keeping old values.

## Reference calibration of 11 Dec: spools held on both sides (the new default)

On 11 Dec the spools were changed to be **held on both sides**. Before, they were held on one side only, tilted, and were pulled up the tower under load. Calibration measures **motor** travel, and the part of each turn that went into lifting the spool counted as travel, so **the travels of 9 Dec (above) were inflated and are no longer a reference**. With the new spools the motor turns less for the same joint motion, so the travels come out smaller (most clearly `thumb_cmc`: about 89° before, about 50–59° now).

Tensioned with `tensioning_v3.py` holding at 1000 mA (`tension_hold_current`; at 410 mA the motors gave way under the ratchet), then calibrated four times at `calibration_current` 410 mA and `wrist_calibration_current` 1000 mA. Between the third and the fourth run, the index, middle and ring abductions were re-tensioned. No run had a zero-reset failure. The fourth run (18:13) is the reference. It is saved as [`configs/orcahand_baby/right/calibration_reference.yaml`](configs/orcahand_baby/right/calibration_reference.yaml); the controller still uses the `calibration.yaml` it writes to `install/`.

| Joint | 17:53 | 17:58 | 18:08 | **18:13 (reference)** |
|---|---|---|---|---|
| thumb_cmc / abd / mcp / dip | 58.0 / 60.8 / 121.5 / 93.9 | 50.3 / 65.6 / 125.5 / 97.9 | 58.1 / 65.3 / 127.8 / 99.5 | **59.2 / 66.4 / 127.2 / 99.7** |
| abd index / middle / ring / pinky | 51.5 / 45.4 / 52.3 / 49.5 | 52.4 / 51.2 / 57.0 / 49.9 | 46.2 / 44.7 / 39.6 / 50.2 | **46.4 / 46.3 / 39.1 / 50.0** |
| mcp index / middle / ring / pinky | 131.4 / 126.0 / 125.9 / 108.7 | 136.3 / 128.9 / 129.8 / 109.5 | 139.8 / 130.9 / 131.1 / 110.9 | **138.0 / 131.1 / 131.7 / 112.2** |
| pip index / middle / ring / pinky | 127.8 / 110.7 / 95.0 / 88.6 | 137.1 / 110.5 / 101.2 / 89.0 | 138.7 / 113.8 / 103.9 / 90.9 | **138.3 / 114.1 / 104.2 / 91.5** |
| wrist | 104.4 | 102.9 | 96.9 | **100.6** |

Motor travel in degrees. The last two runs agree within about 2° (the wrist within 4°). `ring_abd` (39°) is the lowest abduction in both, before and after its re-tensioning, so it looks like the joint's real travel with its current tendon length rather than an early stall. For a new calibration: compare each joint with the reference column; one far below it stopped short of its end stop (check its tendon first).

## Results

| Date | Hold current | Calibration current | Tendons after | Motors and spools | Notes |
|---|---|---|---|---|---|
| 11 Dec | 1000 mA (`tension_hold_current`) | 410 mA, wrist 1000 mA | index, middle and ring abductions re-tensioned after the third calibration | new spools, held on both sides | the reference calibration above |
