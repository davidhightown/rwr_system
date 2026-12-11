# `hand_control` package
Joint-level controllers for the hand
see Notion page [Hand Control Hello World](https://www.notion.so/Hand-control-hello-world-223bcc457b5880a4ad73e1b2e3dad025) for more detailed usage and tutorial

## ORCA v2 Hand
For standalone v2 chirp acquisition and offline validation (without ROS), see
the [ORCA characterization guide](../../experiments/orca/README.md).

The v2 hand is driven through the [orca_core](https://pypi.org/project/orca_core/) package. Install it once into the ROS environment. `--no-deps` is needed because orca_core asks for a newer numpy version than faive pins; it works with faive's numpy version.
```bash
pip install --no-deps orca_core==0.5.2
```

**1. Tension the tendons** (when needed, e.g. after assembly or when tendons are slack). Press Ctrl+C when done:
```bash
cd orca
python tensioning_v2.py
python tensioning_v2.py --hand baby   # the baby hand
```
The motors wind with the config's `calibration_current` and hold with its `max_current`; `--wind-current` and `--hold-current` override them for one run.

**Baby hand: use `tensioning_v3.py` instead.** It skips the winding (which pulled the baby hand's motors and spools up the tower until they tilted) and only holds the motors, at the config's `tension_hold_current` (1000 mA on the baby hand since 11 Dec: at the scaled 410 mA the motors gave way under the ratchet); without that key, at a current scaled to the spools: 900 mA × `spool_diameter_mm` / 18 mm. `--hold-current` overrides it for one run. `--wind` adds a winding in front of the hold, by joint: every finger joint opens until the motors stall, then closes (v2/orca_core turn every motor the same way, which on the baby hand, with 10 of 16 joints inverted, closed some joints while it opened others), at `--wind-current` (default: the scaled current, 410 mA on the baby hand; never above the holding current), for when the tendons need to be wound taut first. Watch the tower while it winds. Changes and reasons: [orca/TENSIONING_V3_CHANGES.md](orca/TENSIONING_V3_CHANGES.md).
```bash
python tensioning_v3.py --hand baby
python tensioning_v3.py --hand baby --wind --wind-current 300   # open, then close every joint (gently), then hold at 1000 mA
```

**2. Run the hand:** Pick ONE of the following, they cannot run together:

- **(a) Controller only:** for policies, teleop or your own nodes that publish to `/right/hand/policy_output`:
  ```bash
  ros2 launch hand_control orcahand_v2_controller_launch.yaml hand_chirality:=right launch_rviz:=true
  ```
- **(b) Joint GUI:** move each joint with sliders. This starts its own controller and RViz, so do not run (a) at the same time:
  ```bash
  ros2 launch experiments orcahand_v2_joint_gui.launch.py
  ```

**3. Calibration:** Without a stored calibration the hand calibrates automatically when (a) or (b) starts. After tensioning, recalibrate once by starting (a) with `calibrate:=true` (keep your hands clear while the joints move to their end stops). The calibration is saved as `calibration.yaml` next to the installed config (`install/hand_control/share/hand_control/orca/configs/orcahand_v2/right/`), so deleting `install/` means calibrating again. For the baby hand add `hand:=baby` (its calibration is in `.../configs/orcahand_baby/right/`); `calibration_current_ma:=1000` calibrates every joint with another current than the config's, for one run. A wrist that is already calibrated is skipped; add `calibrate_wrist:=true` to calibrate it again.

