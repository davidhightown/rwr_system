# Fusion 360 exports of the baby hand (task x)

One folder per export, with the small files `build_from_fusion.py` reads, kept for reproducibility:

| Folder | Fusion model | |
|---|---|---|
| `2026-12-07/` | Hand-Assembly-v2 v24, WristAdapter_V2 version 1 | **current** (model v2): the models in `..` are built from it |
| `2026-11-27/` | Hand-Assembly-v2 | model v1: its thumb is rotated 33.35 deg about `thumb_cmc` (Fusion left the thumb at its CAD position, see `2026-12-07/baby_hand_orca_handoff.md`, section 0) |

Each folder:

- `hand_model.json`: links, joint pivots and axes, masses (hand frame: +z fingers, +y palm, +x pinky side).
- `baby_hand_joint_roms.yaml`: joint ranges from the Fusion collision sweep (abduction counted towards the pinky; the
  hand config and the URDF use ORCA's convention, towards the thumb).
- `baby_hand_orca_handoff.md`: how the ranges were measured, what changed, what is unverified.
- `orca_zero_pose.png`: the zero pose.

The exports' `meshes/*.stl` (46 MB) are not in the repo (task_x/baby_hand_model_export and
task_x/baby_hand_model_export_v2 on the laptop); the reduced meshes the models use are in `../meshes/`. To rebuild the
models, put an export's original meshes into a `meshes/` folder next to its files and run
`python ../build_from_fusion.py <that folder>`. The build is deterministic: the 27 Nov export rebuilds the v1 models
byte for byte (they are also in git before the commit that added `2026-12-07/`).

Simulation: faive_lab's `scripts/convert_baby_hand.py --version v2 sim/orcahand_baby_sim.urdf` makes the USD of the
version; faive_lab keeps one USD folder per version, `assets/data/orca_baby_<version>` (`ORCA_BABY_MODEL=v1|v2`, see `assets/orca_baby.py` there).
