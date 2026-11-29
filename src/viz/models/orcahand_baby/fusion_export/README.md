# Fusion 360 export of the baby hand (task x, 27 Nov 2026)

The small files of the export `build_from_fusion.py` reads, kept for reproducibility:

- `hand_model.json`: links, joint pivots and axes, masses (hand frame: +z fingers, +y palm, +x pinky side).
- `baby_hand_joint_roms.yaml`: joint ranges from the Fusion collision sweep (abduction counted towards the pinky; the
  hand config and the URDF use ORCA's convention, towards the thumb).
- `baby_hand_orca_handoff.md`: how the ranges were measured and what is unverified.
- `orca_zero_pose.png`: the zero pose.

The export's `meshes/*.stl` (46 MB) are not in the repo; the reduced meshes the models use are in `../meshes/`. To
rebuild the models, put the original meshes into a `meshes/` folder next to these files and run
`python ../build_from_fusion.py <that folder>`.
