# RWR System

Code for the [Real-World Robotics](https://rwr.ethz.ch/) class (RWR 2026) with the ORCA v2 hand:

- **Reinforcement learning:** run a policy trained in simulation on the real hand (cube spin), with camera-based cube detection.
- **Imitation learning:** teleoperate the hand (Rokoko glove) and the Franka arm, record demonstrations, and run the trained policy.

The code of the RWR 2024 class is kept under the git tag [`rwr2024`](https://github.com/srl-ethz/rwr_system/tree/rwr2024).

## Repository layout

| Folder | ROS package | Content |
|---|---|---|
| `src/hand_control` | `hand_control` | ORCA v2 hand controller (through [orca_core](https://pypi.org/project/orca_core/)), Franka gripper, tensioning |
| `src/ingress` | `ingress` | Sensor input: OAK-D and ZED cameras, Rokoko glove, webcam hand tracking (MediaPipe) |
| `src/retargeter` | `retargeter` | Maps the human hand keypoints to the hand's joint angles, with tools to tune and calibrate it |
| `src/logger` | `logger` | Records ROS topics during demonstrations and converts them to HDF5 |
| `src/viz` | `viz` | Robot models (ORCA v2, Franka, cube), RViz configs, joint visualization |
| `src/common` | | Shared Python utilities |
| `experiments` | `experiments` | Launch files, configs and scripts for the tasks |
| `tests` | `faive_test` | Retargeter replay test, ORCA v2 chirp tests |
| `third_party/franka_msgs` | `franka_msgs` | Franka message definitions |

The Python package is called `faive_system` (e.g. `from faive_system.src.common.utils import ...`).

## Installation (Linux)

1. Create the `src` folder of your ROS 2 workspace and clone the repository into it:
   ```bash
       mkdir -p ~/ros_ws/src
       cd ~/ros_ws/src
       git clone https://github.com/srl-ethz/rwr_system.git
   ```
2. Set up a ROS 2 Jazzy environment, e.g. with pixi following [Getting Started with RoboStack](https://robostack.github.io/GettingStarted.html). With pixi, prefix the commands below with `pixi run` and run them from `~/ros_ws`.
3. Install the ROS dependencies:
   ```bash
       pixi add pip ros-jazzy-rosidl-typesupport-c ros-jazzy-joint-state-publisher-gui ros-jazzy-xacro
       pixi run which pip   # should print ~/ros_ws/.pixi/envs/default/bin/pip or similar
   ```
   ```
   If `which pip` prints another pip, comment out the conda/mamba setup in `~/.bashrc` or `~/.zshrc`.
   ```
4. Install the Python dependencies:
   ```bash
       pixi run pip install -e './src/rwr_system[all]'
       # the ORCA v2 driver. --no-deps: orca_core asks for a newer numpy than this package pins, but works with it
       pixi run pip install --no-deps orca_core==0.5.2
   ```
5. Build the workspace and source it:
   ```bash
       cd ~/ros_ws
       pixi run colcon build --symlink-install
       source install/setup.bash
   ```
   ```
   With pixi, add the source step to `~/ros_ws/pixi.toml` instead:

   If the build fails after changes, remove `build/`, `install/` and `log/` and build again.
   ```
6. For the RL task, download the cube detector's model files once:
   ```bash
       ./src/rwr_system/experiments/rl_inference/pose_estimation/download_models.sh
   ```
7. For the real-hand evaluation's results on [W&B](https://wandb.ai) (project `rwr-skin/real_hand_eval`), log in once with your API key from [wandb.ai/authorize](https://wandb.ai/authorize). `wandb` comes with the `[all]` install of step 4:
   ```bash
       pixi run wandb login
   ```
   ```
   You need to be a member of the `rwr-skin` team: `pixi run python -c "import wandb; print(wandb.Api().viewer.teams)"` should list it.
   ```

Run nodes with `ros2 run <package> <file>` and launch files with `ros2 launch <package> <launch file>`.

### Installation (Apple Silicon/macOS)

The commands to run the system are the same as on Linux; the code selects the platform's libraries and GPU by itself. Only the installation differs:

1. Clone the repository as in step 1 above, then create the environment (ROS 2 Jazzy, PyTorch and the other dependencies) with [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html):
   ```bash
       cd ~/ros_ws/src/rwr_system
       micromamba create -f environment-macos.yml
       micromamba activate rwr_jazzy
       pip install --no-deps -e .
   ```
2. Build the workspace and source it. In zsh, use `setup.zsh`:
   ```bash
       cd ~/ros_ws
       colcon build --symlink-install --packages-select ingress hand_control viz experiments
       source install/setup.zsh
   ```
   ```
   If the repository is not in `~/ros_ws/src`, add `--base-paths /path/to/rwr_system` to the build command. In each new terminal, run `micromamba activate rwr_jazzy` and the `source` line again.
   ```
3. For the RL task, download the cube detector's model files (step 6 above).
4. For the real-hand evaluation's results on W&B, log in once (step 7 above). An environment created before `wandb` was added to `environment-macos.yml` needs it installed first:
   ```bash
       micromamba activate rwr_jazzy
       pip install wandb   # only for an older environment
       wandb login
   ```

Differences to Linux:

- **DDS:** the environment sets `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`, because FastDDS delivers no camera images with macOS's default UDP limits. All machines in a ROS network must use the same setting.
- **Cube detector:** it runs on the Mac's GPU (MPS). A benchmark of the model on an M4 reached about 5.5 Hz, far below the 20 Hz of the policy, so use the Linux robot PC for the full cube spin system. To check the rate with a cube in view: `ros2 topic hz /cube_detection_node/cube_markers`.
- **Serial port:** the Linux low-latency setting of the serial port may not apply on macOS. Check with `ros2 topic hz /right/hand/joint_position_from_motor` that the joint state rate is high enough. The hand's controller board appears as two `usbmodem` ports; `port: auto` selects the motor port.
- **Message libraries:** macOS removes `DYLD_LIBRARY_PATH` from nodes started through `#!/usr/bin/env python3`, which makes this workspace's message types (e.g. `ingress.msg`) fail to load with `invalid allocator` or `type_support is null`. A node that uses them must call `restore_library_path_on_macos()` from `faive_system.src.common.ros_utils` at the top of the script. It does nothing on Linux.

For the chirp recorder on macOS, see [experiments/orca/README.md](experiments/orca/README.md).

## The hand

Do these steps in order after the assembly, and repeat them from step 1 when the tendons are slack. Only one program can use the hand's serial port at a time, so stop each step before you start the next. Source the workspace first (see Installation). Run the `python` commands from the repository root.

Make sure that the servo wiring is correct before you connect the power: the servos have no reverse-polarity protection.

1. **Tension the tendons.** The motors wind the tendons taut and then hold them under current. With the 3D-printed ratchet, turn the top spool of each servo clockwise until the tendon feels firm, and no further: too much tension makes joints stall before their end stops in calibration. Press Ctrl+C when done:
   ```bash
       python src/hand_control/orca/tensioning_v2.py
       python src/hand_control/orca/tensioning_v3.py --hand baby   # the baby hand: no winding (--wind adds it), see the baby hand section
   ```
   ```
   `Motor ID N has not been fully calibrated` for all motors is normal here: this script reads the source config folder, and the calibration is in `install/`. Tensioning does not use it.
   ```
2. **Calibrate the hand** once after tensioning. The joints move to their end stops, so keep your fingers clear:
   ```bash
       ros2 launch hand_control orcahand_v2_controller_launch.yaml hand_chirality:=right calibrate:=true launch_rviz:=false
   ```
   ```
   The result is saved as `calibration.yaml` next to the installed config, so deleting `install/` means calibrating again. When it is finished, press Ctrl+C and compare the measured motor travel of equivalent joints:

   `calibrated: true` does not show that the result is good. A joint far below its neighbours stopped before its end stop (on our hand, the PIP joints measure about 90 to 100 degrees), see Troubleshooting in [experiments/README.md](experiments/README.md). Fix it and calibrate again before you continue.
   ```
3. **Move each joint** with the sliders and check that it moves correctly and over its full range:
   ```bash
       ros2 launch experiments orcahand_v2_joint_gui.launch.py
   ```
   ```
   Then stop the GUI.
   ```
4. **Record chirps for system identification.** The recorder uses `orca_core` directly, without ROS. Remove all loads from the hand and leave it room to move. See [experiments/orca/README.md](experiments/orca/README.md) for the details.
   ```bash
       # show the plan without moving
       python experiments/orca/chirp_all.py

       # test one joint with a small amplitude
       python experiments/orca/chirp_all.py --joints index_mcp --amplitude-deg 3 --execute

       # record all 17 joints, about 6 minutes
       python experiments/orca/chirp_all.py --execute

       # optional: no ramp to each joint's first chirp sample
       python experiments/orca/chirp_all.py --no-ramp --execute
   ```
   ```
   With `--no-ramp`, each joint jumps to its first chirp sample at full motor speed, and the previous joint snaps back to neutral, so test it on one joint with a small amplitude first. The recorded sweep is the same, so the fit does not change.

   **The default single-joint chirp** (the recorder's first version) is still `experiments/orca/chirp.py`: one joint (`index_mcp` by default, `--joints` for others), a logarithmic chirp from 0.1 to 5 Hz over 20 s, ±10° about the middle of the joint's range, commands at 20 Hz, the other joints at neutral, a ramp of about 1 s to the first sample and 1 s to settle:

   It writes `logs/chirp_v2/<UTC time>/chirp_index_mcp_*.csv` (`timestamp`, `commanded_position`, `measured_position`: one row per command, the file the fit reads) and `metadata.json`. Since then it also does the following, none of which changes the sweep:
   ```
   - **Servo ramp:** after start-up it writes `servo_acceleration_raw` from `config.yaml` (150) to every motor and records it. This is the same value `orca_core` 0.5.2 writes by itself, so the motors behave as in the first version.
   - **Fast reads:** between commands it reads the joint at 100 Hz, as the deployment controller does, into `fast_*.csv` with the motor's velocity and current. `--read-hz 20` turns this off, so the bus carries exactly the first version's traffic.
   - **Abduction joints** (`*_abd`): the neighbouring fingers spread so they do not touch the swept finger, and the sweep centre may move off the middle of the range. `--abd-gap-deg 0` keeps them at neutral and the centre in the middle, as in the first version.
   - **Optional extras, off by default:** step tests after the chirp (`--steps-deg`) and `--no-ramp`.

      After the run, the script shows a table and `overview.png`, and asks whether the run was good. Answer `n` only if the run itself was disturbed (bumped, loaded, loose cable): a genuine outlier is still a good run, and it is what you want to measure. The answer goes into the folder name, so `ls -d logs/chirp_v2/*_good` lists the good runs. Press Enter to decide later and rename the folder yourself, and do not tag test runs as good. Each folder has the `config.yaml` and `calibration.yaml` of that run, and its name has the start time in UTC. `logs/chirp_v2/` is ignored by git, so copy the runs somewhere safe. See [experiments/orca/README.md](experiments/orca/README.md).
5. **Fit the joint parameters** on the training computer, in the Python environment with Isaac Lab, from `scripts/motor_param_characterization` in `rwr_faive_lab`. Install the fit's packages once with `python -m pip install scikit-optimize pandas`. The simulator's joint names have the prefix `right_`:
   ```bash
       for j in wrist thumb_cmc thumb_abd thumb_mcp thumb_dip middle_abd middle_mcp middle_pip; do
         python optimization.py --joint_name right_$j --ground_truth <run_dir>/chirp_${j}_*.csv
       done
   ```
   ```
   The output shows the best parameters, and `logs/optimizations/<joint>_<timestamp>/frf_comparison.png` compares them with the real hand. If a best value is at the limit of its range, make the range larger in `optimization.py` and fit again. If you change the chirp on the real hand, also change it in `chirp_characterization.py`.
   ```
6. **Use the parameters.** Write them into `source/faive_lab/faive_lab/assets/orca_v2.py` in `rwr_faive_lab` (the values of the finger you fit also apply to the other three fingers), then train the policy again.

If something fails, see Troubleshooting in [experiments/README.md](experiments/README.md).

To check the hand without teleop or a policy, `experiments/fixed_command.py` publishes fixed joint poses (edit the poses in the script), and `ros2 run experiments command_gui.py -n 17 -t policy_output` moves each joint with a slider.

## Reinforcement learning: cube spin

Run a policy trained in faive_lab on the hand, detect the cube, and calibrate the camera: see [experiments/README.md](experiments/README.md).

### Deploy and evaluate policies on the real hand

`experiments/rl_inference/eval_policies.py` runs exported policies one after another on the hand for 60 s each, counts the cube's turns with the camera from above, and uploads the results to W&B. One command starts the hand controller, the camera and a live window; do not start them yourself. Details (start pose, drops, heat pauses, all result columns): [experiments/README.md](experiments/README.md#evaluate-policies-on-the-real-hand).

The same script runs all three kinds of policies. It tells them apart by their input size and the training info in the `.json` next to each file, and sets aside every model it cannot run with the arguments given, naming the arguments that would run it (e.g. `not evaluated: a distilled student with an LSTM: try --mode student`).

| Policies | Trained in (W&B) | Saved to | Evaluate every untested one |
|---|---|---|---|
| [Proprioceptive](#proprioceptive-policies): spin about z, 74 observations | `rwr-skin/orca_proprio` | `models_proprio/` | `eval_policies.py` |
| [Exteroceptive](#exteroceptive-policies-with-the-cube-pose): spin about z, 82 observations (the 74 and the cube pose) | `rwr-skin/orca_extero` | `models_extero/` | `eval_policies.py --models-dir models_extero --calibration CAM_T_TAG.npy` |
| [Optional tasks](#optional-tasks-and-special-modes): all axes, goals; also students, history, other action alpha | `rwr-skin/orca_optional` (older ones in `orca_proprio`) | `models_proprio/` | `eval_policies.py --mode MODE` (+ `--calibration` for those with the cube pose) |

Run every command from the repository root in a sourced terminal (`source ~/ros_ws/install/setup.zsh`, for the hand controller). Without model names, the script lists the models in `--models-dir` (default `models_proprio/`) with no run on W&B yet (none of the same file and none of the same name), and after Enter evaluates those it can run and uploads each run; `--dry-run` only prints the list. With model names (looked up in `--models-dir`; a path works too) it runs just those, and uploads them only with `--wandb`.

#### Common steps

1. **Download the new policies.** Training logs every exported policy as a W&B artifact in `rwr-skin/orca_proprio`, `rwr-skin/orca_extero` or `rwr-skin/orca_optional`. This copies those not yet here to `models_proprio/<name>_policy.pt` (proprio and optional) or `models_extero/<name>_policy.pt` (extero), with `<name>_policy.json` next to each: artifact, training run, checkpoint, commit, and what the training run used (action alpha, actor observations, history, commands, the axes reached by an axis curriculum). Files already there are left alone. Both folders are git-ignored.
   ```bash
   python experiments/rl_inference/download_policies.py                  # all three projects; --dry-run: only list the new ones
   python experiments/rl_inference/download_policies.py --only optional  # one project: proprio, extero or optional
   python experiments/rl_inference/download_policies.py --update-info    # add the training info to older .json files
   ```
2. **Check the setup** (the hand is calibrated, the camera looks down at the palm on a USB 3 port, the W&B login of the installation is done):
   ```bash
   python experiments/rl_inference/eval_policies.py --camera-only   # the cube is found; the hand is not started
   python experiments/rl_inference/eval_policies.py --pose-only     # the hand goes to the start pose, torque off
   ```
3. **Evaluate** with the commands in the section of your policies: [proprio](#proprioceptive-policies), [extero](#exteroceptive-policies-with-the-cube-pose) or [optional](#optional-tasks-and-special-modes).
4. **Run.** Put the cube in the palm; each run starts by itself when the cube lies still and the motors are cool enough. If the cube falls, put it back: the run goes on. At the third drop the run ends and the next policy starts (`--max-drops 2`). Keys in the window: space = start or continue now, `n` = next policy, `q` = quit. Ctrl+C switches the torque off and stops.
5. **Results.** Locally in `logs/real_eval/` (`results.csv` and a folder per run with the video). On W&B in [rwr-skin/real_hand_eval](https://wandb.ai/rwr-skin/real_hand_eval), in the same format as the other real-hand evaluation (one run per policy run, grouped by model, and the `leaderboard` run), with `eval.evaluator = eval_policies.py`. The upload runs in the background while the next policy starts. Only finished runs are uploaded (not skipped or aborted ones). The video of each run is uploaded too (about 25 MB; `--no-wandb-video` leaves it out). To add the videos to runs already on W&B, upload their folders again: `python experiments/rl_inference/eval_policies.py --upload logs/real_eval/2026*_*`. If an upload failed (e.g. offline), the script prints the command to upload again, e.g. `python experiments/rl_inference/eval_policies.py --upload logs/real_eval/20261111_203512_lark`.

**Comparable with the other real-hand evaluation** (`evaluate_real_policies.py` on `feat/real-hand-evaluation`), whose runs are in the same W&B project and leaderboard:

- **Drops:** the other evaluation ends a run at the first drop; this one puts the cube back and continues. On W&B, `result/turns`, `result/duration_s`, `result/rad_per_s`, `result/turns_30s`, `result/best_10s_rad_per_s` and `result/longest_stall_s` are therefore counted up to the first drop, as there; the whole run's figures are `result/turns_total`, `result/duration_total_s` and `result/rad_per_s_total`, and `result/drops` counts the drops. `results.csv` has both.
- **Goal speed:** turns in 60 s depend on the commanded speed, so the leaderboard compares each model at its own goal speed only. Without `--speed`, each model runs at its goal speed on W&B (the speed of its runs there, e.g. 1.5 rad/s for ibex, 1.8 for dolphin); a model new to W&B runs at 2 rad/s, and its first runs set its goal speed. The script prints the speed of every model before it starts. `--speed` sets one speed for all; runs at another speed than the model's goal are on W&B but not in the leaderboard.
- **Cold start:** the leaderboard also takes only runs that started with the hottest motor at most 42.5 °C, so a run starts only below that.
- Left as they are: the start pose (wrist 33° here, 30° there), the camera exposure (5 ms here, automatic there), the heat rule (pause at 65 °C here, stop at 58 °C there) and the turn counting.

#### Proprioceptive policies

The policies of the proprio task in `models_proprio/` (74 observations: no cube pose). They need no camera calibration; the camera only counts the turns.

```bash
python experiments/rl_inference/eval_policies.py --dry-run     # only the list: tested / untested
python experiments/rl_inference/eval_policies.py               # evaluate and upload every untested one
python experiments/rl_inference/eval_policies.py --wandb walrus models/ibex_policy.pt   # named models (a name or a path)
```

Models in `models_proprio/` that need another setting (the optional tasks, students, …) are listed as `not evaluated` with the arguments to use: see [Optional tasks and special modes](#optional-tasks-and-special-modes).

#### Exteroceptive policies (with the cube pose)

The policies of the extero task (`orca-v2-inhand-repose-extero-v0`) in `models_extero/` (82 observations: the 74 proprioceptive ones and the cube pose). They need the camera's pose relative to the hand; without `--calibration` the script sets them aside. Details: [experiments/README.md](experiments/README.md#calibrate-the-camera).

1. **Calibrate the camera** against an AprilTag (`tag36h11`), and again whenever the camera or the tag moves. Start the camera, then in a second sourced terminal run the calibration with your tag's ID and the size of its black square (m). Hold the camera and tag still for about 3 s. Stop the launch afterwards: the evaluation starts its own camera.
   ```bash
   ros2 launch experiments cube_spin_v2.launch.py

   # in a second terminal
   source ~/ros_ws/install/setup.zsh
   python3 experiments/rl_inference/apriltag_calibration.py --tag-id 9 --tag-size 0.08 --output ~/camera_extrinsics.npy --visualize
   ```
   The calibration of the extero evaluation setup of 2026-11-13 is in the repository (`experiments/cfgs/calibration/camera_extrinsics_2026-11-13.npy`, described in the `.yaml` next to it). It is valid only while the camera and the tag stay where they were, so check it with step 3 before using it.
2. **Measure the tag's pose from the mount** (the centre of the forearm's flat bottom face): `X Y Z` in metres and `ROLL PITCH YAW` in degrees, along the mount's axes (x from the index finger towards the little finger, y out of the palm, z up the forearm). These are the `hand_to_tag_*` arguments of `cube_spin_v2.launch.py`, see [Set the hand's position](experiments/README.md#set-the-hands-position). The default (`0 -0.04 0.423 60 0 0`) is the extero evaluation setup's (tag ID 9 flat on the table beyond the fingertips; how it was measured: `experiments/cfgs/calibration/camera_extrinsics_2026-11-13.yaml`). Measure your own if the hand, its stand or the tag moved; `python3 experiments/rl_inference/show_tag_axes.py` shows the tag's axes live (with the camera running) to find the yaw. In the commands below, replace `X Y Z ROLL PITCH YAW` with your six numbers (e.g. `--hand-to-tag 0 0.15 0 180 0 0`), or leave out `--hand-to-tag` to use the default. To find or check them by eye, `python experiments/rl_inference/tune_hand_to_tag.py --calibration <file>.npy` moves the hand to the start pose and shows the hand and the live cube in RViz with six sliders for the values; put the cube in the palm and move the sliders until the virtual cube sits where the real one does (`s` saves them into the `.yaml` next to the calibration).
3. **Check the cube pose.** With the cube in the palm, the printed position is a few cm from (0, 0, -0.05), +z up. If not, fix the calibration or the tag's pose first:
   ```bash
   python experiments/rl_inference/eval_policies.py --camera-only \
       --calibration ~/camera_extrinsics.npy --hand-to-tag X Y Z ROLL PITCH YAW
   ```
4. **Evaluate** every untested model in `models_extero/` (add `--dry-run`: only the list), or named models (uploaded only with `--wandb`):
   ```bash
   python experiments/rl_inference/eval_policies.py --models-dir models_extero \
       --calibration ~/camera_extrinsics.npy --hand-to-tag X Y Z ROLL PITCH YAW
   python experiments/rl_inference/eval_policies.py --models-dir models_extero \
       --calibration ~/camera_extrinsics.npy --hand-to-tag X Y Z ROLL PITCH YAW --wandb <name>
   ```
   The run itself works as above (start pose, drops, keys). Each run also writes `cube_obs.csv` (what the policy saw at each step), and `results.csv` gets `cube_obs_tracked_fraction`: the share of policy steps with a cube pose at most `--cube-pose-timeout` (0.25 s) old.

   **Digital twin.** With `--calibration`, the hand model in its measured joint angles and the cube where the policy sees it (in the simulation's frame, with the goal position as a green dot) are shown in the top right corner of the camera window, and so in `video.mp4`, and in a separate RViz window. The cube turns red while it is lost: the policy then gets its last pose. With `--camera-only` the hand stays in the start pose, so the cube's place in the palm shows whether the calibration is right. `--no-twin` turns both off; `--twin` turns them on without a calibration (e.g. with `--mock`). If the RViz window is closed, the evaluation goes on (log: `node_logs/twin.log`).

#### Optional tasks and special modes

The optional tasks (spinning about every axis, turning the cube to goal orientations) are trained in `rwr-skin/orca_optional`, and `download_policies.py` puts them into `models_proprio/` next to the proprio policies. They, and other policies trained with other observations or another action alpha, never run without the matching arguments: the listing names the arguments each one needs, and a run with them evaluates only the models that need them (add `--dry-run` to see which). A model counts as tested only with runs in the setting it needs. Policies that take the cube pose (`lemur`, `manta`) also need `--calibration` (and `--hand-to-tag` if not the default), as in steps 1–3 of [the extero policies](#exteroceptive-policies-with-the-cube-pose). With `--models-dir models_extero` the same arguments run extero policies that need them.

```bash
# all axes: spin about --axis x, y or z (lemur, paca_allaxes); one axis per command
python experiments/rl_inference/eval_policies.py --mode all-axes --axis z
python experiments/rl_inference/eval_policies.py --mode all-axes --axis x --calibration ~/camera_extrinsics.npy
# goals: turn the cube to random orientations (manta)
python experiments/rl_inference/eval_policies.py --mode goals --calibration ~/camera_extrinsics.npy
# distilled students, history policies, another action alpha
python experiments/rl_inference/eval_policies.py --mode student
python experiments/rl_inference/eval_policies.py --mode history
python experiments/rl_inference/eval_policies.py --action-alpha 0.5
```

- `--mode all-axes --axis x|y|z`: policies trained to spin about every axis (`lemur` with the cube pose, `paca_allaxes` without). A model counts as all-axes when its training commanded x or y (`axis_probs` in its `.json`; with an axis curriculum, the share it reached). The turns are counted about that axis as the camera sees it, so x and y need `--calibration` (or `--mock`) even for policies without the cube pose. The default speed is the top of the model's training range about the axis. Runs about x and y are on W&B but not in the leaderboard.
- `--mode goals`: the goal task (`manta`, 84 inputs): the policy turns the cube to random orientations; a goal counts as reached within `--goal-tolerance` (0.4 rad). The score is the goals in a row (`goals`, `goals_before_first_drop`); a run ends after `--goal-timeout` (80 s) without a goal, and lasts 120 s by default. Needs `--calibration`. On W&B with `result/goals` and the tag `goals`, but not in the leaderboard. The digital twin shows the goal orientation as a second cube beside the hand.
- `--mode student`: distilled students with an LSTM (`cygnet_lstm`, `lark_lstm`; the memory is cleared at every reset) or with 10 steps of history of every observation (740 inputs: `cygnet_hist`, `lark_hist`).
- `--mode history`: 5 steps of history of the joint positions and the last joint commands (210 inputs: `newt`, `tapir`).
- `--action-alpha A`: policies trained with another action alpha than 0.2 (`paca_alpha05`, `paca_alpha08`). Combines with the modes and with `--models-dir models_extero`.

Teachers that take the 218 privileged observations of the simulation (`swan`, `lark`) cannot run on the hand in any mode.

### Demo mode (live demo with a dashboard)

`experiments/rl_inference/demo.py` shows one policy spinning the cube to TAs and visitors. It is a program of its own (it does not use `eval_policies.py`; it shares only the camera/dashboard process, the twin renderer, the thermal model and the turn counter in `cube_eval/`): the policy runs in a thread of its own at 20 Hz, and the terminal reports every policy step that comes more than 150 ms after the one before (and whether the hand controller's joint positions were late then). Compared with the evaluation: every demo is 3 runs of 60 s with the same policy, drop detection is off (the policy keeps running when the cube falls), a run starts only when every motor is below `start_temp_c` (38 °C), a full-screen dashboard replaces the camera window, and nothing goes to W&B. Results: `logs/demo/` (`results.csv` and a folder per run with `joints.csv`, `steps.csv` (every policy step), `health.csv`, `trace.csv`, `meta.json` and, with a camera, `video.mp4`).

**Before the demo:**

1. Activate the environment and source the workspace (`micromamba activate rwr_jazzy`, `source install/setup.zsh`), and run everything from the repository root.
2. Download the models: `python experiments/rl_inference/download_policies.py`.
3. Extero, optional and proprio with `use_camera: true`: the camera is plugged in (USB 3) and calibrated where it stands now (`apriltag_calibration.py`, as in step 1 of [the extero policies](#exteroceptive-policies-with-the-cube-pose)); the file is `camera.calibration` in the config (proprio with the camera needs no calibration: it counts the turns about the camera's viewing axis).
4. Rehearse without hardware with `--mock`, then run the pre-flight check with `--dry-run` (policy loads and fits the mode, calibration present; the hand does not move).

**The config.** Everything a demo uses is in [experiments/cfgs/demo.yaml](experiments/cfgs/demo.yaml) (`--config` another file). The defaults are the best measured runs on the real hand (servo acc 0, action alpha 0.5, 2 rad/s):

```yaml
common:   {duration_s: 60, repeats: 3, start_temp_c: 38.0, out: logs/demo, twin: true, torch_threads: 1}
camera:   {calibration: ~/camera_extrinsics.npy, hand_to_tag: [0.0, -0.04, 0.423, 60.0, 0.0, 0.0]}
proprio:  {model: models_proprio/rooster_new_policy.pt, use_camera: false, servo_acc: 0, max_current: null,
           action_alpha: 0.5, speed: 2.0}
extero:   {model: models_extero/extero_ibex_aramp05_acc250_policy.pt, servo_acc: 0, max_current: null,
           action_alpha: 0.5, speed: 2.0}
optional:
  task: axes                                 # axes | goals (--task overrides)
  axes:  {model: models_proprio/lemur_policy.pt, max_current: null, action_alpha: 0.2, speed: null, direction: 1,
          axes: [x, y, z]}
  goals: {model: models_proprio/manta_policy.pt, max_current: null, action_alpha: 0.2, goal_tolerance: 0.4}
```

- `use_camera` (proprio): `false` without the camera (the dashboard shows the perceived state, the hand as measured); `true` if the camera may be plugged in: the camera view, the cube's turns and a video as in extero, without the perceived state (the policy still gets no cube pose).
- `model`: the policy file; `action_alpha` must be its training value (its `.json`).
- `servo_acc`: the servo ramp (raw ACC register, 0 = no ramp, max 254; `null`: `config.yaml`'s). Passed to the hand controller as the ROS parameter `hand_controller/servo_acceleration_raw`, which overrides `servo_acceleration_raw` of `config.yaml` for that session (`eval_policies.py` has the same as `--servo-acc`).
- `max_current` (every section): the goal-current limit of every motor in mA (orca_core clamps it to each motor's ceiling); `null`: `config.yaml`'s `max_current` (`default`: 900 mA). Passed to the hand controller as the ROS parameter `hand_controller/max_current_ma`, written after `init_joints` for that session only. A hand whose `config.yaml` sets `wrist_max_current` (the baby hand: 1000 mA; its fingers' `max_current` is 410 mA) keeps that on the wrist motor, and `max_current` applies to the other motors.
- `speed`: commanded spin speed in rad/s (sign = direction); in `axes` one for all axes or one per axis (`{x: 1.0, y: 1.0, z: 1.5}`), `null`: the top of the model's training range about each axis.
- `direction` (`axes`): `1` or `-1`, the sign of the spin about every axis, or one per axis (`{x: 1, y: -1, z: 1}`); it overrides the sign of `speed` (+ = counter-clockwise looking down the axis, right-hand rule). The policy's `.json` records only the speed range, not whether it was trained in both directions: rehearse a reversed axis with `--mock` and once on the hand before the demo.
- `duration_s`, `repeats`: policy time per run and runs per demo (`axes`: one run per entry of `axes` instead).

**Run:**

```bash
python experiments/rl_inference/demo.py --mode proprio                 # proprio.use_camera: without or with the camera
python experiments/rl_inference/demo.py --mode extero                  # camera plugged in
python experiments/rl_inference/demo.py --mode optional --task axes    # or --task goals (default: optional.task)
python experiments/rl_inference/demo.py --mode extero --dry-run        # only the pre-flight check
python experiments/rl_inference/demo.py --mode extero --mock           # rehearsal: fake hand, drawn cube
python experiments/rl_inference/demo.py --mode proprio --windowed      # dashboard in a window, not full screen
```

**During the demo.** Each run: the hand parks at the start pose, waits until the motors are cool, then for SPACE (cube in the palm), counts down, runs 60 s and parks again.

| Key | Action |
|---|---|
| SPACE | start / continue |
| P | pause: hand to the start pose, torque off (to put the cube back) |
| E | emergency stop: torque off where the hand is |
| N | next run |
| Q | quit |
| F | full screen on/off |

Ctrl+C in the terminal stops everything with the torque off. The dashboard shows, per mode:

- proprio without the camera: the perceived state (the hand as measured), joint angle bars, motor temperatures and currents, and the control-loop rate;
- proprio with the camera, extero: the camera view with turns and speed;
- optional/axes: the commanded axis of each run; optional/goals: the angle to the goal and the goals reached.

**Performance tips:**

- Start cool: let the motors get below `start_temp_c` between demos rather than raising it.
- Keep `torch_threads: 1`, `rviz: false` (the dashboard has the twin); W&B is always off.
- On macOS, `caffeinate` runs automatically (no sleep, no App Nap); keep the laptop on power.
- Watch the dashboard's control-loop rate: it should stay at about 20 Hz.
- Camera on a USB 3 port.

## The baby hand (task x)

The baby hand (ORCA v2 scaled down, on the same stand with its wrist adapter in place of the top tower) runs with the
same tools: add `--hand baby` to the scripts and `hand:=baby` to the launch files. After pulling, rebuild once so the
new model and config are installed: `colcon build --symlink-install --packages-select hand_control viz experiments`.

| Task | Command / file |
|---|---|
| Tension the tendons | `python src/hand_control/orca/tensioning_v3.py --hand baby` (no winding unless `--wind`, holds at 1000 mA (`tension_hold_current`); see [the changes](src/hand_control/orca/TENSIONING_V3_CHANGES.md)) |
| Check the motor map and signs | `python src/hand_control/orca/motor_check.py --hand baby` |
| Calibrate | `ros2 launch hand_control orcahand_v2_controller_launch.yaml hand:=baby calibrate:=true calibrate_wrist:=true` |
| Move the joints in RViz | `ros2 launch experiments orcahand_v2_joint_gui.launch.py hand:=baby` (`hand_controller:=false`: only the model, no hand needed) |
| Evaluate / demo a baby policy | `eval_policies.py --hand baby ...`, `demo.py --hand baby ...` (`cube_edge_baby` in the demo yaml) |
| Policy node, camera, RViz | `ros2 launch experiments cube_spin_v2.launch.py hand:=baby ...` |

Where the baby hand is defined:
- `src/hand_control/orca/configs/orcahand_baby/`: motor map, joint ranges, currents, calibration; `tendon_mapping/`
  has the tendon table.
- `src/viz/models/orcahand_baby/`: URDF and meshes, generated by `build_from_fusion.py` from the Fusion 360 export.
- `experiments/rl_inference/cube_spin_policy.py` (`HANDS`): the baby task's joint limits, goal, frames and cube.

The policies come from faive_lab's `orca-baby-...` tasks. A run trained locally (not on W&B) is added to `models_baby/`
with its training info (the action alpha it must run at) by
`python experiments/rl_inference/import_local_policy.py <rwr_faive_lab>/logs/rsl_rl/orca_baby_repose/<run> --name <name>`
(add `--action-alpha 0.5` for an alpha-ramp run); then `eval_policies.py --hand baby <name>`.
Policies on W&B (`rwr-skin/orca_baby`) come with `download_policies.py --only baby`. The evaluations are uploaded to
`rwr-skin/baby_real_hand_eval`. `--no-tracking` evaluates with a cube the camera does not detect (e.g. unpainted): drops
are not detected, and the turns are counted from the video.
Set the servo setting the policy was trained with in the baby config (`servo_acceleration_raw`: 150 for ibex_aramp05,
0 for rooster_acc0chirp). Not adapted yet: teleoperation and retargeting (the
retargeter's hand-model adjustments need tuning for the smaller hand).

## Imitation learning

The hand follows the Rokoko glove through the retargeter, and the Franka arm follows the glove's wrist. The Franka arm controller is not part of this repository: it subscribes to `/right/arm/end_effector_pose_cmd` and publishes `/right/arm/end_effector_pose`.

1. **Cameras.** Set the ID printed on each OAK-D camera in a file in `experiments/cfgs/cams/` and select it with `OAKD_CAMERA_CFG_NAME` in `record_demonstration.launch.py` and `controllers_and_cameras.launch.py` (default: `oakd_scissors_task.yaml`). For a ZED camera, set `ZED_CAMERA_CFG_NAME`. The camera extrinsics can be measured with `experiments/calibrate_camera_pose.py`.
2. **Retargeter.** Tune the mapping from your hand to the robot hand, see [src/retargeter/README.md](src/retargeter/README.md). The ORCA v2 settings are in `experiments/cfgs/retargeter/`.
3. **Test the teleop** (no recording):
   ```bash
       ros2 launch experiments teleop_rokoko.launch.py
   ```
   ```
   A `keyboard_runner` terminal opens: press Enter to start, pause and resume the teleop. Foot pedals that type keys work the same way.
   ```
4. **Record demonstrations.** Set `DATASET_NAME` in `record_demonstration.launch.py`, then:
   ```bash
       ros2 launch experiments record_demonstration.launch.py
   ```
   ```
   In the `keyboard_runner` terminal, Enter starts the teleop, starts the recording and stops it. Each demonstration is saved as an `.h5` file in `tmp/<DATASET_NAME>/` (relative to where you launched). The recorded topics are listed in `experiments/cfgs/logger/datacollection_default.yaml`.
   ```
5. **Process the data.** Resample all topics of the recordings in a folder to a common rate:
   ```bash
       ros2 run logger syncronize_data.py tmp/<DATASET_NAME> --sampling_freq 10
   ```
   ```
   Check the demonstrations with `experiments/scripts/plot_trajectories.py` and `experiments/scripts/visualize_videos.py`.
   ```
6. **Train** a policy, e.g. with [srl_il](https://github.com/srl-ethz/srl_il).
7. **Run the policy.** Start the cameras and the hand, then the policy:
   ```bash
       ros2 launch experiments controllers_and_cameras.launch.py
       ros2 launch experiments run_policy_inference.launch.py policy_ckpt_path:=/path/to/policy.ckpt
   ```
   ```
   The inference config (`experiments/cfgs/inference_config_*.yaml`, set with `inference_cfg_file:=`) maps the camera and joint topics to the policy's inputs and outputs; it must match your training data.
   ```

## Other tools

| Tool | Use |
|---|---|
| `experiments/gesture_runner.py` | Enables the retargeter only while one wrist is held more than 10 cm higher than the other (needs both gloves), so the hand stops following when you lower it |
| `experiments/run_keyboard_teleop_franka.py` | Moves the Franka end effector with the keyboard |
| `experiments/calibrate_franka_load.py` | Calibrates the load mounted on the Franka |
| `src/viz/visualize_static_frames.py` | Publishes fixed frames (e.g. cameras) from a YAML file such as `experiments/cfgs/tf/static_frames_bimanual.yaml` |
| `experiments/orca/` | ORCA v2 chirp data acquisition for system identification, see [experiments/orca/README.md](experiments/orca/README.md) |

## Contributing

To contribute, fork the repository and open a pull request.
