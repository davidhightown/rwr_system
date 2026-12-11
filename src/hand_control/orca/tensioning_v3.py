"""
Tension the tendons of an ORCA hand: the motors hold their position under a low current while you turn the top
spools with the ratchet. Press Ctrl+C when done. By default there is no winding; --wind adds v2's winding first.
Stop the hand controller node first: both need the hand's serial port.

What is different from tensioning_v2.py (see TENSIONING_V3_CHANGES.md):
- No winding. v2 (orca_core's run_tension) first drives every finger motor both ways until it stalls, all at once,
  at the calibration current. On the baby hand this pulled the spools and motors up the tower until they tilted,
  and the tendons came out slacker than before. v3 calls hand.tension(move_motors=False): hold only.
  --wind turns a winding back on, at --wind-current, by default the scaled current below (410 mA on the baby hand,
  against the 800 mA that tilted it). It can't be above the holding current.
- --wind winds by joint, not by motor. orca_core's winding turns every finger motor the same way and ignores the
  signs in joint_to_motor_map. On the full-size hand 3 of the 16 finger joints are inverted, so its fingers open and
  close almost together; on the baby hand 10 of 16 are, so some joints closed while others opened. v3 turns each motor
  in its joint's direction: every joint opens (negative) until the motors stall, then closes (positive), as orca_core
  does for a hand without inverted joints. The stall test, the 20 s limit and the gradual release are orca_core's.
- The holding current is scaled to the hand's spool size, so a tendon is held with the same force as on the
  official ORCA v2 hand: hold = 900 mA (orca_core's Feetech default) x spool_diameter_mm / 18 mm.
  The baby hand's 8.2 mm spools give 410 mA (v2 held the baby hand at 900 mA, about 2.2x that force).
  A config can set the holding current itself (tension_hold_current, in mA), which replaces the scaled value: the
  baby hand holds at 1000 mA since 11 Dec, because at 410 mA the motors gave way under the ratchet. The winding
  (--wind) stays at the scaled current by default.

    python tensioning_v3.py --hand baby                    # the baby hand: holds at 1000 mA (tension_hold_current)
    python tensioning_v3.py                                # the full-size ORCA v2 hand: holds at 900 mA
    python tensioning_v3.py --hand baby --hold-current 300 # another holding current for one run
    python tensioning_v3.py --hand baby --wind             # wind open, then closed, at 410 mA; then hold at 1000 mA
    python tensioning_v3.py --hand baby --wind --wind-current 300   # gentler winding, holding at 1000 mA
"""
import argparse
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from orca_core import HandConfigValidationError, load_hand
from orca_core.constants import CURRENT_BASED_POSITION
from orca_core.maintenance.motor_reads import read_motor_pos_checked

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hands  # noqa: E402

# The official ORCA v2 hand: 18 mm spools, held with orca_core's Feetech default current (feetech_client.py:
# default_max_current_ma = default_calibration_current_ma = 900).
REFERENCE_SPOOL_DIAMETER_MM = 18.0
REFERENCE_HOLD_CURRENT_MA = 900
# config.yaml key (read by rwr_system, not orca_core): the diameter of the hand's tendon spools in mm
SPOOL_KEY = "spool_diameter_mm"
# config.yaml key (read by rwr_system, not orca_core): the holding current in mA, instead of the scaled one
HOLD_KEY = "tension_hold_current"
# The winding, as in orca_core's run_tension (maintenance/tensioning.py): steps of 0.1 rad of motor every 0.1 s, until
# no finger motor moved more than 0.01 rad for 1 s (all stalled), at most 20 s per direction; then the current is
# released over 1 s in 20 steps before the hold.
WIND_STEP_RAD = 0.1
WIND_PERIOD_S = 0.1
STALL_THRESHOLD_RAD = 0.01
STALL_HOLD_S = 1.0
MAX_WIND_S = 20.0
RELEASE_STEPS = 20


def scaled_current(reference_ma: float, spool_diameter_mm: float) -> int:
    """The current that gives the same tendon force as reference_ma on the ORCA v2's 18 mm spools.

    Tendon force = motor torque / spool radius, and the torque is about proportional to the current, so the current
    scales with the spool diameter.
    """
    return int(round(reference_ma * spool_diameter_mm / REFERENCE_SPOOL_DIAMETER_MM))


def winding_steps(config) -> dict:
    """{motor_id: the motor step that moves its joint in the positive direction} for every finger motor.

    orca_core stores a negative joint_to_motor_map entry as the motor's ID plus joint_inversion_dict[joint] = True:
    the joint then moves the opposite way to the motor. The wrist does not wind (as in orca_core).
    """
    return {motor: -WIND_STEP_RAD if config.joint_inversion_dict.get(joint, False) else WIND_STEP_RAD
            for joint, motor in config.joint_to_motor_map.items()
            if "wrist" not in joint.lower() and motor in config.motor_ids}


def read_positions(hand):
    """A checked read of all motor positions, None while the bus stays silent (the tick is skipped)."""
    try:
        return read_motor_pos_checked(hand)
    except RuntimeError as exc:
        print(f"  {exc}; skipping this tick")
        return None


def wind_by_joint(hand, wind_ma: int, hold_ma: int):
    """Wind every finger joint open until the motors stall, then closed, then release the current gradually.

    orca_core's run_tension with each motor's steps signed by its joint's direction. On any error or Ctrl+C the
    torque is turned off before the exception goes on.
    """
    steps = winding_steps(hand.config)
    moved_idx = np.array([hand.config.motor_ids.index(motor) for motor in steps])
    hand.set_control_mode(CURRENT_BASED_POSITION)
    hand.set_max_current(wind_ma)
    try:
        print(f"Winding {len(steps)} finger motors at {wind_ma} mA, by joint (up to {MAX_WIND_S:g} s each way) - "
              f"Ctrl+C stops it.")
        for label, sign in (("opening every joint (negative)", -1), ("closing every joint (positive)", 1)):
            print(f"  {label}")
            increments = {motor: sign * step for motor, step in steps.items()}
            stall_start = None
            start = time.time()
            previous = read_positions(hand)
            while time.time() - start < MAX_WIND_S:
                hand._set_motor_pos(increments, rel_to_current=True)
                time.sleep(WIND_PERIOD_S)
                current = read_positions(hand)
                if current is None:
                    continue
                if previous is None:
                    previous = current
                    continue
                if np.max(np.abs(current[moved_idx] - previous[moved_idx])) < STALL_THRESHOLD_RAD:
                    stall_start = stall_start or time.time()
                    if time.time() - stall_start >= STALL_HOLD_S:
                        break
                else:
                    stall_start = None
                previous = current
            print(f"    stopped after {time.time() - start:.1f} s"
                  f"{'' if stall_start else ' (time limit: not every motor stalled)'}")
        # Release the torque gradually so the tendons don't snap back; the hold re-engages at the relaxed position.
        hand.set_max_current(hold_ma)
        hand.enable_torque()
        for i in range(RELEASE_STEPS):
            hand.set_max_current(int(hold_ma * (1 - (i + 1) / RELEASE_STEPS)))
            time.sleep(1.0 / RELEASE_STEPS)
        hand.disable_torque()
        time.sleep(0.05)
    except BaseException:
        try:
            hand.disable_torque()
        except Exception as exc:
            print(f"Could not turn the torque off: {exc}")
        raise


def print_progress(event: dict):
    if event.get("event") == "phase" and event.get("phase") == "holding":
        print("Holding motors for manual tensioning - turn the top spools with the ratchet, press Ctrl+C when done.")


def positive_ma(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"a current in mA above 0, not {text}")
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    hands.add_hand_argument(parser)
    parser.add_argument("--config_dir", type=Path,
                        help="Directory containing the per-side config folders of the hand (default: the --hand "
                             "folder in configs/, e.g. configs/orcahand_v2). Takes precedence over --hand.")
    parser.add_argument("--left_hand", action="store_true", help="Use the left hand configuration (default is right hand).")
    parser.add_argument("--hold-current", type=positive_ma,
                        help=f"Holding current in mA (default: the config's {HOLD_KEY}, else "
                             f"{REFERENCE_HOLD_CURRENT_MA} mA x the config's {SPOOL_KEY} / "
                             f"{REFERENCE_SPOOL_DIAMETER_MM:g} mm).")
    parser.add_argument("--wind", action="store_true",
                        help="Before holding, wind every finger joint open until the motors stall, then closed, "
                             "like tensioning_v2.py but in each joint's direction (joint_to_motor_map's signs). "
                             "The wrist does not wind.")
    parser.add_argument("--wind-current", type=positive_ma,
                        help="Winding current in mA, with --wind (default: the scaled current, at most the holding "
                             "current). Must not be above the holding current.")
    args = parser.parse_args()
    if args.wind_current and not args.wind:
        parser.error("--wind-current needs --wind")

    config_dir = args.config_dir or hands.CONFIGS_DIR / hands.cfg_name(args.hand)
    config_path = config_dir / ("left" if args.left_hand else "right") / "config.yaml"
    config_yaml = yaml.safe_load(config_path.read_text())

    spool_mm = float(config_yaml.get(SPOOL_KEY, REFERENCE_SPOOL_DIAMETER_MM))
    scaled_ma = scaled_current(REFERENCE_HOLD_CURRENT_MA, spool_mm)
    hold_ma = args.hold_current or config_yaml.get(HOLD_KEY) or scaled_ma
    hold_ma = int(hands.clamp_current(hold_ma, config_yaml, what="hold current"))
    # A higher hold (tension_hold_current) does not raise the winding: winding at 800 mA tilted the baby hand's spools.
    wind_ma = args.wind_current or min(scaled_ma, hold_ma)
    if wind_ma > hold_ma:
        parser.error(f"winding current {wind_ma} mA is above the holding current {hold_ma} mA; orca_core needs "
                     f"max_current >= calibration_current (raise --hold-current or lower --wind-current)")

    hand = load_hand(config_path=str(config_path))
    try:
        # orca_core holds with max_current and winds with calibration_current. Without --wind the calibration current
        # is unused and follows the hold. orca_core requires max_current >= calibration_current <
        # calibration_retry_current; the retry current is unused here (for this run only; config.yaml is unchanged).
        hand.config = dataclasses.replace(hand.config, max_current=hold_ma, calibration_current=wind_ma,
                                          calibration_retry_current=None)
    except HandConfigValidationError as exc:
        parser.error(f"holding current {hold_ma} mA: {exc}")

    ok, message = hand.connect(interactive=False)
    print(message)
    if ok:
        winding = f"winding at {hand.config.calibration_current} mA" if args.wind else "no winding"
        print(f"{config_path}: spools {spool_mm:g} mm, holding at {hand.config.max_current} mA, {winding}")
        try:
            if args.wind:
                wind_by_joint(hand, wind_ma, hold_ma)
            hand.tension(move_motors=False, progress_callback=print_progress)
        except KeyboardInterrupt:
            print("\nTensioning stopped.")
        finally:
            hand.disconnect()
