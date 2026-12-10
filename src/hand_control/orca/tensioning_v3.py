"""
Tension the tendons of an ORCA hand: the motors hold their position under a low current while you turn the top
spools with the ratchet. Press Ctrl+C when done. By default there is no winding; --wind adds v2's winding first.
Stop the hand controller node first: both need the hand's serial port.

What is different from tensioning_v2.py (see TENSIONING_V3_CHANGES.md):
- No winding. v2 (orca_core's run_tension) first drives every finger motor both ways until it stalls, all at once,
  at the calibration current. On the baby hand this pulled the spools and motors up the tower until they tilted,
  and the tendons came out slacker than before. v3 calls hand.tension(move_motors=False): hold only.
  --wind turns the winding back on (move_motors=True), at --wind-current, by default the scaled current below
  (410 mA on the baby hand, against the 800 mA that tilted it). It can't be above the holding current.
- The holding current is scaled to the hand's spool size, so a tendon is held with the same force as on the
  official ORCA v2 hand: hold = 900 mA (orca_core's Feetech default) x spool_diameter_mm / 18 mm.
  The baby hand's 8.2 mm spools give 410 mA (v2 held the baby hand at 900 mA, about 2.2x that force).

    python tensioning_v3.py --hand baby                    # the baby hand: holds at 410 mA
    python tensioning_v3.py                                # the full-size ORCA v2 hand: holds at 900 mA
    python tensioning_v3.py --hand baby --hold-current 300 # another holding current for one run
    python tensioning_v3.py --hand baby --wind             # wind both ways first (like v2), then hold, at 410 mA
    python tensioning_v3.py --hand baby --wind --wind-current 300   # gentler winding, holding at 410 mA
"""
import argparse
import dataclasses
import sys
from pathlib import Path

import yaml
from orca_core import HandConfigValidationError, load_hand

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hands  # noqa: E402

# The official ORCA v2 hand: 18 mm spools, held with orca_core's Feetech default current (feetech_client.py:
# default_max_current_ma = default_calibration_current_ma = 900).
REFERENCE_SPOOL_DIAMETER_MM = 18.0
REFERENCE_HOLD_CURRENT_MA = 900
# config.yaml key (read by rwr_system, not orca_core): the diameter of the hand's tendon spools in mm
SPOOL_KEY = "spool_diameter_mm"


def scaled_current(reference_ma: float, spool_diameter_mm: float) -> int:
    """The current that gives the same tendon force as reference_ma on the ORCA v2's 18 mm spools.

    Tendon force = motor torque / spool radius, and the torque is about proportional to the current, so the current
    scales with the spool diameter.
    """
    return int(round(reference_ma * spool_diameter_mm / REFERENCE_SPOOL_DIAMETER_MM))


def print_progress(event: dict):
    if event.get("event") == "phase" and event.get("phase") == "winding":
        print("Winding the finger tendons taut, both ways (up to 20 s each) - Ctrl+C stops it.")
    elif event.get("event") == "winding_progress":
        print(f"  direction {event.get('stage')}/{event.get('stages')}")
    elif event.get("event") == "phase" and event.get("phase") == "holding":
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
                        help=f"Holding current in mA (default: {REFERENCE_HOLD_CURRENT_MA} mA x the config's "
                             f"{SPOOL_KEY} / {REFERENCE_SPOOL_DIAMETER_MM:g} mm).")
    parser.add_argument("--wind", action="store_true",
                        help="Wind every finger motor both ways until it stalls before holding, like tensioning_v2.py "
                             "(orca_core's run_tension with move_motors=True). The wrist does not wind.")
    parser.add_argument("--wind-current", type=positive_ma,
                        help="Winding current in mA, with --wind (default: the holding current). Must not be above "
                             "the holding current.")
    args = parser.parse_args()
    if args.wind_current and not args.wind:
        parser.error("--wind-current needs --wind")

    config_dir = args.config_dir or hands.CONFIGS_DIR / hands.cfg_name(args.hand)
    config_path = config_dir / ("left" if args.left_hand else "right") / "config.yaml"
    config_yaml = yaml.safe_load(config_path.read_text())

    spool_mm = float(config_yaml.get(SPOOL_KEY, REFERENCE_SPOOL_DIAMETER_MM))
    hold_ma = args.hold_current or scaled_current(REFERENCE_HOLD_CURRENT_MA, spool_mm)
    hold_ma = int(hands.clamp_current(hold_ma, config_yaml, what="hold current"))
    wind_ma = args.wind_current or hold_ma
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
            hand.tension(move_motors=args.wind, progress_callback=print_progress)
        except KeyboardInterrupt:
            print("\nTensioning stopped.")
        finally:
            hand.disconnect()
