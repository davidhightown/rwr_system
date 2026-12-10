"""Offline acquisition tests; never open serial ports or move a physical hand."""

import csv
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "orca_chirp", ROOT / "experiments/orca/chirp.py"
)
chirp = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(chirp)
RENAME_SPEC = importlib.util.spec_from_file_location(
    "rename_chirp", ROOT / "experiments/orca/rename_chirp_results.py"
)
rename_chirp = importlib.util.module_from_spec(RENAME_SPEC)
RENAME_SPEC.loader.exec_module(rename_chirp)
sys.path.insert(0, str(ROOT / "experiments/orca"))
ALL_SPEC = importlib.util.spec_from_file_location(
    "orca_chirp_all", ROOT / "experiments/orca/chirp_all.py"
)
chirp_all = importlib.util.module_from_spec(ALL_SPEC)
ALL_SPEC.loader.exec_module(chirp_all)


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, duration):
        self.now += duration


class Hand:
    calibrated = True

    def __init__(self, clock):
        self.clock = clock
        self.commands = []
        self.command_kwargs = []
        self.events = []
        self.reads = 0
        self.read_latency = 0.0
        self.interrupt_on_read = None
        self.fail_init = False
        self.fail_disable = False
        self.connected = False
        self.unacknowledged_motors = []
        self.disconnect_result = (True, "Disconnected")
        config = yaml.safe_load(chirp.DEFAULT_CONFIG.read_text())
        self.config = SimpleNamespace(motor_ids=config["motor_ids"])
        self.servo_profiles = {}

    def is_calibrated(self):
        return self.calibrated

    def connect(self, **kwargs):
        self.events.append("connect")
        self.connected = True
        return True, "Fake connection"

    def is_connected(self):
        return self.connected

    def init_joints(self, **kwargs):
        assert kwargs == dict(force_calibrate=False, move_to_neutral=True)
        self.events.append("init")
        if self.fail_init:
            raise RuntimeError("initialization failed")

    def set_joint_positions(self, command, **kwargs):
        self.commands.append(dict(command))
        self.command_kwargs.append(kwargs)

    def get_motor_state(self):
        """The joint dict stands in for the motor positions; _motor_to_joint_pos passes it through."""
        self.reads += 1
        if self.reads == self.interrupt_on_read:
            raise KeyboardInterrupt()
        self.clock.sleep(self.read_latency)
        measured = {joint: value - 0.25 for joint, value in self.commands[-1].items()}
        count = len(self.config.motor_ids)
        return SimpleNamespace(position=measured, velocity=np.arange(count, dtype=float),
                               current=np.full(count, 100.0))

    def _motor_to_joint_pos(self, position):
        return position

    def set_servo_profile(self, profiles):
        self.events.append("servo_profile")
        self.servo_profiles.update(profiles)

    def get_servo_profile(self):
        return {motor: self.servo_profiles.get(motor) for motor in self.config.motor_ids}

    def disable_torque(self):
        self.events.append("disable")
        if self.fail_disable:
            raise RuntimeError("disable failed")
        return self.unacknowledged_motors

    def disconnect(self):
        self.events.append("disconnect")
        self.connected = False
        return self.disconnect_result


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    args = chirp.make_parser().parse_args([
        "--duration", "0.2", "--settle-time", "0", "--output-dir", str(tmp_path),
    ])
    config = yaml.safe_load(args.config.read_text())
    plan = chirp.make_plan(args, config)
    clock = Clock()
    hand = Hand(clock)
    monkeypatch.setattr(chirp, "version", lambda name: "test")
    return args, plan, clock, hand


def run(experiment):
    args, plan, clock, hand = experiment
    return chirp.run_hardware(args, plan, factory=lambda **kwargs: hand,
                             clock=clock, sleep=clock.sleep)


def csv_rows(run_dir):
    with next(run_dir.glob("chirp_*.csv")).open() as stream:
        return list(csv.DictReader(stream))


def test_preview_never_imports_hardware_or_creates_output(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "orca_core", None)
    assert chirp.main(["--joints", "thumb_cmc", "wrist", "--output-dir", str(tmp_path)]) == 0
    assert "Preview only" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("options", [
    ["--joints", "thumb_pip"],  # v1 name does not exist in v2
    ["--joints", "wrist", "wrist"],
    ["--ctrl-freq", "10"],  # f1 must be strictly below Nyquist
    ["--duration", "0"],
    ["--duration", "nan"],
    ["--amplitude-deg", "1000"],
    ["--center-deg", "nan"],
    ["--center-deg", "100"],
    ["--settle-time", "-1"],
])
def test_invalid_plan_is_rejected_without_hardware(options, monkeypatch):
    monkeypatch.setitem(sys.modules, "orca_core", None)
    with pytest.raises(SystemExit) as exc:
        chirp.main(options + ["--execute"])
    assert exc.value.code == 2


def test_real_samples_keep_csv_schema_and_other_joints_neutral(experiment):
    args, plan, clock, hand = experiment
    run_dir = run(experiment)
    csv_path, = run_dir.glob("chirp_index_mcp_*.csv")
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert metadata["csv_files"] == [csv_path.name]
    assert csv_path.name == (
        f"chirp_index_mcp_{run_dir.name}_ctrl{args.ctrl_freq:g}Hz_"
        f"{args.duration}s_{args.f0}-{args.f1}Hz_{args.amplitude_deg:g}deg.csv"
    )
    assert metadata["run_id"] == run_dir.name
    assert metadata["started_at_utc"].endswith("+00:00")
    rows = csv_rows(run_dir)
    assert list(rows[0]) == chirp.CSV_FIELDS
    assert len(rows) == 4
    np.testing.assert_allclose([float(row["timestamp"]) for row in rows], [0, .05, .1, .15])
    for row in rows:
        assert float(row["measured_position"]) == pytest.approx(float(row["commanded_position"]) - .25)
    for command in hand.commands:
        for joint, neutral in plan["config"]["neutral_position"].items():
            if joint != "index_mcp":
                assert command[joint] == neutral
    assert hand.events == ["connect", "init", "servo_profile", "disable", "disconnect"]
    assert clock.now == pytest.approx(.2)
    assert json.loads((run_dir / "metadata.json").read_text())["status"] == "complete"


@pytest.mark.parametrize("no_ramp, first_kwargs", [
    (False, dict(num_steps=20, step_size=.05)),
    (True, {}),
])
def test_no_ramp_commands_the_first_sample_directly(experiment, no_ramp, first_kwargs):
    args, plan, _, hand = experiment
    args.no_ramp = no_ramp
    plan = chirp.make_plan(args, plan["config"])
    run_dir = run((args, plan, _, hand))
    assert hand.command_kwargs[0] == first_kwargs
    assert hand.command_kwargs[1:] == [{}] * 4
    assert hand.commands[0]["index_mcp"] == float(csv_rows(run_dir)[0]["commanded_position"])
    assert json.loads((run_dir / "metadata.json").read_text())["ramp_to_start"] is not no_ramp


def test_chirp_all_accepts_no_ramp():
    assert chirp_all.make_parser().parse_args(["--no-ramp"]).no_ramp is True
    assert chirp_all.make_parser().parse_args([]).no_ramp is False


def test_uncalibrated_hand_does_not_connect_or_auto_calibrate(experiment):
    args, _, _, hand = experiment
    hand.calibrated = False
    with pytest.raises(RuntimeError, match="complete calibration"):
        run(experiment)
    assert hand.events == ["disconnect"]
    assert not hand.commands
    assert not list(args.output_dir.iterdir())


def test_interrupt_preserves_partial_csv_and_skips_remaining_joints(experiment):
    args, _, _, hand = experiment
    args.joints = ["index_mcp", "thumb_cmc"]
    experiment = (args, chirp.make_plan(args, experiment[1]["config"]), *experiment[2:])
    hand.interrupt_on_read = 2
    with pytest.raises(KeyboardInterrupt):
        run(experiment)
    run_dir = next(args.output_dir.iterdir())
    assert len(csv_rows(run_dir)) == 1
    assert len(list(run_dir.glob("chirp_*.csv"))) == 1
    assert hand.events[-2:] == ["disable", "disconnect"]
    assert json.loads((run_dir / "metadata.json").read_text())["status"] == "interrupted"


def test_failed_initialization_still_cleans_up_and_records_failure(experiment):
    args, _, _, hand = experiment
    hand.fail_init = True
    with pytest.raises(RuntimeError, match="initialization failed"):
        run(experiment)
    assert hand.events[-2:] == ["disable", "disconnect"]
    metadata = json.loads(next(args.output_dir.glob("*/metadata.json")).read_text())
    assert metadata["status"] == "failed"


def test_failed_torque_disable_still_disconnects_and_returns_error(experiment):
    args, _, _, hand = experiment
    hand.fail_disable = True
    with pytest.raises(RuntimeError, match="cleanup failed"):
        run(experiment)
    assert hand.events[-2:] == ["disable", "disconnect"]
    metadata = json.loads(next(args.output_dir.glob("*/metadata.json")).read_text())
    assert metadata["status"] == "failed"
    assert metadata["cleanup_errors"]


def test_slow_bus_stops_without_catchup_burst(experiment):
    args, _, _, hand = experiment
    hand.read_latency = .11
    with pytest.raises(RuntimeError, match="Missed a full control period"):
        run(experiment)
    assert len(csv_rows(next(args.output_dir.iterdir()))) == 1
    assert hand.events[-2:] == ["disable", "disconnect"]


def test_missing_measurement_is_not_recorded_as_zero(experiment):
    args, _, _, hand = experiment
    hand._motor_to_joint_pos = lambda position: {"index_mcp": None}
    with pytest.raises(RuntimeError, match="No finite position"):
        run(experiment)
    assert csv_rows(next(args.output_dir.iterdir())) == []
    assert hand.events[-2:] == ["disable", "disconnect"]


@pytest.mark.parametrize("failure", ["motor_ack", "disconnect_result"])
def test_non_exception_cleanup_failures_are_reported(experiment, failure):
    args, _, _, hand = experiment
    if failure == "motor_ack":
        hand.unacknowledged_motors = [3]
    else:
        hand.disconnect_result = (False, "torque disable failed while disconnecting")
    with pytest.raises(RuntimeError, match="cleanup failed"):
        run(experiment)
    assert hand.events[-2:] == ["disable", "disconnect"]
    metadata = json.loads(next(args.output_dir.glob("*/metadata.json")).read_text())
    assert metadata["status"] == "failed"


def test_installed_orca_core_mock_hand_api(tmp_path):
    """Exercise actual v2 joint/motor mapping and lifecycle without serial I/O."""
    core = pytest.importorskip("orca_core")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(chirp.DEFAULT_CONFIG.read_text())
    args = chirp.make_parser().parse_args([
        "--config", str(config_path), "--duration", ".2", "--settle-time", "0",
        "--output-dir", str(tmp_path / "data"), "--joints", "thumb_cmc", "index_mcp",
    ])
    plan = chirp.make_plan(args, yaml.safe_load(config_path.read_text()))
    clock = Clock()
    hands = []

    def factory(**kwargs):
        hand = core.load_hand(**kwargs, mock=True)
        hands.append(hand)
        return hand

    run_dir = chirp.run_hardware(args, plan, factory=factory, clock=clock, sleep=clock.sleep)
    assert len(list(run_dir.glob("chirp_*.csv"))) == 2
    assert len(list(run_dir.glob("fast_*.csv"))) == 2
    metadata = json.loads((run_dir / "metadata.json").read_text())
    configured = chirp.servo_profile.acceleration_raw(yaml.safe_load(config_path.read_text()))  # the config's ramp
    assert metadata["servo_profile"]["servo_acceleration_raw"] == configured
    assert all(m["acceleration_raw"] == configured for m in metadata["servo_profile"]["motors"].values())
    assert len(csv_rows(run_dir)) == 4
    assert all(np.isfinite(float(row["measured_position"])) for row in csv_rows(run_dir))
    assert not hands[0].is_connected()
    # Mock calibration must never be written over a real hand's calibration.
    assert not (tmp_path / "calibration.yaml").exists()


def test_existing_run_migration_preserves_data_and_is_idempotent(tmp_path):
    run_dir = tmp_path / "20261015_221742_718994"
    run_dir.mkdir()
    old_name = "chirp_wrist_20261015_221742_718994_ctrl20Hz_20.0s_0.1-5.0Hz_10deg.csv"
    data = b"timestamp,commanded_position,measured_position\r\n0.0,1.0,0.9\r\n"
    (run_dir / old_name).write_bytes(data)
    metadata_path = run_dir / "metadata.json"
    original = json.dumps(dict(joints=["wrist"], csv_files=[old_name], status="complete")).encode()
    metadata_path.write_bytes(original)
    rename_chirp.rename_results(run_dir)  # preview cannot change files
    assert metadata_path.read_bytes() == original
    assert (run_dir / old_name).read_bytes() == data
    rename_chirp.rename_results(run_dir, apply=True)
    metadata = json.loads(metadata_path.read_text())
    assert metadata["csv_files"] == ["wrist.csv"]
    assert metadata["started_at_utc"] == "2026-10-15T22:17:42.718994+00:00"
    assert (run_dir / "wrist.csv").read_bytes() == data
    assert (run_dir / ".metadata.before-rename.json").read_bytes() == original
    assert not (run_dir / old_name).exists()
    assert rename_chirp.rename_results(run_dir, apply=True) == []


def test_migration_preflights_all_collisions_before_renaming(tmp_path):
    names = ["chirp_wrist_old.csv", "chirp_thumb_cmc_old.csv"]
    for name in names:
        (tmp_path / name).write_text("original data")
    (tmp_path / "thumb_cmc.csv").write_text("existing data")
    original = json.dumps(dict(joints=["wrist", "thumb_cmc"], csv_files=names))
    (tmp_path / "metadata.json").write_text(original)
    with pytest.raises(FileExistsError):
        rename_chirp.rename_results(tmp_path, apply=True)
    assert (tmp_path / "metadata.json").read_text() == original
    assert (tmp_path / "thumb_cmc.csv").read_text() == "existing data"
    assert not (tmp_path / "wrist.csv").exists()
    assert all((tmp_path / name).exists() for name in names)


GOOD_TRAVEL = dict(index_pip=98.0, middle_pip=99.0, ring_pip=100.0, pinky_pip=92.0)


@pytest.fixture
def all_run(tmp_path, monkeypatch):
    """A hand folder as installed by colcon, the fake hand, and scripted answers to the prompts."""
    install = tmp_path / "install"
    install.mkdir()
    (install / "config.yaml").symlink_to(chirp.DEFAULT_CONFIG)
    calibration = dict(calibrated=True, motor_travel_measured=GOOD_TRAVEL)
    (install / "calibration.yaml").write_text(yaml.safe_dump(calibration))
    clock = Clock()
    hand = Hand(clock)
    answers = []
    opened = []
    monkeypatch.setattr(chirp_all.chirp, "version", lambda name: "test")
    monkeypatch.setattr(chirp_all, "open_image", opened.append)

    def fake_input(prompt):
        if not answers:
            raise EOFError
        answer = answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    monkeypatch.setattr("builtins.input", fake_input)

    def main(*options, execute=True):
        argv = ["--config", str(install / "config.yaml"), "--output-dir", str(tmp_path / "data"),
                "--duration", ".2", "--settle-time", "0", *options] + (["--execute"] if execute else [])
        return chirp_all.main(argv, factory=lambda **kwargs: hand, clock=clock, sleep=clock.sleep)

    return SimpleNamespace(main=main, hand=hand, answers=answers, opened=opened, install=install,
                           data=tmp_path / "data")


def only_run(all_run):
    run_dir, = all_run.data.iterdir()
    return run_dir, json.loads((run_dir / "metadata.json").read_text())


def test_all_joints_default_records_every_joint_with_fit_finger_first():
    joints = chirp_all.default_joints("middle")
    config = yaml.safe_load(chirp.DEFAULT_CONFIG.read_text())
    assert sorted(joints) == sorted(config["joint_ids"])
    assert joints[:8] == ["wrist", "thumb_cmc", "thumb_abd", "thumb_mcp", "thumb_dip",
                          "middle_abd", "middle_mcp", "middle_pip"]
    assert chirp_all.default_joints("ring")[5:8] == ["ring_abd", "ring_mcp", "ring_pip"]


def test_all_preview_moves_nothing(all_run, capsys):
    assert all_run.main(execute=False) == 0
    assert "Preview only" in capsys.readouterr().out
    assert not all_run.data.exists()
    assert not all_run.hand.events


@pytest.mark.parametrize("answer, tag", [("y", "good"), ("Yes", "good"), ("n", "bad"), ("", "untagged")])
def test_all_answer_tags_the_folder_and_keeps_inputs(all_run, answer, tag):
    all_run.answers += [answer, "re-tensioned index"]
    assert all_run.main() == 0
    run_dir, metadata = only_run(all_run)
    assert run_dir.name == f"{metadata['run_id']}_{tag}"
    assert metadata["status"] == "complete"
    assert (metadata["tag"], metadata["notes"]) == (tag, "re-tensioned index")
    assert metadata["fit_finger"] == "middle"
    assert metadata["fit_joints"][-3:] == ["middle_abd", "middle_mcp", "middle_pip"]
    assert len(list(run_dir.glob("chirp_*.csv"))) == 17
    # Real copies of what the run used, not links that could change later.
    assert not (run_dir / "config.yaml").is_symlink()
    assert (run_dir / "config.yaml").read_text() == chirp.DEFAULT_CONFIG.read_text()
    assert yaml.safe_load((run_dir / "calibration.yaml").read_text())["calibrated"] is True
    assert (run_dir / "overview.png").stat().st_size > 0
    assert all_run.opened and all_run.hand.events[-2:] == ["disable", "disconnect"]


@pytest.mark.parametrize("answer", [EOFError(), KeyboardInterrupt()])
def test_all_aborted_prompt_still_saves_as_untagged(all_run, answer):
    all_run.answers.append(answer)
    assert all_run.main("--notes", "from the command line") == 0
    run_dir, metadata = only_run(all_run)
    assert run_dir.name.endswith("_untagged")
    assert metadata["notes"] == "from the command line"


def test_all_interrupted_run_is_tagged_without_asking(all_run):
    all_run.hand.interrupt_on_read = 2
    assert all_run.main() == 130
    run_dir, metadata = only_run(all_run)
    assert run_dir.name.endswith("_interrupted")
    assert metadata["tag"] == "interrupted"
    assert all_run.hand.events[-2:] == ["disable", "disconnect"]


def test_all_failed_run_is_tagged_without_asking(all_run):
    all_run.hand.fail_init = True
    assert all_run.main() == 1
    run_dir, metadata = only_run(all_run)
    assert run_dir.name.endswith("_failed")
    assert (run_dir / "calibration.yaml").exists()


def test_all_uncalibrated_hand_leaves_no_folder(all_run):
    all_run.hand.calibrated = False
    assert all_run.main() == 1
    assert not all_run.data.exists() or not list(all_run.data.iterdir())
    assert not all_run.hand.commands


def test_all_custom_joints_and_finger(all_run):
    all_run.answers += ["y", ""]
    assert all_run.main("--joints", "index_mcp", "ring_pip", "--finger", "ring", "--amplitude-deg", "3") == 0
    run_dir, metadata = only_run(all_run)
    assert metadata["joints"] == ["index_mcp", "ring_pip"]
    assert metadata["fit_joints"] == ["ring_pip"]
    assert metadata["amplitude_deg"] == 3


def test_all_missing_calibration_is_rejected_before_hardware(all_run):
    (all_run.install / "calibration.yaml").unlink()
    with pytest.raises(SystemExit) as exc:
        all_run.main()
    assert exc.value.code == 2
    assert not all_run.hand.events


@pytest.fixture
def short_index_pip(all_run):
    calibration = dict(calibrated=True, motor_travel_measured=dict(GOOD_TRAVEL, index_pip=63.0))
    (all_run.install / "calibration.yaml").write_text(yaml.safe_dump(calibration))


@pytest.mark.parametrize("answer", ["", "n", EOFError()])
def test_all_short_travel_stops_before_moving_unless_confirmed(all_run, short_index_pip, answer, capsys):
    all_run.answers.append(answer)
    assert all_run.main() == 1
    assert "index_pip has 63.0 deg" in capsys.readouterr().out
    assert not all_run.hand.events
    assert not all_run.data.exists()


def test_all_short_travel_can_be_confirmed_and_is_flagged(all_run, short_index_pip, capsys):
    all_run.answers += ["y", "y", ""]
    assert all_run.main() == 0
    assert "short travel" in capsys.readouterr().out
    assert only_run(all_run)[0].name.endswith("_good")


def test_short_travel_ignores_normal_spread_and_missing_data():
    assert chirp_all.short_travel({}) == {}
    assert chirp_all.short_travel(dict(motor_travel_measured=GOOD_TRAVEL)) == {}
    travel = dict(index_mcp=109.16, middle_mcp=123.93, ring_mcp=127.62, pinky_mcp=103.89,
                  index_pip=63.02, middle_pip=99.49, ring_pip=99.67, pinky_pip=91.93)
    assert set(chirp_all.short_travel(dict(motor_travel_measured=travel))) == {"index_pip"}


def test_all_low_motion_is_flagged(tmp_path):
    rows = np.column_stack([np.arange(4) * .05, [0, 10, 0, -10], [0, 2, 0, -2]])
    np.savetxt(tmp_path / "a.csv", rows, delimiter=",", header="t,c,m", comments="")
    (tmp_path / "b.csv").write_text("")
    metadata = dict(ctrl_freq_hz=20.0, sample_count_per_joint=4, joints=["wrist", "thumb_cmc"],
                    csv_files=["a.csv", "b.csv"])
    summary = chirp_all.summarize(tmp_path, metadata, {})
    assert summary["wrist"]["flags"] == ["low motion"]
    assert summary["wrist"]["moved"] == pytest.approx(.2)
    assert summary["thumb_cmc"]["flags"] == ["no data"]


def test_all_with_installed_orca_core_mock_hand(tmp_path, monkeypatch):
    """The real v2 API, from a config folder like the installed one, without serial I/O."""
    core = pytest.importorskip("orca_core")
    (tmp_path / "config.yaml").symlink_to(chirp.DEFAULT_CONFIG)
    (tmp_path / "calibration.yaml").write_text("calibrated: false\n")
    before = (tmp_path / "calibration.yaml").read_text()
    monkeypatch.setattr(chirp_all, "open_image", lambda path: None)
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    clock = Clock()
    hands = []

    def factory(**kwargs):
        hands.append(core.load_hand(**kwargs, mock=True))
        return hands[-1]

    assert chirp_all.main(["--config", str(tmp_path / "config.yaml"), "--output-dir", str(tmp_path / "data"),
                           "--duration", ".2", "--settle-time", "0", "--notes", "mock", "--execute"],
                          factory=factory, clock=clock, sleep=clock.sleep) == 0
    run_dir, = (tmp_path / "data").iterdir()
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert run_dir.name.endswith("_good")
    assert len(metadata["csv_files"]) == 17
    assert len(metadata["motor_temperature_start_c"]) == 17
    assert len(metadata["motor_temperature_end_c"]) == 17
    assert not hands[0].is_connected()
    # Mock calibration must never be written over a real hand's calibration.
    assert (tmp_path / "calibration.yaml").read_text() == before


def test_fast_reads_between_commands_and_steps(experiment):
    args, plan, clock, hand = experiment
    args.steps_deg = [2.0, 5.0]
    args.step_hold = 0.1
    plan = chirp.make_plan(args, plan["config"])
    run_dir = run((args, plan, clock, hand))
    fast, = run_dir.glob("fast_index_mcp_*.csv")
    steps, = run_dir.glob("steps_index_mcp_*.csv")
    with fast.open() as stream:
        rows = list(csv.DictReader(stream))
    assert list(rows[0]) == chirp.FAST_CSV_FIELDS
    # 4 commands at 20 Hz, 5 reads after each at 100 Hz
    np.testing.assert_allclose([float(r["timestamp"]) for r in rows], np.arange(20) * .01, atol=1e-9)
    assert float(rows[0]["motor_velocity"]) == chirp.joint_motor_index(plan["config"], "index_mcp")
    # the 20 Hz CSV is the first read after each command
    assert [r["measured_position"] for r in csv_rows(run_dir)] == [r["measured_position"] for r in rows[::5]]
    with steps.open() as stream:
        commanded = [float(r["commanded_position"]) for r in csv.DictReader(stream)][::5]
    c = plan["centers_deg"]["index_mcp"]
    assert commanded == [c] * 2 + [c + 2] * 2 + [c] * 2 + [c - 2] * 2 + [c] * 2 + [c + 5] * 2 + [c] * 2 \
        + [c - 5] * 2 + [c] * 2
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert metadata["fast_csv_files"] == [fast.name] and metadata["step_csv_files"] == [steps.name]


def test_read_rate_equal_to_control_rate_writes_no_fast_csv(experiment):
    args, plan, clock, hand = experiment
    args.read_hz = args.ctrl_freq
    run_dir = run((args, chirp.make_plan(args, plan["config"]), clock, hand))
    assert not list(run_dir.glob("fast_*.csv"))
    assert len(csv_rows(run_dir)) == 4


@pytest.mark.parametrize("options", [["--read-hz", "50"], ["--read-hz", "10"], ["--steps-deg", "-3"],
                                     ["--steps-deg", "200"]])
def test_invalid_read_rate_or_steps_are_rejected(options, monkeypatch):
    monkeypatch.setitem(sys.modules, "orca_core", None)
    with pytest.raises(SystemExit) as exc:
        chirp.main(options + ["--execute"])
    assert exc.value.code == 2


@pytest.mark.parametrize("value", [-1, 255, 2.5, "150", True])
def test_invalid_servo_acceleration_is_rejected(value):
    with pytest.raises(ValueError, match="servo_acceleration_raw"):
        chirp.servo_profile.acceleration_raw({"servo_acceleration_raw": value})


def test_configured_servo_acceleration_is_written_and_recorded(experiment):
    args, plan, clock, hand = experiment
    plan["config"]["servo_acceleration_raw"] = 0
    run_dir = run((args, chirp.make_plan(args, plan["config"]), clock, hand))
    assert {p.acceleration_rad_s2 for p in hand.servo_profiles.values()} == {0.0}
    metadata = json.loads((run_dir / "metadata.json").read_text())
    assert metadata["servo_profile"]["servo_acceleration_raw"] == 0
    assert metadata["servo_profile"]["motor_acceleration_rad_s2"] is None


def test_servo_acceleration_that_does_not_read_back_stops_the_run(experiment):
    args, plan, clock, hand = experiment
    hand.get_servo_profile = lambda: {motor: None for motor in hand.config.motor_ids}
    with pytest.raises(RuntimeError, match="did not read back"):
        run(experiment)
    assert not list(next(args.output_dir.iterdir()).glob("*.csv"))
    assert hand.events[-2:] == ["disable", "disconnect"]


ABD = [f"{finger}_abd" for finger in chirp.FINGERS]


@pytest.mark.parametrize("steps", [[], [2.0, 6.0, 12.0]])
def test_abduction_sweeps_keep_the_other_fingers_clear(steps):
    """Every abduction sweep, with chirp_all's steps too, keeps adjacent fingers >= gap apart inside their ROMs."""
    args = chirp.make_parser().parse_args(["--joints", *ABD, "--steps-deg", *map(str, steps)])
    config = yaml.safe_load(args.config.read_text())
    plan = chirp.make_plan(args, config)
    reach = max([args.amplitude_deg, *steps])
    for joint in ABD:
        center = plan["centers_deg"][joint]
        pose = {name: config["neutral_position"][name] for name in ABD}
        pose.update(plan["neighbour_pose"][joint])
        for extreme in (center - reach, center + reach):
            pose[joint] = extreme
            angles = [pose[name] for name in ABD]
            assert all(b - a >= args.abd_gap_deg - 1e-9 for a, b in zip(angles, angles[1:])), (joint, pose)
        for name, target in plan["neighbour_pose"][joint].items():
            lower, upper = config["joint_roms"][name]
            assert lower + chirp.ROM_MARGIN_DEG <= target <= upper - chirp.ROM_MARGIN_DEG
    # the ring finger was stopped by the middle finger at neutral: the middle finger now moves out of its way
    assert plan["neighbour_pose"]["ring_abd"]["middle_abd"] < config["neutral_position"]["middle_abd"]
    # flexion sweeps leave the other fingers at neutral and keep the ROM midpoint
    flex = chirp.make_plan(chirp.make_parser().parse_args(["--joints", "ring_pip"]), config)
    assert flex["neighbour_pose"]["ring_pip"] == {} and flex["centers_deg"]["ring_pip"] == 46


def test_gap_zero_restores_neutral_neighbours_and_rom_midpoint():
    args = chirp.make_parser().parse_args(["--joints", *ABD, "--abd-gap-deg", "0"])
    config = yaml.safe_load(args.config.read_text())
    plan = chirp.make_plan(args, config)
    assert all(pose == {} for pose in plan["neighbour_pose"].values())
    assert plan["centers_deg"] == {j: sum(config["joint_roms"][j]) / 2 for j in ABD}


def test_infeasible_clearance_and_unexpected_abduction_direction_are_rejected():
    config = yaml.safe_load(chirp.DEFAULT_CONFIG.read_text())
    with pytest.raises(ValueError, match="abd-gap-deg"):
        chirp.make_plan(chirp.make_parser().parse_args(["--joints", "middle_abd", "--steps-deg", "18"]), config)
    flipped = dict(config, neutral_position=dict(config["neutral_position"], index_abd=30))
    with pytest.raises(ValueError, match="does not increase"):
        chirp.make_plan(chirp.make_parser().parse_args(["--joints", "index_mcp"]), flipped)
    chirp.make_plan(chirp.make_parser().parse_args(["--joints", "index_mcp", "--abd-gap-deg", "0"]), flipped)


def test_neighbours_hold_their_clearance_pose_during_the_sweep(experiment):
    args, plan, clock, hand = experiment
    args.joints = ["ring_abd"]
    plan = chirp.make_plan(args, plan["config"])
    run((args, plan, clock, hand))
    pose = plan["neighbour_pose"]["ring_abd"]
    assert pose and hand.command_kwargs[0]  # the first move ramps the neighbours too
    for command in hand.commands:
        for name, target in pose.items():
            assert command[name] == target


def test_chirp_all_flags_the_side_a_joint_stops_short():
    t = np.arange(0, 20, 0.05)
    commanded = 10 * np.sin(2 * np.pi * 0.3 * t)
    metadata = dict(f0_hz=0.1, f1_hz=5.0, duration_s=20.0)
    blocked = np.column_stack([t, commanded, np.maximum(commanded, -4.0)])  # a neighbour at -4 deg
    assert chirp_all.short_sides(blocked, metadata) == ["stops short - (6.0 deg)"]
    free = np.column_stack([t, commanded, 0.97 * commanded])
    assert chirp_all.short_sides(free, metadata) == []


BABY_CONFIG = chirp.DEFAULT_CONFIG.parents[2] / "orcahand_baby/right/config.yaml"


@pytest.mark.parametrize("steps", [[], [2.0, 6.0, 12.0]])
def test_baby_abduction_sweeps_keep_the_other_fingers_clear(steps):
    """The baby hand's +abd moves a finger towards the thumb: the clearance holds in pinky-ward angles (-abd), and
    every neighbour that moves moves away from the swept finger."""
    config = yaml.safe_load(BABY_CONFIG.read_text())
    assert chirp.abd_direction(config) == -1
    args = chirp.make_parser().parse_args(["--config", str(BABY_CONFIG), "--joints", *ABD,
                                           "--steps-deg", *map(str, steps)])
    plan = chirp.make_plan(args, config)
    reach = max([args.amplitude_deg, *steps])
    for joint in ABD:
        center = plan["centers_deg"][joint]
        pose = {name: config["neutral_position"][name] for name in ABD}
        pose.update(plan["neighbour_pose"][joint])
        for extreme in (center - reach, center + reach):
            pose[joint] = extreme
            pinky_ward = [-pose[name] for name in ABD]
            assert all(b - a >= args.abd_gap_deg - 1e-9 for a, b in zip(pinky_ward, pinky_ward[1:])), (joint, pose)
        for name, target in plan["neighbour_pose"][joint].items():
            lower, upper = config["joint_roms"][name]
            assert lower + chirp.ROM_MARGIN_DEG <= target <= upper - chirp.ROM_MARGIN_DEG
            # thumb-side neighbours move to +abd (towards the thumb), pinky-side ones to -abd
            assert (target > config["neutral_position"][name]) == (ABD.index(name) < ABD.index(joint)), (joint, name)
        assert plan["neighbour_pose"][joint], joint  # the baby's neutral squeezes the fingers: someone always moves


def test_unknown_abduction_direction_is_rejected():
    config = yaml.safe_load(BABY_CONFIG.read_text())
    with pytest.raises(ValueError, match="abd_positive_towards"):
        chirp.make_plan(chirp.make_parser().parse_args(["--config", str(BABY_CONFIG), "--joints", "index_abd"]),
                        dict(config, abd_positive_towards="up"))


def test_wrist_gets_its_own_current_limit():
    class LimitHand:
        def __init__(self):
            self.config = SimpleNamespace(max_current=410, motor_ids=[1, 2, 3],
                                          joint_to_motor_map={"wrist": 1, "index_mcp": 2, "index_pip": 3})
            self.limits = None

        def set_max_current(self, value):
            self.limits = value

    hand = LimitHand()
    config = {"wrist_max_current": 1000, "safety_max_current_ma": 1200}
    assert chirp.apply_wrist_current(hand, config) == {"fingers": 410.0, "wrist": 1000.0}
    assert hand.limits == [1000.0, 410.0, 410.0]
    assert chirp.apply_wrist_current(hand, dict(config, wrist_max_current=1500))["wrist"] == 1200.0  # safety ceiling
    hand = LimitHand()
    assert chirp.apply_wrist_current(hand, {}) is None and hand.limits is None  # no key: every motor keeps max_current
