"""import_local_policy.py on a fake local run (no Isaac Lab, no hand)."""

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/rl_inference"))

import import_local_policy  # noqa: E402

ENV_YAML = """\
actions:
  joint_pos:
    alpha: 0.2
    clip: !!python/tuple
    - -1.0
    - 1.0
observations:
  policy:
    joint_pos:
      func: a
      history_length: 3
      slice: !!python/object/apply:builtins.slice
      - 0
      - 2
      - null
commands:
  continuous_rotation:
    angular_vel_range: !!python/tuple
    - 0.0
    - 0.0
    - 2.2
"""


class Actor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = torch.nn.Sequential(torch.nn.Linear(4, 2))

    def forward(self, x):
        return self.actor(x)


def make_run(tmp_path, curriculum=False):
    run = tmp_path / "2026-11-28_11-35-00_baby_test_s2"
    (run / "params").mkdir(parents=True)
    (run / "exported").mkdir()
    env = ENV_YAML + ("curriculum:\n  action_alpha:\n    func: x\n" if curriculum else "")
    (run / "params" / "env.yaml").write_text(env)
    (run / "params" / "agent.yaml").write_text("obs_groups:\n  policy:\n  - policy\n")
    torch.manual_seed(0)
    for iteration in (100, 200):
        actor = Actor()
        torch.save({"model_state_dict": actor.state_dict(), "iter": iteration}, run / f"model_{iteration}.pt")
        if iteration == 100:
            torch.jit.script(actor).save(str(run / "exported" / "policy.pt"))
    return run


def test_imports_the_exported_checkpoint_with_its_training_info(tmp_path):
    run = make_run(tmp_path)
    assert import_local_policy.main([str(run), "--name", "baby", "--models-dir", str(tmp_path / "models")]) == 0
    info = json.loads((tmp_path / "models" / "baby_policy.json").read_text())
    assert info["checkpoint"] == "model_100.pt"  # the export's weights, not the last checkpoint
    assert info["training"]["action_alpha"] == 0.2
    assert info["training"]["history"] == {"joint_pos": 3}
    assert info["training"]["commands"] == {"continuous_rotation": {"angular_vel_range": [0.0, 0.0, 2.2]}}
    assert (tmp_path / "models" / "baby_policy.pt").is_file()
    with pytest.raises(SystemExit, match="exists"):
        import_local_policy.main([str(run), "--name", "baby", "--models-dir", str(tmp_path / "models")])


def test_alpha_curriculum_run_needs_the_final_alpha(tmp_path):
    run = make_run(tmp_path, curriculum=True)
    with pytest.raises(SystemExit, match="--action-alpha"):
        import_local_policy.main([str(run), "--name", "baby", "--models-dir", str(tmp_path / "models")])
    import_local_policy.main([str(run), "--name", "baby", "--models-dir", str(tmp_path / "models"),
                              "--action-alpha", "0.5"])
    info = json.loads((tmp_path / "models" / "baby_policy.json").read_text())
    assert info["training"]["action_alpha"] == 0.5
