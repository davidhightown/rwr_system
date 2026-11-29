#!/usr/bin/env python3
r"""Add a policy trained on this machine (not on W&B) to a models folder, as download_policies.py does for W&B runs.

    python experiments/rl_inference/import_local_policy.py <rwr_faive_lab>/logs/rsl_rl/orca_baby_repose/<run> \\
        --name baby_ibex --models-dir models_baby [--action-alpha 0.5]

Takes the run's exported/policy.pt (written by rwr_faive_lab's play.py for the checkpoint it played) and saves it as
<models dir>/<name>_policy.pt with <name>_policy.json next to it. The .json has the same "training" block as a
downloaded model (action alpha, actor observations, history lengths, commands; from the run's params/), so
eval_policies.py and demo.py run the policy at its trained alpha. The checkpoint the export came from is found by
comparing the actor weights with the run's model_<n>.pt files.

--action-alpha: a run with an alpha curriculum (e.g. the aramp05 tasks) keeps its start alpha in params/env.yaml; the
alpha it ended at, which the policy must run with, is the last Curriculum/action_alpha/alpha in the run's TensorBoard
log. Give it with --action-alpha (required for such a run).
"""

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

from download_policies import training_summary  # noqa: E402


class _ParamsLoader(yaml.SafeLoader):
    """Reads Isaac Lab's params/*.yaml: python tuples as lists, other python objects (slices) as None."""


_ParamsLoader.add_constructor("tag:yaml.org,2002:python/tuple", lambda loader, node: loader.construct_sequence(node))
_ParamsLoader.add_multi_constructor("tag:yaml.org,2002:python/", lambda loader, suffix, node: None)


def load_params(run, name):
    return yaml.load((run / "params" / name).read_text(), Loader=_ParamsLoader) or {}


def source_checkpoint(run, exported):
    """The model_<n>.pt of the run whose actor weights the exported policy has (None if none matches)."""
    import torch
    weights = dict(torch.jit.load(str(exported), map_location="cpu").named_parameters())
    for checkpoint in sorted(run.glob("model_*.pt"), key=lambda p: -int(p.stem.split("_")[1])):
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]
        if all(k in state and torch.equal(v, state[k]) for k, v in weights.items()):
            return checkpoint
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path, help="The run folder (with exported/policy.pt and params/).")
    ap.add_argument("--name", required=True, help="Model name: saved as <name>_policy.pt.")
    ap.add_argument("--models-dir", type=Path, default=REPO / "models_baby",
                    help="Target folder (default models_baby/; relative paths are taken from the repo root).")
    ap.add_argument("--action-alpha", type=float, help="The alpha the policy runs with (needed for an alpha "
                    "curriculum run; otherwise the run's own alpha).")
    ap.add_argument("--force", action="store_true", help="Overwrite an existing model of that name.")
    args = ap.parse_args(argv)

    run = args.run.expanduser().resolve()
    exported = run / "exported" / "policy.pt"
    if not exported.is_file():
        raise SystemExit(f"{exported} does not exist: export the policy first with rwr_faive_lab's "
                         "scripts/rsl_rl/play.py --checkpoint <run>/model_<n>.pt")
    env, agent = load_params(run, "env.yaml"), load_params(run, "agent.yaml")
    has_alpha_curriculum = "action_alpha" in (env.get("curriculum") or {})
    if has_alpha_curriculum and args.action_alpha is None:
        raise SystemExit("This run has an alpha curriculum: give the alpha it ended at with --action-alpha (the last "
                         "Curriculum/action_alpha/alpha in its TensorBoard log).")
    config = {"env_cfg": env, "runner_cfg": agent}
    if args.action_alpha is not None:
        config["deploy_action_alpha"] = args.action_alpha
    training = training_summary(config)
    if not training:
        raise SystemExit(f"{run}/params/env.yaml has no environment config.")

    checkpoint = source_checkpoint(run, exported)
    if checkpoint is None:
        raise SystemExit(f"{exported} matches none of the run's checkpoints: export it again from this run.")

    models_dir = args.models_dir if args.models_dir.is_absolute() else REPO / args.models_dir
    target = models_dir / f"{args.name}_policy.pt"
    if target.exists() and not args.force:
        raise SystemExit(f"{target} exists (--force overwrites it).")
    models_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(exported, target)
    info = dict(source="local", run_dir=str(run), checkpoint=checkpoint.name,
                imported=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                metadata=dict(run_dir=run.name, checkpoint=str(checkpoint),
                              iteration=int(checkpoint.stem.split("_")[1])),
                training=dict(run=str(run), **training))
    target.with_suffix(".json").write_text(json.dumps(info, indent=1, default=str))
    print(f"{target} (from {run.name}/{checkpoint.name}, action alpha {training['action_alpha']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
