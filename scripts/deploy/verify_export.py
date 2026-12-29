"""Check that the exported graph gives the actions of the trained agent, as drum_robot_RL2's
verify_export.py. Run it after every export, before installing on the robot.

    python scripts/deploy/verify_export.py --checkpoint models/elbow_song_P3/model_16400.pt \
        --onnx models/elbow_song_P3/deploy/policy.onnx --golden models/elbow_song_P3/deploy/golden.json

Compares, at every step of golden.json (dump_golden.py):
    A. deploy path    raw inputs (robot angles) > policy.onnx > action_mean
    B. training path  the environment's observation > the checkpoint's actor > action, in robot
                      angles (x joint_usd_dir)
and also policy.onnx's outputs now with those dumped (action_mean, and joint_target with the
environment's target where the episode did not end). Needs torch, numpy and onnxruntime; no Isaac Sim.
Exit 1 if A and B differ by more than --tol.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from drum_robot.deploy.policy_graph import INPUTS, actor_from  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True, type=Path)
parser.add_argument("--onnx", required=True, type=Path)
parser.add_argument("--golden", required=True, type=Path)
parser.add_argument("--tol", type=float, default=1e-4)
a = parser.parse_args()

state = torch.load(a.checkpoint, map_location="cpu", weights_only=False)["model_state_dict"]
actor = actor_from(state).eval()
print(f"[1/3] checkpoint {a.checkpoint.name}: actor {[l.out_features for l in actor if isinstance(l, torch.nn.Linear)]}")

g = json.loads(a.golden.read_text())
steps = g["steps"]
sign = np.asarray(g["joint_usd_dir"], dtype=np.float32)
session = ort.InferenceSession(str(a.onnx), providers=["CPUExecutionProvider"])
shapes = {i.name: [1 if isinstance(d, str) else d for d in i.shape] for i in session.get_inputs()}
print(f"[2/3] golden {len(steps)} steps ({g.get('task', '?')}, seed {g.get('seed')})")

errs, errs_act, errs_target = [], [], []
for st in steps:
    feed = {n: np.asarray(st["raw"][n], dtype=np.float32).reshape(shapes[n]) for n in INPUTS}
    got, target = session.run(["action_mean", "joint_target"], feed)
    with torch.no_grad():
        want = actor(torch.tensor(st["obs"], dtype=torch.float32)[None])[0].numpy() * sign
    errs.append(float(np.abs(got[0] - want).max()))
    errs_act.append(float(np.abs(got[0] - np.asarray(st["act"], dtype=np.float32)).max()))
    if not st["state"]["done"]:
        errs_target.append(float(np.abs(target[0] - np.asarray(st["state"]["sim_joint_target"], dtype=np.float32)).max()))

e = np.asarray(errs)
worst = int(e.argmax())
print(f"[3/3] deploy path vs training path ({len(e)} steps)")
print(f"      largest {e.max():.4e}   p99 {np.percentile(e, 99):.4e}   median {np.median(e):.4e}   worst step {worst}")
print(f"      policy.onnx now vs dumped action_mean: largest {max(errs_act):.2e}")
print(f"      joint_target vs the environment's: largest {max(errs_target) if errs_target else float('nan'):.2e}")
if e.max() > a.tol:
    print(f"\n      !! mismatch (allowed {a.tol:.1e}): the graph does not give the trained actions.")
    print("         suspects: 1) joint_usd_dir signs 2) joint order 3) joint_center / half range 4) history order "
          "(oldest first) 5) action_history timing 6) time clamp and scale")
    print("         Do not deploy in this state.")
    sys.exit(1)
print("\n      PASSED: the deploy graph gives the actions of the trained agent.")
sys.exit(0)
