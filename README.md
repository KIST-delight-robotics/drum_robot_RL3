# drum_robot_RL3

Reinforcement learning for a drum-playing robot on Isaac Lab.

## Dependencies

| Component | Version | Role |
|---|---|---|
| Ubuntu | 22.04 | OS |
| NVIDIA driver | 580.x | GPU driver (RTX GPU required) |
| Python | 3.11 | runtime (required by Isaac Sim 5.1) |
| `uv` | any | virtual environment and Python 3.11 provisioning |
| Isaac Sim | 5.1.0 | physics simulation and rendering |
| Isaac Lab | 2.3.2 | RL environment framework on top of Isaac Sim |
| `torch` | 2.7.0 (CUDA 12.8) | policy training |
| `rsl-rl-lib` | 3.1.2 | RL algorithms (PPO) |
| `skrl` | 2.1.2 | RL algorithms |

## Installation

#### 1. Clone Repository

```bash
sudo apt update && sudo apt install -y git
git clone https://github.com/KIST-delight-robotics/drum_robot_RL3.git
cd drum_robot_RL3
```

All following steps run from the repository root.

#### Quick Start with Docker

The image bakes in everything — Python 3.11, Isaac Sim, Isaac Lab, torch.
It needs Docker with the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
and about 40 GB of disk.

```bash
./docker/build.sh      # build the image
./docker/run.sh        # shell in the container, venv already active
```

Building or running the image accepts the
[NVIDIA Omniverse License Agreement](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html)
(`OMNI_KIT_ACCEPT_EULA=YES` is set in the image).

This is the whole setup; the numbered steps 2–6 below are the manual
(non-Docker) alternative. Step 7 verifies either setup.

#### 2. Install system packages

```bash
sudo apt install -y build-essential cmake curl
curl -LsSf https://astral.sh/uv/install.sh | sh      # uv; skip if already installed
source $HOME/.local/bin/env                          # put uv on PATH in this shell
```

The NVIDIA driver must already be installed (`nvidia-smi` works).

#### 3. Create the virtual environment

```bash
uv venv --python 3.11 --seed .venv
source .venv/bin/activate
pip install --upgrade pip
```

#### 4. Install Isaac Sim

```bash
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
```

Running Isaac Sim requires accepting the
[NVIDIA Omniverse License Agreement](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html).
Answer `Yes` at the prompt on first launch (remembered inside `.venv`), or set:

```bash
export OMNI_KIT_ACCEPT_EULA=YES
```

#### 5. Install Isaac Lab

```bash
git clone --depth 1 -b v2.3.2 https://github.com/isaac-sim/IsaacLab.git thirdparty/IsaacLab
echo "setuptools<81" > /tmp/build-constraints.txt
UV_BUILD_CONSTRAINT=/tmp/build-constraints.txt ./thirdparty/IsaacLab/isaaclab.sh --install
```

The installer also installs `torch` 2.7.0 (CUDA 12.8) and the RL libraries.
Run it with conda deactivated, so it picks up `.venv`.

The build constraint is required: `flatdict`, an Isaac Lab dependency, does not
build with `setuptools` 81 or newer. Without it the `isaaclab` package is
skipped while the installer still reports success.

#### 6. Install this package

```bash
pip install -e .
```

#### 7. Verify

```bash
./thirdparty/IsaacLab/isaaclab.sh -p thirdparty/IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py \
    --task Isaac-Cartpole-v0 --headless --max_iterations 5
```

The run prints five `Learning iteration` blocks and exits cleanly.

## Usage

Activate the environment in each new terminal (not needed inside the Docker container):

```bash
source .venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES
```

#### Simulate

One drum robot on a ground plane. The motors hold the initial joint pose.

```bash
python scripts/simulate.py                           # GUI, until the window is closed
python scripts/simulate.py --headless --duration 5   # headless, 5 simulated seconds
python scripts/simulate.py --target left_elbow=-1.0 right_wrist=0.5   # joint position targets [rad]
```

Joint positions are printed once per simulated second.

#### Check the model

```bash
python scripts/checks/check_physics.py --headless   # the mechanism with motors removed: gravity, joint limits, self collision
python scripts/checks/check_motors.py --headless    # motor parameters, holding, step response, limits
python scripts/checks/check_drums.py --headless     # contact of the sticks with the drums: rebound, sensors
python scripts/checks/measure_hits.py --headless    # speed, force and duration of hits of different strength
python scripts/checks/check_env.py --headless --num_envs 1024   # the environment without learning, and its speed
```

#### Train

PPO from RSL-RL; the settings are in `drum_robot/rl/ppo_cfg.py`.

```bash
python scripts/train.py --headless                       # 1024 environments, 1000 iterations
python scripts/train.py --headless --resume logs/<run>/model_500.pt
python scripts/train.py --headless --gpus 0 1 --processes 2 --num_envs 2048   # 4 processes on 2 GPUs, one policy
python scripts/train.py --headless --resume logs/<run>/model_500.pt --shaping_decay 1000 2000   # shaping reward from all to none
python scripts/train.py --headless --stage 0 1 2 --stage_weights 0.25 0.5 1   # scores of stages 0 to 2, mixed
tensorboard --logdir logs                                # the curves
```

A run writes its settings, policies and curves to `logs/<date>_<time>`.

#### Training stages

The scores to train on are built from Sheets (`score/`) by the stages in
`drum_robot/tasks/stages/`, each the product of its variations. `--stage` picks the stages and
`--stage_weights` their shares; each episode draws a stage by its share, then one of its sheets.
Unless a stage says otherwise, a sheet has 16 events in 4/4, a tempo of 60 to 120 BPM in steps
of 5 (13), quarters, eighths or sixteenths, and one intensity of 0.5 to 1.0 in steps of 0.1 (6).

| Stage | Content | Sheets |
|---|---|---|
| 0 | Rests only: both hands wait over the snare. 13 tempi x 3 lengths | 39 |
| 1 | One drum, one hand, 16 notes. 8 drums x 2 hands x 13 x 3 x 6 | 3,744 |
| 2 | One drum, the hands taking turns. 8 drums x either hand first x 13 x 3 x 6 | 3,744 |
| 3 | Stage 1 with 4 of the 16 notes made rests, at 3 places drawn per sheet (fixed seed) | 11,232 |
| 4 | Stage 2 with rests, the same way | 11,232 |
| 5 | One hand moving between two drums, 4 or 2 notes on each in turn; the pairs of the one-hand rule (56) x 2 hands x 13 x quarters and eighths x 6 x 2 | 34,944 |
| 6 | Both hands at once, each on its own drum; the two-hand rule but the same drum and the three widest pairs (29) x 13 x 3 x 6 | 6,786 |
| 7 | The hands taking turns, the right first, each on its own drum; the two-hand rule but the same drum (32) x 13 x 3 x 6 | 7,488 |
| 8 | fill: 4 drums from left to right, 4 or 2 notes on each, the right hand first on each new drum (32,760); join: the hands on their own drums, then one comes over to the other's drum, and back (29,016) | 61,776 |
| 9 | far: stage 1 for the left hand on the ride and the right crash, the far side of the kit for that hand | 468 |
| 10 | groove: 2 bars, the right hand on the hi-hat or ride in eighths, the left on the snare on 2 and 4, with one cut in: an accent, two toms, or a left-to-right fill | 5,304 |
| 11 | songs: the songs of `data/songs` in pieces of 2 bars, a new piece every bar, at 0.85 and 1.0 times their tempo | 618 |

Rules of playing, as tables in `score/base/rule/`:
- `one_hand.py`: which drum one hand may play right after another (every pair for now).
- `two_hand.py`: where the two hands may be at once, the left hand's drum against the right
  hand's. The arms do not cross, but for drums close from left to right (snare and high tom,
  mid and floor tom) and for the right hand over the left on the snare (on the hi-hat or the
  left crash); the right hand makes and ends such a crossing, the left does not move while in it.

Generators in `score/generator/`: `repeat` (one instrument), `move` (instruments in turn),
`sequence` (written out event by event).

A hand idles (goes back over the snare) only when it rests at least 8 quarter notes before its
next hit, whatever the tempo; shorter rests it waits at the drum.

#### Watch a policy

```bash
python scripts/play.py                                       # the newest policy under logs/, one robot
python scripts/play.py --checkpoint logs/<run>/model_500.pt --stage 8
python scripts/play.py --checkpoint logs/<run>/model_500.pt --song data/songs/슈퍼스타.mid   # a MIDI file
python scripts/play.py --headless --video --checkpoint logs/<run>/model_500.pt --song data/songs/슈퍼스타.mid
```

`--video` writes `logs/<run>/videos/play/` at the real speed. A MIDI file is read by
`score/reader/midi.py` (the kick is left out unless `--kick <drum>`), and `score/reader/hands.py`
gives each note a hand. Songs are in `data/songs/` (not in git; see below for where to get them).

#### Songs: MIDI > TSV > play

The hands are chosen note by note and can be wrong (a fill all on one hand, say). Write the song
as a table, change the `hand` column (`L`, `R`) where it should be, and play the table:

```bash
python -m score.reader data/songs/너에게난.mid --out data/songs/너에게난.tsv   # MIDI > TSV
#   edit the hand column of data/songs/너에게난.tsv
python -m score.reader data/songs/너에게난.tsv                                # read it back: the table again, broken hand rules on stderr
python scripts/play.py --checkpoint <model>.pt --song data/songs/너에게난.tsv  # TSV > play
```

One line per note and per rest: seconds, bar, beat, hand, drum, intensity, length, bpm. Only bar,
beat, hand, drum and intensity of the notes are read back (`score/reader/tsv.py`); rests and
lengths follow from the notes of each hand, so a note moved to the other hand takes its rests
along. A hand playing two notes at once, or two hit times closer than 0.11 s, is refused with the
line; a broken hand rule (crossed arms, a pair the hands cannot take, a hand faster than 0.12 s)
is printed with the line and played. Stage 11 trains on `<song>.tsv` where there is one, else on
`<song>.mid`.

#### Trained policy on another computer

The latest policy is on Hugging Face (private: log in with an account that has access).
Install the repository as above, then:

```bash
curl -LsSf https://hf.co/cli/install.sh | bash -s        # the hf command, outside the venv
hf auth login                                            # a token from huggingface.co/settings/tokens
hf download Hanyu462/drum_robot_RL3 --exclude "songs/*" --local-dir models/elbow_song_P3
hf download Hanyu462/drum_robot_RL3 --include "songs/*" --local-dir data   # the songs into data/songs/

source .venv/bin/activate
export OMNI_KIT_ACCEPT_EULA=YES
python scripts/play.py --checkpoint models/elbow_song_P3/model_16400.pt --stage 8 --num_envs 4
python scripts/play.py --checkpoint models/elbow_song_P3/model_16400.pt --song data/songs/슈퍼스타.mid
python scripts/play.py --headless --video --checkpoint models/elbow_song_P3/model_16400.pt --song data/songs/너에게난.mid
python -m score.reader data/songs/너에게난.mid --out data/songs/너에게난.tsv   # then edit its hands and play the .tsv
```

Keep `settings.json` next to the model: play reads the physics and policy rates from it (500 Hz
and 50 Hz for this policy; without it, 1000 Hz and 100 Hz). `models/` is not tracked by git.

| Policy | Trained on | Recall without noise |
|---|---|---|
| `elbow_song_P3/model_16400.pt` | stages 0-8, 10, 11; a note leaves the window when hit or missed | stages 1-8 0.989, 슈퍼스타 0.997, 너에게난 0.929 |
| `logs/2026-12-29_19-18-28_time_window_Q1/model_18399.pt` (training computer only, not on Hugging Face) | as P3, from it; a note leaves at its time, hit or not (`--window_by_time 0`): the robot's rule | stage 6 0.947, stage 8 0.984, the three songs 0.989 |

#### Deploy: export for the real robot

The export follows drum_robot_RL2's, which the robot server consumes: the same files, key names,
joint order, motor ids and joint angles (RL2 robot angles). The server is in `server/`
(`server/drumrobot_server`, C++; its own README is `server/README.md`). It was copied from
`KIST-delight-robotics/phill_drum_RL` at `58bdb93` (2026-12-17); its history stays there. The
song audio of the server (`server/drumrobot_server/data/audio/*.wav`) is not in git; copy it from
there if a song needs it (without it the song plays without music).

##### Step by step

**0. The server first.** Today's server runs RL2 policies only. Given RL3's files it does not
start the policy (six graph inputs instead of nine, stride 4 instead of 3) and plays the song
open loop. Make the changes of *What the robot server has to change* (below) before step 4.

**1. Export and check**, on a computer with this repository and Isaac Sim. Each script ends with
exit 0; stop at the first one that fails.

```bash
cd ~/drum_robot_RL3
source .venv/bin/activate
uv pip install onnxruntime                                    # once
export OMNI_KIT_ACCEPT_EULA=YES
M=logs/2026-12-29_19-18-28_time_window_Q1/model_18399.pt      # a model trained with notes out by time; settings.json next to it
D=$(dirname $M)/deploy
python scripts/deploy/export_policy.py --checkpoint $M --out $D                    # policy.onnx, obs_constants.json
python scripts/deploy/dump_golden.py --onnx $D/policy.onnx --stage 10              # golden.json (stage 10 has rests)
python scripts/deploy/verify_export.py --checkpoint $M --onnx $D/policy.onnx --golden $D/golden.json   # no Isaac Sim
```

Other golden scores: `--stage 8 --seed 5`, or `--song data/songs/<song>.tsv --max_steps 3000`.

**2. The song and its hands.** The policy plays the hands of RL3's score reader; write the song
as a table, fix the `hand` column, and watch it in the simulation before the robot plays it.

```bash
python -m score.reader data/songs/<song>.mid --out data/songs/<song>.tsv
python scripts/play.py --checkpoint $M --song data/songs/<song>.tsv
```

**3. Copy to the robot computer.** The robot computer has this repository as well (no Isaac
Sim needed there: only `server/` is used). Keep RL2's files (`<robot>`: the ssh host of the
robot computer):

```bash
ssh <robot> 'git clone https://github.com/KIST-delight-robotics/drum_robot_RL3.git'   # once
ssh <robot> 'cd ~/drum_robot_RL3/server/drumrobot_server/data && cp -r policy policy_rl2'
scp $D/policy.onnx $D/obs_constants.json $D/golden.json <robot>:~/drum_robot_RL3/server/drumrobot_server/data/policy/
scp data/songs/<song>.tsv <robot>:~/drum_robot_RL3/server/drumrobot_server/data/scores/
```

**4. On the robot computer, without motors.** Run from `server/`: the server reads its settings
by relative paths.

```bash
cd ~/drum_robot_RL3/server
bash drumrobot_server/lib/onnxruntime/fetch.sh                # once
make -C drumrobot_server
make -C drumrobot_server ort-check                            # loads policy.onnx, inference time
make -C drumrobot_server golden-check                         # the server's observation against golden.json
```

**5. Run**, the locking pins in, power on (the server's README has the full procedure):

```bash
make run                                                      # the start-up log must show stride 4 for the policy
python3 drumrobot_client/main.py                              # in a second terminal
```

```
START               torque on, home pose; then pull the locking pins
READY
POSE|ready
PLAY|<id>           a song of config/play_list.json
PLAY_CTRL|stop      first runs: stop after about 15 s (the policy takes the arms and gives them back)
QUIT
```

Rename `data/policy/policy.onnx` to `policy.onnx.off` to play without the policy.
`PLAY_CTRL|speed|<scale>` also slows the score the policy sees; RL3 trained the songs at 0.85
and 1.0 of their tempo, and has not been tried at other speeds.

##### Test procedure for the first runs

One stage at a time; go on only when a stage has passed. Three places to type in: a terminal
on the training computer (this repository), a terminal on the robot computer (`make run`, the
server's log) and the server's client (`python3 drumrobot_client/main.py`, commands such as
`PLAY|<id>`).

**Stop at once** (`PLAY_CTRL|stop`, then `QUIT`; if that does not answer, cut the power) on:
`[Controller] 정책 워치독`, `[PolicyRunner] obs 생성 실패` again and again, a jump when the policy
takes or gives back the arms, an arm going where there is no drum, a stick or an arm touching
the robot or a stand, shaking. In MIT mode the server's torque check only logs (server README,
"안전 메커니즘"): the power switch must be in reach.

| Stage | Where | Commands | Passes when |
|---|---|---|---|
| 1. Export | training computer | step 1 | the three scripts end with exit 0 |
| 2. The song in the simulation | training computer | `python scripts/play.py --checkpoint $M --song data/songs/<song>.tsv` (play takes the model's rule: notes out at their time, as on the robot) | recall as in training; nothing touches the body in the video (`--headless --video`) |
| 3. Server without motors | robot computer | `make -C drumrobot_server ort-check`, `make -C drumrobot_server golden-check` | inference far inside 20 ms; the server's observation equal to `golden.json` |
| 4. Server bring-up, policy off | robot | sessions 1 to 3 of the server's README | as written there |
| 5. Start pose, policy off | robot | `START`, pins out, `READY`, then `MOVE\|waist\|0\|3.0`, `MOVE\|left_shoulder_1\|90\|3.0` ... for every joint of `train_start_pose`, `GET_STATUS` | the robot stands as in the first frame of `play.py`; `GET_STATUS` within 1 deg of it |
| 6. Policy, no drums, 15 s | robot, drums moved away or robot lifted | `PLAY\|<id>`, `PLAY_CTRL\|stop` after about 15 s, `QUIT` | the policy takes and gives back the arms without a jump; the strokes go to where the drums would be |
| 7. Policy, no drums, whole song | same | `PLAY\|<id>` to the end | no stop signal; torques in the motor log well inside the limits |
| 8. Policy with drums, 15 s | robot, drums in place | as stage 6 | the sticks land on the drums |
| 9. Whole song with drums | same | as stage 7 | |

`train_start_pose` in degrees (robot angles): waist 0, shoulder_1 90 and 90, shoulder_2 0 and 0,
elbows 90 and 90, wrists 90 and 90 (left and right).

After every run on the robot, keep `server/drumrobot_server/log/log_MMDD_HHmm_motors.csv` (joint
angles, speeds, torques) and look at it before the next stage. To go back: rename
`server/drumrobot_server/data/policy/policy.onnx` to `policy.onnx.off` (open loop again), or copy
`server/drumrobot_server/data/policy_rl2` back.

##### The checks and the files

| Step | Isaac Sim | What it does | Fails when |
|---|---|---|---|
| `export_policy.py` | yes (headless) | writes `policy.onnx` and `obs_constants.json`; runs the graph in torch and in onnxruntime on 64 random inputs | the two differ by more than 1e-5 |
| `dump_golden.py` | yes (headless) | drives the simulation with `policy.onnx` for one episode, writes `golden.json`; compares the observation the graph builds from the raw inputs with the environment's | (prints the difference) |
| `verify_export.py` | no | at every golden step: `policy.onnx` on the raw inputs vs the checkpoint's actor on the environment's observation | they differ by more than 1e-4 |

For P3: torch vs onnxruntime 3.7e-6; observation built vs environment's 2.4e-7, joint target 0
(825 steps, stage 8); deploy path vs training path 2.0e-6.

| File | What it is |
|---|---|
| `policy.onnx` | raw inputs > observation (normalisation, clamp) > actor mean > `action_mean` and `joint_target`; constants baked in (`drum_robot/deploy/policy_graph.py`) |
| `obs_constants.json` | RL2's keys where they apply (`obs_dim`, `act_dim`, `policy_tick_stride` 4, `policy_dt` 0.02, `train_step_dt`, `graph_does_normalization`, `position_frame`, `joint_order`, `motor_id_by_obs_index`, `action_scale`, limits, `max_lead_by_obs_index`, `actuator_gains`, `train_start_pose`, ...) and RL3's (`history_length`, `score_window`, `action_note`, `history_note`) |
| `golden.json` | the server's golden keys (`task`, `seed`, `step_dt`, `steps[]`: `t_score`, `joint_pos_motor_order`, `joint_vel_motor_order`, `raw`, `act`, `obs`) plus the score of the episode (`notes`, `rests`) and per step `joint_target` and `state` (the environment's target, the notes answered or missed in the step) |

Graph inputs (batch 1, float32), angles in RL2 robot angles, histories oldest first:

| Input | Shape | Content |
|---|---|---|
| `joint_pos` | 1 x 10 x 9 | joint angles [rad] of the last 10 policy steps; the newest (last) is the angle now |
| `joint_vel` | 1 x 10 x 9 | joint speeds [rad/s] |
| `action_history` | 1 x 10 x 9 | the graph's own `action_mean` of each of those steps (not the target) |
| `event_drum` | 1 x 8 x 2 x 8 | per hand (0 left, 1 right) its next 8 events: one-hot drum (`drum_names`), all 0 for a rest or no event |
| `time_to_event` | 1 x 8 x 2 | [s] from now; 0 where no event. Never negative with `window_by_time_s` 0 (a note leaves at its time) |
| `event_intensity` | 1 x 8 x 2 | 0..1 of the note; 0 for a rest or no event |

Every policy step (20 ms, 4 server ticks): read the joints, push them and the last `action_mean`
into the histories, fill the score window, run the graph, send `joint_target` to the drives and
hold it until the next step. At the start, fill every history frame with the joints read then
and every action with 0.

##### What the robot server has to change

The server runs RL2 policies today; for an RL3 policy:

- **Observation builder:** new. 10-frame histories of joint angles, speeds and actions, and per
  hand the next 8 events of the score (notes and rests). RL2's inputs `lead`, `tip_pos`,
  `drum_pos`, `arm_next`, `waist_des`, `waist_vel_des`, `yaw_des`, `yaw_vel_des` and
  `last_action` are gone, and with them the sticking planner and the alignment targets.
- **Graph I/O:** six inputs (above) instead of RL2's hard-coded nine; outputs `action_mean`
  (same name) and `joint_target`.
- **Joint target:** take `joint_target` as it is. RL2's `q_target = q_now + clamp(a, -1, 1) *
  action_scale * policy_dt` (clamped to the motors.json limits) does not apply: RL3's action is
  not clamped to +-1 and not integrated; the graph already keeps the target within
  `max_lead_by_obs_index` of the measured angle and within `joint_limit_*_rad`.
- **Rate:** `policy_tick_stride` 4 (20 ms) instead of 3 (15 ms).
- **Score and hands:** the policy's windows need RL3's hands. Read the song's table
  (`score/reader/tsv.py`: `seconds`, `hand`, `drum`, `intensity`) rather than assigning hands in
  the server.
- **Notes without a hit sensor:** a note leaves the window at its time + `score_window.window_by_time_s`
  (0 s for time_window_Q1), hit or not, as in training. The window needs no hit detection; the
  server's kinematic detector (`update_hit_state`) is not used for it.
- **Gains:** motors.json today has arm MIT 80 / 4 (as RL3's arm), waist 80 / 4 (RL3 trains
  40 / 5) and wrist `control_kp` / `control_kd` 40 / 4 (RL3 trains 10.6 N m/rad and 0.34
  N m s/rad; the server's changelog turned RL2's 2.1 / 0.035 into 60 / 1, about 28.6 per unit,
  which would make RL3's about 303 / 9.7: to be checked). Use `actuator_gains` while the policy
  runs, or train with the real gains.
- **Start:** move to `train_start_pose` (robot angles) before the policy starts. Every training
  episode starts there; the server's START, which moves the arms over the first drum, does not
  (its initial pose differs from it in the waist only: 10 deg against 0).

##### Cautions

- **Nothing here has been run on the robot.** The policy has only played in the simulation. For
  a first run: lower gains and torque limits on the drives, an e-stop in reach, the drums moved
  away (or the robot lifted) for the first song, nobody inside the arms' reach.
- **Joint order** is the Isaac articulation order, as in RL2: waist, left shoulder_1, right
  shoulder_1, left shoulder_2, right shoulder_2, left elbow, right elbow, left wrist, right wrist
  (`joint_order`; motor ids `motor_id_by_obs_index` [0, 2, 1, 5, 3, 6, 4, 8, 7]). It is not the
  order of `controlled_joints` in `env_cfg.py`.
- **Angles** in and out are RL2 robot angles: the robot USD's angle x `joint_usd_dir` (-1 for
  left shoulder_1, right shoulder_1, right shoulder_2, right elbow and left wrist;
  `drum_robot/deploy/conventions.py`, from RL2's specs). The server's motor layer (zeros,
  directions, motors.json limits) works in these angles and applies unchanged; the motors.json
  limits equal RL3's USD limits x `joint_usd_dir`. A wrong sign is not caught by any check
  here: still move one joint at a time, slowly, against the simulation before a policy runs.
- **Rates:** one graph call every 20 ms, the target held in between. The drives run the PD;
  their gains must match `actuator_gains` (stiffness [N m/rad], damping [N m s/rad]) after the
  drive's own unit and gear conversions.
- **Clock:** `time_to_event` must come from the same clock as the control loop. One step (20 ms)
  off changes the action by up to 0.5 rad.
- **Drum positions are baked into the graph** (`train_drum_pos_waist_frame_m`, waist frame: origin
  at the waist joint, x right, y forward, z up). They are RL3's, which differ from RL2's measured
  ones by 2.5 to 11 cm for seven of the eight drums. The real kit must stand where the graph
  says; moving a drum needs training with it there.
- **There is no hit sensor on the robot.** Deploy a model trained with notes leaving by time
  (`score_window.window_by_time_s` in `obs_constants.json` is a number, not null):
  time_window_Q1, trained from P3 with notes leaving at their time, as RL2's virtual hits. P3
  and earlier saw a note leave when it was hit, which only the simulation knows. Measured in the
  simulation without noise (256 environments, 50 s; recall / precision / wrong hits per target;
  report `docs/training_reports/2026-12-30_time_window.md`):

  | | stage 6 | stage 8 | the three songs (stage 11) |
  |---|---|---|---|
  | P3, notes out when hit (as trained) | 0.980 / 0.842 / 0.18 | 0.996 / 0.834 / 0.20 | 0.998 / 0.849 / 0.18 |
  | P3, notes out at their time | 0.836 / 0.667 / 0.42 | 0.856 / 0.747 / 0.29 | 0.894 / 0.745 / 0.31 |
  | time_window_Q1, notes out at their time | 0.947 / 0.821 / 0.21 | 0.984 / 0.794 / 0.26 | 0.989 / 0.899 / 0.11 |

  Most wrong hits are a second hit on the same drum within 0.25 s (P3 has them as well); a note
  hit early stays shown until its time. Most remaining misses are hits 50 to 150 ms early.
- **Score timing** as trained: nothing is shown until 1 s before the first note; rests of a hand
  are shown as events (drum all 0) until they start. Two hit times closer than 0.11 s are refused
  by the readers; the policy has not seen them.
- **Not modelled in training,** where RL2 modelled some of it: encoder resolution (RL2 cut the
  joint angles and speeds to the encoders' steps), wrist speed (RL2 took it by finite difference,
  as the Maxon wrists give no speed; RL3 trained on exact speeds), action delay (RL2 trained with
  a random delay; RL3 with none), sensor noise, friction, heat. The wrists are 2.4 N m motors
  with a power limit; expect them to differ most.
- **Limits:** set the same position limits in the drives as `joint_limit_*_rad` as well.
- **End of a song:** the simulation resets to the start pose at once. On the robot, return to
  the start pose slowly with your own trajectory.
- **One export per checkpoint:** export again after every new model, with its `settings.json`
  next to it, and run all three steps.
