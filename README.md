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
| `elbow_song_P3/model_16400.pt` | stages 0-8, 10, 11 | stages 1-8 0.989, 슈퍼스타 0.997, 너에게난 0.929 |
