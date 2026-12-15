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
tensorboard --logdir logs                                # the curves
```

A run writes its settings, policies and curves to `logs/<date>_<time>`.

#### Watch a policy

```bash
python scripts/play.py                                       # the newest policy under logs/, one robot
python scripts/play.py --checkpoint logs/<run>/model_500.pt --kinds groove
```
