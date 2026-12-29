"""Watch a trained policy play.

    python scripts/play.py                                      # the newest policy under logs/
    python scripts/play.py --checkpoint logs/<run>/model_500.pt
    python scripts/play.py --stage 1                            # only the scores of this stage
    python scripts/play.py --headless --num_envs 256            # no window, only the results
    python scripts/play.py --headless --video                   # a video at the real speed
    python scripts/play.py --headless --video --video_speed 2   # the same video, twice as fast
    python scripts/play.py --song data/songs/<song>.mid         # a song (score/reader/midi.py)
    python scripts/play.py --song data/songs/<song>.tsv         # its table, hands changed by hand (score/reader/tsv.py)
    python scripts/play.py --song data/songs/<song>.mid --kick floor   # its kick on the floor tom

The policy plays its mean action, without the noise of training. After every episode the
results of the episodes that ended are printed. Play computes only the hit part of the reward
(RewardCfg.hits_only), and draws the window and the video every VIDEO_FRAME_S. It still runs
slower than real time, about 5 to 6 times for one robot. To see it at its speed, record a
video: --video writes
logs/<run>/videos/play/<checkpoint>_<time>.mp4, one frame every VIDEO_FRAME_S of simulated
time from the viewport's camera (looking at environment 0), and stops after --video_length
policy steps or, if not given, when the first episode ends. --video_speed plays it faster: a frame
every that many times VIDEO_FRAME_S of simulated time, at the same frame rate (fewer frames to
render, so it is also recorded faster).

With a window, the playing surface of a drum changes colour (a thin disc laid over it) to
show what the score asks and what happened:

    black      a target of this drum comes within LEAD_S
    sky blue   a target of the right hand: grows from the centre over the black and fills
               it at the time of the target
    green      the same for a target of the left hand
    white      the target was hit in time, by its hand (not yellow or orange: the cymbals have those)
    red        the target was missed: its time, tolerance included, went by without a hit,
               or its drum was hit too early (HitMatcherCfg.early_fail_s)

Every target ends in white or in red, which stay for FLASH_S. A hit that answers no target
(another drum, too early, too late, a second hit) shows nothing here; it is in the printed
wrong_per_target.
"""

import argparse
import dataclasses
import glob
import os
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Watch a trained policy play.")
parser.add_argument("--checkpoint", type=str, default=None, help="A model_<iteration>.pt; default: the newest under logs/.")
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--stage", type=int, nargs="+", default=None, help="Play the scores of these stages (tasks/stages), mixed; default: stage 1.")
parser.add_argument("--stage_weights", type=float, nargs="+", default=None, help="Share of each stage of --stage; default: the same.")
parser.add_argument("--episodes", type=int, default=None, help="Stop after this many episodes; default: until the window is closed.")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--video", action="store_true", help="Record a video at the real speed (see above); works with --headless.")
parser.add_argument("--video_length", type=int, default=None, help="Policy steps to record; default: until the first episode ends.")
parser.add_argument("--video_speed", type=float, default=1.0, help="Playback speed of the video: 2 plays it twice as fast.")
parser.add_argument("--physics_hz", type=int, default=None, help="Physics rate; default: as the run of the checkpoint.")
parser.add_argument("--policy_hz", type=int, default=None, help="Policy rate; default: as the run of the checkpoint.")
parser.add_argument("--no_rests", action="store_true", help="Show the policy the notes only (models before 12-22 16:37).")
parser.add_argument("--window_by_time", type=lambda text: text if text == "off" else float(text), default=None, metavar="S",
                    help="A note leaves the policy's window S seconds after its time, hit or not: a robot without hit "
                         "sensing (0 = at its time); off: when answered or missed. Default: as the run of the checkpoint.")
parser.add_argument("--song", type=str, default=None, help="Play this MIDI file or table (.tsv) instead of the stages.")
parser.add_argument("--kick", type=str, default=None, help="With --song of a MIDI file: play its kick on this drum; default: left out.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.song is not None and args.stage is not None:
    parser.error("--song and --stage: give one of them")
if args.kick is not None and args.song is None:
    parser.error("--kick goes with --song")
if args.checkpoint is None:
    found = glob.glob(os.path.join("logs", "*", "model_*.pt"))
    if not found:
        parser.error("no logs/*/model_*.pt found; give --checkpoint")
    args.checkpoint = max(found, key=os.path.getmtime)
if args.video:
    args.enable_cameras = True  # renders without a window too
simulation_app = AppLauncher(args).app

import torch

from drum_robot.env.drum_env import DrumEnv
from drum_robot.env.env_cfg import DrumEnvCfg, rates_of_run, set_rates, window_of_run
from drum_robot.instruments.drum_cfg import DRUMS, PADS, PLAYING_RADIUS
from drum_robot.rl.ppo_cfg import ppo_cfg
from drum_robot.rl.rsl_rl_env import RslRlEnv
from drum_robot.rl.runner import Runner
from drum_robot.tasks import stages
from drum_robot.tasks.score import NO_TICK

LEAD_S = 0.3  # a target is shown this long before its time
VIDEO_FRAME_S = 0.04  # a frame every this much simulated time: 25 frames per second, 4 policy steps
VIDEO_RESOLUTION = (1280, 720)
# The camera of the video and of the window, in the frame of environment 0 [m]: in front of
# the robot and to its right, above the drums, looking at the snare.
CAMERA_EYE = (1.3, 2.0, 1.6)
CAMERA_TARGET = (0.05, 0.35, 0.7)
FLASH_S = 0.1  # a result is shown this long
PAD_LIFT = 0.003  # of the disc above the head of a pad, along the drum normal [m]
CYMBAL_LIFT = 0.016  # above the dome centre of a cymbal: clears the bell, which stands 12 mm high [m]
RIGHT_TARGET, CORRECT, MISSED, BACK, LEFT_TARGET = range(5)  # order of the marker colours below
MARKER_COLORS = [(0.0, 0.45, 1.0), (1.0, 1.0, 1.0), (1.0, 0.1, 0.1), (0.0, 0.0, 0.0), (0.0, 0.7, 0.1)]

SHOWN = ["recall", "precision", "full_success", "timing_mae_ms", "speed_error", "wrong_per_target", "slow_contact",
         "body_touch", "left_hand", "saturation"]


env_cfg = DrumEnvCfg(num_envs=args.num_envs)
env_cfg.sim.device = args.device  # --device of the app launcher, e.g. cuda:1 while a training uses the first GPU
physics_hz, policy_hz = rates_of_run(args.checkpoint)
set_rates(env_cfg, args.physics_hz or physics_hz, args.policy_hz or policy_hz)
env_cfg.reward = dataclasses.replace(env_cfg.reward, hits_only=True)  # the policy does not see the reward
env_cfg.render_every = max(1, round(VIDEO_FRAME_S / (env_cfg.sim.dt * env_cfg.decimation)))
window = window_of_run(args.checkpoint) if args.window_by_time is None else None if args.window_by_time == "off" else args.window_by_time
env_cfg.score = dataclasses.replace(env_cfg.score, seed=args.seed, show_rests=not args.no_rests, window_by_time_s=window,
                                    stages=stages.mix(args.stage, args.stage_weights) if args.stage else env_cfg.score.stages)
if args.song is not None:
    from score.reader import read_song
    try:
        song = read_song(args.song, args.kick)
    except ValueError as error:
        parser.error(str(error))
    hit_times = len({start for start, _, _ in song.sheet.notes()})
    print(f"song: {song.sheet.title}, {song.sheet.seconds:.1f} s, {hit_times} hit times, toms {song.toms}, "
          f"left out {dict(song.dropped)}, hands {song.hands['notes']}, broken hand rules {song.hands['broken']}", flush=True)
    for line, seconds, why in song.hands.get("at", [])[:10]:
        print(f"  line {line} ({seconds} s): {', '.join(why)}", flush=True)
    env_cfg.score = dataclasses.replace(env_cfg.score, max_hits=max(env_cfg.score.max_hits, hit_times),
                                        stages=((1.0, stages.StageCfg("song", song=args.song, kick=args.kick)),))

env = RslRlEnv(DrumEnv(env_cfg), log_interval=1)
runner = Runner(env, ppo_cfg(), log_dir=None, device=str(env.device))
runner.load(args.checkpoint, load_optimizer=False)
policy = runner.get_inference_policy(device=str(env.device))
print(f"policy: {args.checkpoint}", flush=True)

drum_env = env.env
origin = drum_env.scene.env_origins[0].tolist()
drum_env.sim.set_camera_view([o + e for o, e in zip(origin, CAMERA_EYE)], [o + t for o, t in zip(origin, CAMERA_TARGET)])
show_markers = not args.headless or args.video
if show_markers:
    import isaaclab.sim as sim_utils
    from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

    markers = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/score", markers={
        # A disc of radius 1 m, scaled to the playing radius of each drum below.
        name: sim_utils.CylinderCfg(radius=1.0, height=0.002, axis="Z",
                                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, emissive_color=color))
        for name, color in zip(("right_target", "correct", "missed", "back", "left_target"), MARKER_COLORS)  # in the order of the codes above
    }))
    detector, matcher = drum_env.detector, drum_env.matcher
    num_envs, num_drums = detector.drum_pos.shape[:2]
    lift = torch.tensor([PAD_LIFT if Path(drum.spawn.usd_path).stem in PADS else CYMBAL_LIFT for drum in DRUMS.values()],
                        device=drum_env.device)  # (M,)
    # Two discs per drum: the black one, and 1 mm above it the coloured one. (2 * N * M, ...), black first.
    marker_pos = torch.cat([(detector.drum_pos + (lift[:, None] + extra) * detector.drum_normal).reshape(-1, 3) for extra in (0.0, 0.001)])
    marker_rot = torch.tensor([drum.init_state.rot for drum in DRUMS.values()], device=drum_env.device).repeat(2 * num_envs, 1)  # (2 * N * M, 4)
    radius = torch.tensor([PLAYING_RADIUS[name] for name in DRUMS], device=drum_env.device)  # (M,)
    marker_scale = torch.stack([radius, radius, torch.ones_like(radius)], dim=-1)  # (M, 3)
    lead_ticks = round(LEAD_S / drum_env.physics_dt)
    flash_steps = round(FLASH_S / drum_env.policy_dt)
    result = torch.zeros(num_envs, num_drums, dtype=torch.long, device=drum_env.device)  # colour of the flash
    flash = torch.zeros_like(result)  # policy steps the flash still lasts
    far = 1_000_000_000  # physics ticks, for a drum with no target to come
    last_scales = last_colours = None  # what the discs show now


def update_markers(live: torch.Tensor):
    """Show the targets and the results of the last policy step. live: (N,) bool, the
    environments that were not reset in it; for the others the score is already the new one."""
    score = drum_env.score
    drum = score.drum_ids  # (N, S, 2), below 0: no target
    index = drum.clamp(min=0).view(num_envs, -1)

    def per_drum(targets: torch.Tensor) -> torch.Tensor:
        """(N, S, 2) bool of targets -> (N, M) number of them by drum."""
        return torch.zeros_like(result).scatter_add_(1, index, (targets & (drum >= 0)).view(num_envs, -1).long())

    for code, happened in ((CORRECT, per_drum(matcher.matched_now) > 0), (MISSED, per_drum(matcher.missed_now) > 0)):
        happened = happened & live[:, None]
        result[happened] = code
        flash[happened] = flash_steps
    flash[~live] = 0

    # Physics ticks until the nearest target of every drum that is not answered yet: (N, M).
    tick = (drum_env.episode_step * drum_env.cfg.decimation)[:, None]
    pending = (score.hit_ticks != NO_TICK)[:, :, None] & (drum >= 0) & ~matcher.target_matched & ~matcher.target_missed
    wait = torch.where(pending, (score.hit_ticks - tick)[:, :, None], far)  # (N, S, 2) per hand
    left, right = (torch.full_like(result, far).scatter_reduce_(1, drum[:, :, hand].clamp(min=0), wait[:, :, hand], "amin")
                   for hand in (0, 1))
    wait = torch.minimum(left, right)
    by_hand = torch.where(right < left, RIGHT_TARGET, LEFT_TARGET)  # the hand of the nearest target
    target = wait <= lead_ticks
    filled = (1.0 - wait.clamp(min=0).float() / lead_ticks).clamp(0.0, 1.0)  # share of the radius; 1 from the target time on
    flashing = flash > 0
    black = (target & ~flashing).float()[:, :, None] * marker_scale  # (N, M, 3); size 0: not shown
    size = torch.where(flashing, 1.0, filled * target)[:, :, None]
    colour = torch.cat([size * marker_scale[:, :2], (size > 0).float()], dim=-1)  # the disc grows, its thickness stays
    scales = torch.cat([black.view(-1, 3), colour.view(-1, 3)])
    colours = torch.cat([torch.full_like(result, BACK).view(-1), torch.where(flashing, result, by_hand).view(-1)])
    # Write to the stage only what changed: every write makes the viewport rebuild the discs.
    global last_scales, last_colours
    if last_scales is None:
        markers.visualize(translations=marker_pos, orientations=marker_rot, scales=scales, marker_indices=colours)
    elif not torch.equal(colours, last_colours):
        markers.visualize(scales=scales, marker_indices=colours)
    elif not torch.equal(scales, last_scales):
        markers.visualize(scales=scales)
    last_scales, last_colours = scales, colours
    flash.sub_(1).clamp_(min=0)


video = None
if args.video_speed <= 0:
    raise ValueError(f"--video_speed {args.video_speed}: expected a value above 0")  # below 1 rounds to real speed
if args.video:
    import imageio
    import numpy as np
    import omni.replicator.core as rep

    product = rep.create.render_product("/OmniverseKit_Persp", VIDEO_RESOLUTION)
    rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
    rgb.attach([product])
    for _ in range(10):  # the renderer warms up: its first frames are empty
        drum_env.sim.render()
    video_dir = Path(args.checkpoint).parent / "videos" / "play"
    video_dir.mkdir(parents=True, exist_ok=True)
    video_path = video_dir / f"{Path(args.checkpoint).stem}_{time.strftime('%Y-%m-%d_%H-%M-%S')}.mp4"
    video = imageio.get_writer(video_path, fps=round(1.0 / VIDEO_FRAME_S), codec="libx264", quality=8, macro_block_size=1)
    frame_steps = max(1, round(args.video_speed * VIDEO_FRAME_S / drum_env.policy_dt))  # policy steps per frame
    if args.video_length is None and args.episodes is None:
        args.episodes = 1


def write_frame():
    if not drum_env.sim.has_gui():
        drum_env.sim.render()  # the environment renders only for a window
    data = rgb.get_data()
    frame = np.frombuffer(data, dtype=np.uint8).reshape(*data.shape)
    if frame.size:
        video.append_data(frame[:, :, :3])


episodes = steps = 0
parts = drum_env.score.part.clone()  # the stages of the episodes being played
obs = env.get_observations()
started = last_print = time.time()
try:
    with torch.inference_mode():
        while simulation_app.is_running() and (args.episodes is None or episodes < args.episodes) \
                and (args.video_length is None or steps < args.video_length):
            obs, _, dones, extras = env.step(policy(obs))
            steps += 1
            if show_markers:
                update_markers(dones == 0)
            if video is not None and steps % frame_steps == 0:
                write_frame()
            if video is not None and time.time() - last_print > 30.0:  # progress of environment 0's episode
                last_print = time.time()
                done_s = drum_env.episode_step[0].item() * drum_env.policy_dt
                total_s = drum_env.score.end_tick[0].item() * drum_env.physics_dt
                left = (last_print - started) / max(steps, 1) * max(total_s - done_s, 0.0) / drum_env.policy_dt
                print(f"recording {done_s:.0f} / {total_s:.0f} s, about {left / 60:.0f} min left", flush=True)
            if dones.any():
                ended = dones.nonzero().squeeze(-1)
                episodes += len(ended)
                played = ", ".join(sorted({drum_env.score.stage_names[k] for k in parts[ended].tolist()}))
                log = extras.get("log", {})
                text = "  ".join(f"{name} {log[name]:.2f}" for name in SHOWN if name in log)
                print(f"[{episodes} episodes] {played}: {text}", flush=True)
                parts[ended] = drum_env.score.part[ended]
finally:  # Ctrl+C too: the video file is closed and plays
    if video is not None:
        video.close()
        speed = frame_steps * drum_env.policy_dt / VIDEO_FRAME_S
        print(f"video: {video_path}, {steps * drum_env.policy_dt:.1f} s simulated, played {speed:g} times as fast", flush=True)
env.close()
simulation_app.close()
