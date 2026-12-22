"""Vectorized drum environment: joint position targets in, hit events and observations out.

It connects the existing pieces (simulation, scene, motors, contact sensors, stick state,
hit detector, score, hit matcher, reward, observation) with one loop and nothing else. The
link to a learning library comes later. Import only after the Isaac Sim app is running.

One policy step:
    action -> joint target (held for the whole step) -> `decimation` physics steps, the hit
    detector and the hit matcher after each one -> reward -> end of the score or time limit
    -> reset of the environments that ended, each with a new score -> observation.
"""

import functools
import math
from pathlib import Path

import torch

from isaaclab.actuators import DCMotorCfg
from isaaclab.scene import InteractiveScene
from isaaclab.sim import SimulationContext

from drum_robot.actuators import dc_motor
from drum_robot.env.env_cfg import DrumEnvCfg
from drum_robot.instruments.drum_cfg import CYMBALS, DRUMS
from drum_robot.env.step_graph import StepGraph
from drum_robot.observations.observation import Observation
from drum_robot.rewards.background.arm_comfort import COMFORT_DEG
from drum_robot.rewards.phase import SEGMENTS
from drum_robot.rewards.reward import Reward
from drum_robot.rewards import waist
from drum_robot.rewards.waist import snare_angle
from drum_robot.robots.robot_cfg import JOINT_LIMITS_DEG, WAIST_JOINT_HEIGHT
from drum_robot.sensors.contact_cfg import STICK_PARTS, ZONES
from drum_robot.state import stick_state
from drum_robot.state.joint_work import JointWork
from drum_robot.tasks.hit_detector import HitDetector
from drum_robot.tasks.hit_matcher import HitMatcher
from drum_robot.tasks import stages
from drum_robot.tasks.score import Score

# What is kept of every physics step of a policy step: buffer name -> field of StickHits.
def percentile(counts: list[float], q: float, width: float) -> float:
    """The q quantile of a histogram of bins `width` wide from 0, as the upper edge of its bin;
    inf in the last bin (everything above); nan if empty."""
    total = sum(counts)
    if total <= 0:
        return float("nan")
    seen = 0.0
    for i, c in enumerate(counts):
        seen += c
        if seen >= q * total:
            return (i + 1) * width if i < len(counts) - 1 else float("inf")
    return float("inf")


EVENT_FIELDS = {
    "hit": "hit",
    "tip_onset": "tip_onset",
    "off_center": "off_center",
    "tip_bad_zone": "tip_bad_zone",
    "body_touch": "body_touch",
    "hit_speed": "speed",
    "hit_distance": "distance",
    "hit_tangent_speed": "tangent_speed",
    "physics_step": "physics_step",
    "tip_resting": "tip_resting",
    "body_resting": "body_resting",
    "bad_contact": "bad_contact",
}
# Summed over an episode by the environment itself, next to what the reward counts.
# valid_hits: arrivals fast enough to count, on any drum; of those the speed towards the surface and along it [m/s],
# and the share of the kinetic energy of the tip that went towards the surface.
ENV_SUMS = ["reward", "reward_task", "reward_shaping", "steps", "saturation", "off_center", "tip_bad_zone", "body_touch", "slow_contact",
            "valid_hits", "hit_normal_speed", "hit_tangent_speed", "hit_efficiency"]


class DrumEnv:
    def __init__(self, cfg: DrumEnvCfg):
        self.cfg = cfg
        decimation = cfg.decimation
        # The contact sensors are read through `StickReader`, at every physics step: without a
        # history Isaac Lab's own update of them does nothing, and reads only when asked for `data`.
        sensors = {f"{part}_contact": getattr(cfg.scene, f"{part}_contact").replace(history_length=0)
                   for part in STICK_PARTS}
        self.sim = SimulationContext(cfg.sim)
        self.scene = InteractiveScene(cfg.scene.replace(num_envs=cfg.num_envs, **sensors))
        self.sim.reset()

        self.robot = self.scene["robot"]
        self.device = self.sim.device
        self.num_envs = self.scene.num_envs
        self.physics_dt = self.sim.get_physics_dt()
        self.policy_dt = self.physics_dt * decimation
        self.max_episode_steps = None if cfg.episode_length_s is None else round(cfg.episode_length_s / self.policy_dt)

        # Controlled joints, in the order they have in the robot.
        joint_ids, self.joint_names = self.robot.find_joints(cfg.controlled_joints)
        self.joint_ids = torch.tensor(joint_ids, device=self.device)
        self.num_actions = len(joint_ids)

        # Start pose of all joints; target lead and limits of the controlled ones.
        self.default_joint_pos = self.robot.data.default_joint_pos.clone()
        self.action_scale = cfg.action_scale  # [rad]
        # Largest distance of a target from the measured angle, per motor group (DrumEnvCfg).
        groups = set(self.robot.actuators)
        for name, given in (("target_lead_scale", set(cfg.target_lead_scale)), ("target_lead_full_range", set(cfg.target_lead_full_range))):
            if given - groups:
                raise ValueError(f"{name}: no motor group {sorted(given - groups)} in {sorted(groups)}")
        if set(cfg.target_lead_scale) & set(cfg.target_lead_full_range):
            raise ValueError(f"motor groups in both target_lead_scale and target_lead_full_range: "
                             f"{sorted(set(cfg.target_lead_scale) & set(cfg.target_lead_full_range))}")
        lead = torch.zeros(self.robot.num_joints, device=self.device)
        for group, actuator in self.robot.actuators.items():
            if set(actuator.joint_names) & set(self.joint_names):
                if group in cfg.target_lead_full_range:
                    if not isinstance(actuator.cfg, DCMotorCfg):
                        raise ValueError(f"target_lead_full_range: motor group {group} is not a DC motor model")
                    lead[actuator.joint_indices] = dc_motor.full_range_lead(actuator.cfg)
                else:
                    scale = cfg.target_lead_scale.get(group, 1.0)
                    lead[actuator.joint_indices] = scale * actuator.cfg.effort_limit_sim / actuator.cfg.stiffness
        self.max_lead = lead[self.joint_ids]  # (A,) [rad]
        # The observation keeps scaling the joint angles by the ranges of the USD file, so that
        # a policy trained before the narrower limits reads the same; the targets and the
        # joint limit penalty take the narrower ones.
        self.usd_joint_limits = self.robot.data.joint_pos_limits[0, self.joint_ids].clone()
        ids, names = self.robot.find_joints(list(JOINT_LIMITS_DEG), preserve_order=True)
        narrower = torch.tensor([[math.radians(a) for a in JOINT_LIMITS_DEG[name]] for name in names], device=self.device)
        self.robot.write_joint_position_limit_to_sim(narrower[None].repeat(self.num_envs, 1, 1), joint_ids=ids)
        limits = self.robot.data.joint_pos_limits[0, self.joint_ids]
        self.joint_low, self.joint_high = limits[:, 0], limits[:, 1]

        self.tip_ids = torch.tensor(stick_state.tip_body_ids(self.robot), device=self.device)
        self.wrist_ids, self.elbow_ids = (torch.tensor(ids, device=self.device) for ids in stick_state.wrist_body_ids(self.robot))
        self.upper_arm_ids = torch.tensor(stick_state.upper_arm_body_ids(self.robot), device=self.device)
        self.waist_joint = self.robot.find_joints("waist_joint")[0][0]
        self.waist_action = self.joint_names.index("waist_joint")
        self.detector = HitDetector(self.scene.env_origins, self.physics_dt)
        # Zone -> drum, to count a stroke that lands on two zones of a drum once.
        drum_names = list(DRUMS)
        self.zone_to_drum = torch.zeros(len(ZONES), len(drum_names), device=self.device)
        for zone, (drum, _) in enumerate(ZONES):
            self.zone_to_drum[zone, drum_names.index(drum)] = 1.0

        # State of the policy step.
        num_zones = len(ZONES)
        self.actions = torch.zeros(self.num_envs, self.num_actions, device=self.device)  # last action
        self.joint_target = self.default_joint_pos.clone()  # all joints
        self.episode_step = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.common_step = 0  # policy steps since the start, for render_every
        self.terminated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.truncated = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # Events of every physics step of the last policy step, oldest first: (D, N, ...).
        self.events = {
            name: torch.zeros(decimation, self.num_envs, 2, num_zones, dtype=dtype, device=self.device)
            for name, dtype in (("hit", torch.bool), ("tip_onset", torch.bool), ("off_center", torch.bool),
                                ("tip_bad_zone", torch.bool), ("body_touch", torch.bool),
                                ("hit_speed", torch.float32), ("hit_distance", torch.float32),
                                ("hit_tangent_speed", torch.float32))
        }
        self.events["physics_step"] = torch.zeros(decimation, self.num_envs, dtype=torch.long, device=self.device)
        self.events["tip_resting"] = torch.zeros(decimation, self.num_envs, 2, dtype=torch.bool, device=self.device)
        self.events["body_resting"] = torch.zeros_like(self.events["tip_resting"])
        self.events["bad_contact"] = torch.zeros(decimation, self.num_envs, 2, device=self.device)
        # Tip centre and its velocity after each physics step, world frame (backswing, downstroke).
        self.events["tip_pos"] = torch.zeros(decimation, self.num_envs, 2, 3, device=self.device)
        self.events["tip_vel"] = torch.zeros_like(self.events["tip_pos"])
        # Sums over the physics steps of the policy step, of how close the two sticks are
        # (rewards/contact.py): squared closeness, steps within stick_distance, steps touching.
        self.stick_near = torch.zeros(self.num_envs, 3, device=self.device)
        self.all_envs = torch.arange(self.num_envs, device=self.device)
        # The sticks as the simulator has them, and the forces of every physics step of the
        # last policy step (`contact_force_history`).
        self.sticks = stick_state.StickReader(self.robot, self.scene, self.tip_ids, self.wrist_ids, self.elbow_ids, self.physics_dt,
                                              upper_ids=self.upper_arm_ids)
        self.force_history = torch.zeros(decimation, *self.sticks.forces.shape, device=self.device)
        self.joint_work = JointWork(self.robot, self.joint_ids, self.physics_dt)

        # What the policy sees. The drums in the robot frame: origin at the waist joint of
        # the environment.
        waist_joint = torch.tensor([0.0, 0.0, WAIST_JOINT_HEIGHT], device=self.device)
        drum_pos = self.detector.drum_pos[0] - self.scene.env_origins[0] - waist_joint  # (M, 3)
        self.observation = Observation(cfg.observation, self.robot, self.joint_ids, self.num_envs,
                                       drum_pos, self.detector.drum_normal, joint_limits=self.usd_joint_limits)
        # What to play: a new score for an environment at each of its resets. The
        # observation gets the next hits of each hand from it as tensors.
        self.score = Score(cfg.score, self.num_envs, drum_names, cfg.observation.future_events, self.physics_dt, self.device)
        # Which hits answered which targets of the score; `matcher` holds the events of the
        # last policy step (correct, wrong, missed).
        self.matcher = HitMatcher(cfg.matcher, self.score, self.detector.drum_of_zone, len(drum_names), self.physics_dt)
        # The settings of the two have to fit each other.
        tolerance = self.matcher.tolerance_ticks
        if self.score.tail_ticks < tolerance:
            raise ValueError("StageCfg.tail_s is shorter than HitMatcherCfg.timing_tolerance_s: "
                             "the episode would end before the last target can be answered or missed")
        if self.score.min_interval_ticks <= 2 * tolerance:
            raise ValueError("The shortest interval of the score is not longer than twice HitMatcherCfg.timing_tolerance_s: "
                             "the time windows of two targets would overlap")
        self.num_obs = self.observation.size
        self.obs = self.observation.obs  # (N, num_obs), refreshed by step and reset

        # One recording per physics step of the policy step: each writes its own row of `events`.
        state = {"detector": self.detector, "matcher": self.matcher, "score": self.score, "sticks": self.sticks, "events": self.events,
                 "joint_work": self.joint_work, "env": {"stick_near": self.stick_near}}
        self._after_physics = [StepGraph(functools.partial(self._detect, k), state, torch.device(self.device), cfg.cuda_graph)
                               for k in range(decimation)]

        self.last_actions = torch.zeros_like(self.actions)  # the action before `actions`
        hand_joints = torch.tensor([[name.startswith(side) for name in self.joint_names] for side in ("left", "right")],
                                   device=self.device)
        self.reward = Reward(cfg.reward, self.score, self.matcher, self.detector.drum_pos, self.detector.drum_normal,
                             self.detector.drum_radius, snare_angle(drum_names, drum_pos[:, :2]), hand_joints,
                             drum_names.index("snare"), self.scene.env_origins + waist_joint,
                             self.physics_dt, self.policy_dt, cymbal_side=self._cymbal_side(drum_names, drum_pos),
                             drum_names=drum_names, joint_names=self.joint_names,
                             joint_limits=torch.stack([self.joint_low, self.joint_high], dim=1))
        self.rew = self.reward.total  # (N,) reward of the last policy step, refreshed by step
        # Sums over the running episode of every environment: the reward and its terms, what
        # the reward counts, and what only the environment sees. `finished` adds up the
        # episodes that ended since the last call of `metrics`.
        zeros = torch.zeros(self.num_envs, device=self.device)
        self.episode_sums = {name: torch.zeros_like(value) for name, value in (self.reward.terms | self.reward.stats).items()}
        self.episode_sums.update({name: zeros.clone() for name in ENV_SUMS})
        self.finished = {name: torch.zeros_like(value[0]) for name, value in self.episode_sums.items()}
        self.finished_episodes = 0
        # The same, per stage of the score mix (Score.part): episodes, correct hits, wrong hits, missed targets.
        self.finished_stage = torch.zeros(4, len(self.score.stage_names), device=self.device)
        # Correct hits and targets per hand and drum, without the stages of stages.EXTRA, which
        # only weight up a part of the others (recall_hand_core).
        self.core_parts = torch.tensor([name not in stages.EXTRA for name in self.score.stage_names], device=self.device)
        self.finished_core = {name: torch.zeros_like(self.finished[name]) for name in ("hand_drum_correct", "hand_drum_targets")}

        self.reset()

    # -- stepping ------------------------------------------------------------------------------

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance one policy step.

        actions: (N, A) for `joint_names`. Returns (terminated, truncated), each (N,) bool; an
        environment with either set has already been reset when this returns. `events` holds
        what the sticks did during the step, also for the environments that were then reset.
        `obs` is the observation for the next action, after any reset.
        """
        self.last_actions.copy_(self.actions)
        self.actions.copy_(actions)
        asked = self.default_joint_pos[:, self.joint_ids] + self.action_scale * self.actions
        measured = self.robot.data.joint_pos[:, self.joint_ids]
        target = torch.clamp(asked, measured - self.max_lead, measured + self.max_lead)
        target = torch.clamp(target, self.joint_low, self.joint_high)
        self.joint_target[:, self.joint_ids] = target
        self.robot.set_joint_position_target(self.joint_target)

        self.matcher.begin()
        self.joint_work.begin()
        self.stick_near.zero_()
        for k in range(self.cfg.decimation):
            self.scene.write_data_to_sim()
            self.joint_work.read()
            self.sim.step(render=False)
            self.scene.update(self.physics_dt)
            self.sticks.read()
            self.force_history[k] = self.sticks.forces
            self._after_physics[k]()
        self.common_step += 1
        if self.sim.has_gui() and self.common_step % self.cfg.render_every == 0:
            self.sim.render()

        # The next hits of each hand, now that the matcher has seen the step: the reward and
        # the next observation use the same. Then the reward, from the state before any reset;
        # then end of episode, reset, and the next observation after the reset.
        events = self.events
        self.score.future((self.episode_step + 1) * self.cfg.decimation, self.matcher.resolved())
        self.reward.compute(stick_state.tip_position(self.robot, self.tip_ids), self.robot.data.joint_pos[:, self.waist_joint],
                            self.robot.data.joint_vel[:, self.waist_joint], self.joint_range_pos(),
                            events["tip_resting"] | events["body_resting"], self.actions, self.last_actions,
                            self.joint_work.work, self.joint_work.limited, self.stick_near, events["bad_contact"],
                            self.sticks.tip_velocity(), self.sticks.link_pos[:, 2:4],
                            {"tip_pos": events["tip_pos"], "tip_vel": events["tip_vel"], "tip_onset": events["tip_onset"].any(dim=-1)})
        sums = self.episode_sums
        for name, value in self.reward.terms.items():
            sums[name] += value
        for name, value in self.reward.stats.items():
            sums[name] += value
        sums["reward"] += self.rew
        sums["reward_task"] += self.reward.task
        sums["reward_shaping"] += self.reward.shaping
        sums["steps"] += 1.0
        sums["saturation"] += (target != asked).float().mean(dim=1)  # share of the joints whose target was cut
        for name in ("off_center", "tip_bad_zone", "body_touch"):
            sums[name] += events[name].sum(dim=(0, 2, 3))
        # Arrivals on a played zone that were too slow to count as a hit.
        sums["slow_contact"] += (events["hit"] & (events["hit_speed"] < self.cfg.matcher.min_hit_speed)).sum(dim=(0, 2, 3))
        valid = events["hit"] & (events["hit_speed"] >= self.cfg.matcher.min_hit_speed)
        normal, tangent = events["hit_speed"] * valid, events["hit_tangent_speed"] * valid
        sums["valid_hits"] += valid.sum(dim=(0, 2, 3))
        sums["hit_normal_speed"] += normal.sum(dim=(0, 2, 3))
        sums["hit_tangent_speed"] += tangent.sum(dim=(0, 2, 3))
        sums["hit_efficiency"] += (normal.square() / (normal.square() + tangent.square() + 1e-9)).sum(dim=(0, 2, 3))
        self.episode_step += 1
        # Terminated: the score is over (last hit + tail), the regular end of the task.
        # Truncated: the time limit from outside, if one is set. No failure condition yet.
        torch.ge(self.episode_step * self.cfg.decimation, self.score.end_tick, out=self.terminated)
        self.truncated[:] = False if self.max_episode_steps is None else self.episode_step >= self.max_episode_steps
        self.truncated &= ~self.terminated  # both at the same step: the score ended, terminated only
        terminated, truncated = self.terminated.clone(), self.truncated.clone()
        self.observation.update(self.actions)
        ended = (terminated | truncated).nonzero().squeeze(-1)
        if len(ended) > 0:
            for name, value in sums.items():
                self.finished[name] += value[ended].sum(dim=0)
            self.finished_episodes += len(ended)
            part = self.score.part[ended]
            mine = part >= 0  # -1: a score given by Score.set
            counts = torch.stack([torch.ones_like(sums["correct_hits"][ended]), sums["correct_hits"][ended],
                                  sums["wrong_hits"][ended], sums["missed_targets"][ended]])
            self.finished_stage.index_add_(1, part[mine], counts[:, mine])
            core = ended[~mine | self.core_parts[part.clamp(min=0)]]
            for name, value in self.finished_core.items():
                value += sums[name][core].sum(dim=0)
            self.reset(ended)  # also refreshes the observation, with the new scores
        else:
            self.observation.get(self.score.event_drum, self.score.time_to_event, self.score.event_intensity)
        return terminated, truncated

    def _detect(self, k: int):
        """What the sticks did in physics step k of the policy step, from what `sticks` read:
        the hit detector, the hit matcher, `events` and the work of the joints. Recorded as a
        CUDA graph (step_graph.py)."""
        sticks = self.sticks
        self.joint_work.add()
        gap, near = sticks.stick_gap(), self.cfg.reward.stick_distance
        self.stick_near[:, 0] += ((near - gap) / near).clamp(0.0, 1.0).square()
        self.stick_near[:, 1] += gap < near
        self.stick_near[:, 2] += gap <= 0.0
        hits = self.detector.step(sticks.contact_forces(), sticks.tip_position(), sticks.tip_velocity(), *sticks.wrist_swing(),
                                  elbow_vel=sticks.elbow_swing())
        self.matcher.step(hits.physics_step, hits.hit, hits.speed, hits.distance, hits.swing_speed, hits.angle, hits.elbow_speed)
        for name, field in EVENT_FIELDS.items():
            self.events[name][k] = getattr(hits, field)
        self.events["tip_pos"][k] = sticks.tip_position()
        self.events["tip_vel"][k] = sticks.tip_velocity()

    def reset(self, env_ids: torch.Tensor | None = None):
        """Put the given environments (all if None) back at the start pose, at rest.

        `events` and the events of `matcher` are left as they are: they still describe the
        step that ended the episode, and the next step overwrites them. What the matcher
        keeps per target reads with the score, which is new after this.
        """
        if env_ids is None:
            env_ids = self.all_envs
        position = self.default_joint_pos[env_ids]
        self.robot.write_joint_state_to_sim(position, torch.zeros_like(position), env_ids=env_ids)
        self.joint_target[env_ids] = position
        self.robot.set_joint_position_target(position, env_ids=env_ids)
        self.scene.reset(env_ids)  # motors and contact sensors
        self.detector.reset(env_ids)
        self.force_history[:, env_ids] = 0.0
        self.actions[env_ids] = 0.0
        self.last_actions[env_ids] = 0.0
        self.episode_step[env_ids] = 0
        for value in self.episode_sums.values():
            value[env_ids] = 0.0
        # Make the new pose visible in the link states (tip positions) before the next physics step.
        self.scene.write_data_to_sim()
        self.sim.forward()
        self.scene.update(0.0)
        self.observation.reset(env_ids)
        self.score.generate(env_ids)
        self.matcher.reset(env_ids)
        self.reward.reset(env_ids)
        self._observe()

    def joint_range_pos(self) -> torch.Tensor:
        """(N, A) where the joints of the action are in their range: -1 at the lower limit, +1 at the upper."""
        measured = self.robot.data.joint_pos[:, self.joint_ids]
        return (2.0 * measured - self.joint_low - self.joint_high) / (self.joint_high - self.joint_low)

    def _observe(self):
        """Refresh `obs` with the joint histories and the next hits of each hand."""
        physics_tick = self.episode_step * self.cfg.decimation  # (N,) since the reset
        self.score.future(physics_tick, self.matcher.resolved())
        self.observation.get(self.score.event_drum, self.score.time_to_event, self.score.event_intensity)

    # -- reading -------------------------------------------------------------------------------

    def hits_per_drum(self) -> torch.Tensor:
        """Hits of the last policy step by drum: (D, N, 2, M) bool. A stroke that lands on two
        zones of a drum in the same physics step is one hit here."""
        return (self.events["hit"].float() @ self.zone_to_drum) > 0

    def contact_force_history(self) -> torch.Tensor:
        """Forces of every physics step of the last policy step, oldest first:
        (D, N, stick parts, sensor colliders, 3); the next step overwrites it. Zero for
        environments reset since: read it before the reset.
        `stick_state.contact_forces` turns one step of it into zones."""
        return self.force_history

    def metrics(self, clear: bool = True) -> dict[str, float]:
        """Results of the episodes that ended since the last call that cleared them. Ratios
        are taken over all of those episodes together; nan where nothing was counted. Not
        for every step: it reads from the GPU.

        A target counts once it is answered or missed, so an episode cut by the time limit
        is judged on the targets whose time had come.
        """
        total = {name: value.tolist() for name, value in self.finished.items()}
        episodes = self.finished_episodes
        by_stage = self.finished_stage.tolist()
        core = {name: value.tolist() for name, value in self.finished_core.items()}
        if clear:
            for value in self.finished_core.values():
                value.zero_()
            for value in self.finished.values():
                value.zero_()
            self.finished_episodes = 0
            self.finished_stage.zero_()

        def ratio(a, b):
            return a / b if b > 0 else float("nan")

        correct, wrong, missed = total["correct_hits"], total["wrong_hits"], total["missed_targets"]
        targets = correct + missed
        seconds, physics_steps = total["steps"] * self.policy_dt, total["steps"] * self.cfg.decimation
        # Per episode: total = task + shaping_scale * shaping; the shaping and the terms without the scale.
        out = {"episodes": float(episodes), "reward/total": ratio(total["reward"], episodes),
               "reward/task": ratio(total["reward_task"], episodes), "reward/shaping": ratio(total["reward_shaping"], episodes),
               "shaping_scale": float(self.reward.shaping_scale)}
        out.update({f"reward/{name}": ratio(total[name], episodes) for name in self.reward.terms})  # per episode
        out.update({
            "precision": ratio(correct, correct + wrong),
            "recall": ratio(correct, targets),
            "f1": ratio(2 * correct, 2 * correct + wrong + missed),
            "full_success": ratio(total["full_success"], targets),  # right drum, time and speed
            "timing_mae_ms": 1000 * ratio(total["timing_abs"], correct),
            "timing_error_ms": 1000 * ratio(total["timing_signed"], correct),  # positive: hits late
            "speed_mae": ratio(total["speed_abs"], correct),  # [m/s]
            "speed_error": ratio(total["speed_signed"], correct),  # [m/s], negative: hits too softly
            "timing_quality": ratio(total["timing_quality"], correct),  # mean Qt of the reward, 0 to 1
            "speed_quality": ratio(total["speed_quality"], correct),  # mean Qv of the reward, 0 to 1
            "wrong_per_target": ratio(wrong, targets),
            "left_hand": ratio(total["left_hits"], correct),  # share of the correct hits
            # The waist joint: mean distance from the snare while both hands rest (weighted by
            # the reward's w), the share of the time they rest, mean speed [rad/s].
            "waist_error_deg": math.degrees(ratio(total["waist_error"], total["waist_weight"])),
            "waist_rest_share": ratio(total["waist_weight"], total["steps"]),
            "waist_speed": ratio(total["waist_speed"], total["steps"]),
            # Per correct hit: the stroke reward's Q (0 to 1), the shares of the wrist and of
            # the elbow, the speed towards the surface that the wrist, the elbow and the rest
            # (shoulders, waist) made (their sum is the hit speed) [m/s], the angle of the stick.
            "stroke_quality": ratio(total["stroke_q"], correct),
            "stroke_rotation_ratio": ratio(total["stroke_ratio"], correct),
            "stroke_elbow_ratio": ratio(total["stroke_elbow_ratio"], correct),
            "stroke_wrist_speed": ratio(total["stroke_wrist_speed"], correct),
            "stroke_elbow_speed": ratio(total["stroke_elbow_speed"], correct),
            "stroke_other_speed": ratio(total["stroke_other_speed"], correct),
            "stroke_normal_speed": ratio(total["stroke_wrist_speed"] + total["stroke_elbow_speed"] + total["stroke_other_speed"], correct),
            "stroke_angle_deg": math.degrees(ratio(total["stroke_angle"], correct)),
            "resting": ratio(total["resting_time"], 2 * total["steps"] * self.policy_dt),  # share of the time, per stick
            # r_phase (rewards/phase/schedule.py). Of the approaches that ended (the hand went
            # on to its stroke): the share inside the target sphere, and the mean distance to its
            # centre [m]. Mean of w * Q_strike over all policy steps, 0 to 1. Each phase's part
            # of r_phase, per episode.
            "approach/left": ratio(total["approach_arrived_left"], total["approach_ends_left"]),
            "approach/right": ratio(total["approach_arrived_right"], total["approach_ends_right"]),
            "approach_centre": ratio(total["approach_centre"], total["approach_ends_left"] + total["approach_ends_right"]),
            "phase/strike_left": ratio(total["strike_q_left"], total["steps"]),
            "phase/strike_right": ratio(total["strike_q_right"], total["steps"]),
            "phase/idle": ratio(total["phase_idle"], episodes),
            "phase/approach": ratio(total["phase_approach"], episodes),
            "phase/strike": ratio(total["phase_strike"], episodes),
            "phase/backswing": ratio(total["phase_backswing"], episodes),
            "phase/downstroke": ratio(total["phase_downstroke"], episodes),
            # Mean phase weight per hand and policy step (schedule.py weights).
            **{f"phase_weight/{name}": ratio(total[f"weight_{name}"], 2 * total["steps"])
               for name in ("idle", "idle_effective", "approach", "backswing", "downstroke", "strike")},
            "saturation": ratio(total["saturation"], total["steps"]),  # share of the joint targets that were cut
            "off_center": ratio(total["off_center"], episodes),  # per episode
            "tip_bad_zone": ratio(total["tip_bad_zone"], episodes),
            "body_touch": ratio(total["body_touch"], episodes),
            "slow_contact": ratio(total["slow_contact"], episodes),
            # Bad contacts that began, per episode; share of the time the sticks were within
            # RewardCfg.stick_distance of each other, and touched.
            "bad_contacts": ratio(total["bad_contacts"], episodes),
            # Over the policy steps weighted by w_idle (phase/schedule.py): the share within IdleCfg.free_radius
            # of its idle point, and the mean distance outside it [m].
            "idle/left": ratio(total["idle_inside_left"], total["idle_steps_left"]),
            "idle/right": ratio(total["idle_inside_right"], total["idle_steps_right"]),
            "idle_excess": ratio(total["idle_excess_left"] + total["idle_excess_right"], total["idle_steps_left"] + total["idle_steps_right"]),
            "stick_close": ratio(total["stick_close_time"], seconds),
            "stick_touch": ratio(total["stick_touch_time"], seconds),
            # How the strokes were made, per correct hit, over the last 0.3 s before it
            # (rewards/stroke_shape.py): peak height of the tip centre above the surface [m] and its time before the
            # hit [s], peak stick angle (up positive) [deg] and its time, mean tip speed along
            # the normal and along the surface [m/s].
            "stroke_shape/height": ratio(total["swing_height"], total["swing_hits"]),
            "stroke_shape/height_time": ratio(total["swing_height_time"], total["swing_hits"]),
            "stroke_shape/angle_deg": math.degrees(ratio(total["swing_angle"], total["swing_hits"])),
            "stroke_shape/angle_time": ratio(total["swing_angle_time"], total["swing_hits"]),
            "stroke_shape/normal_speed": ratio(total["swing_normal_speed"], total["swing_hits"]),
            "stroke_shape/tangent_speed": ratio(total["swing_tangent_speed"], total["swing_hits"]),
            # Mechanical work of the joints (state/joint_work.py): mean power of the robot [W]
            # and work per correct hit [J].
            "power/total": ratio(sum(total["joint_work"]), seconds),
            "work_per_hit": ratio(sum(total["joint_work"]), correct),
            "torque_limit": ratio(sum(total["torque_limited"]), physics_steps * self.num_actions),
            # Of every arrival fast enough to count, one physics step before it: speed of the
            # tip towards the surface and along it [m/s], and vn^2 / v^2.
            "hit_normal_speed": ratio(total["hit_normal_speed"], total["valid_hits"]),
            "hit_tangent_speed": ratio(total["hit_tangent_speed"], total["valid_hits"]),
            "hit_efficiency": ratio(total["hit_efficiency"], total["valid_hits"]),
        })
        for segment in SEGMENTS:  # mean power of one arm [W] while its hand has that ahead
            out[f"arm_power/{segment}"] = ratio(total[f"arm_work_{segment}"], total[f"arm_time_{segment}"])
        for joint, work, limited in zip(self.joint_names, total["joint_work"], total["torque_limited"]):
            out[f"power/{joint}"] = ratio(work, seconds)  # [W]
            out[f"torque_limit/{joint}"] = ratio(limited, physics_steps)  # share of the physics steps at the effort limit
        for joint, near in zip(self.joint_names, total["joint_near_limit"]):
            out[f"near_limit/{joint}"] = ratio(near, total["steps"])  # share of the policy steps beyond JointLimitCfg.ratio
        for joint, inside in zip(self.joint_names, total["comfort_inside"]):
            if joint in COMFORT_DEG:  # share of the policy steps inside its comfortable range
                out[f"comfort/{joint}"] = ratio(inside, total["steps"])
        for drum, hit, asked in zip(DRUMS, total["drum_correct"], total["drum_targets"]):
            out[f"recall/{drum}"] = ratio(hit, asked)
        # Per hand and drum: recall, and the waist angle at the correct hits, seen from the
        # snare's angle (positive: turned left) [deg], mean and spread.
        for index, (hit, asked, angle, angle_sq) in enumerate(zip(total["hand_drum_correct"], total["hand_drum_targets"],
                                                                  total["hit_waist"], total["hit_waist_sq"])):
            name = f"{('left', 'right')[index // len(DRUMS)]}_{list(DRUMS)[index % len(DRUMS)]}"
            out[f"recall_hand/{name}"] = ratio(hit, asked)
            out[f"targets_hand/{name}"] = asked
            out[f"recall_hand_core/{name}"] = ratio(core["hand_drum_correct"][index], core["hand_drum_targets"][index])
            out[f"targets_hand_core/{name}"] = core["hand_drum_targets"][index]
            mean = ratio(angle, hit)
            out[f"waist_at/{name}"] = math.degrees(mean)
            out[f"waist_spread/{name}"] = math.degrees(math.sqrt(max(ratio(angle_sq, hit) - mean * mean, 0.0))) if hit > 0 else float("nan")
            # Waist before arm on the way to the hit (rewards/waist_lead.py): mean lead, mean turn [deg], count.
            out[f"waist_lead/{name}"] = ratio(total["waist_lead"][index], total["waist_lead_hits"][index])
            out[f"waist_lead_turn/{name}"] = math.degrees(ratio(total["waist_lead_turn"][index], total["waist_lead_hits"][index]))
            out[f"waist_lead_hits/{name}"] = total["waist_lead_hits"][index]
        out["waist_lead"] = ratio(sum(total["waist_lead"]), sum(total["waist_lead_hits"]))
        # Waist speed [rad/s]: RMS over all steps and while a hand plays, and the 95th percentile
        # at rest and in play, from histograms of SPEED_BIN (the upper edge of the bin).
        out["waist_speed_rms"] = math.sqrt(ratio(total["waist_speed_sq"], total["steps"]))
        out["waist_play_rms"] = math.sqrt(ratio(total["waist_play_speed_sq"], total["waist_play_weight"]))
        for part in ("rest", "play"):
            counts = total[f"waist_{part}_hist"]
            out[f"waist_{part}_p95"] = percentile(counts, 0.95, waist.SPEED_BIN)
        # Per stage of the score mix (tasks/stages): episodes, recall, wrong hits per target.
        for name, (n, hit, bad, miss) in zip(self.score.stage_names, zip(*by_stage)):
            out[f"stage/{name}/episodes"] = n
            out[f"stage/{name}/recall"] = ratio(hit, hit + miss)
            out[f"stage/{name}/wrong_per_target"] = ratio(bad, hit + miss)
        # Backswing and downstroke (rewards/phase/backswing.py, downstroke.py), over
        # correct hits on pads. Backswing: H [m], Q_back(H), share with H in [h_low, h_high], mean
        # shortfall below h_low and excess above h_high [m], apex time before the hit [s], time
        # from the start of tracking to the apex [s], progress paid per hit (unweighted), share
        # that started within the range (nothing left to pay), start height [m]. Downstroke:
        # v_contact, v_peak [m/s], v_contact / v_peak, Q_down, v_peak time before the hit [s],
        # time from the apex to the hit [s], shares of the physics steps moving down that sped up
        # and slowed down.
        n = total["stroke_hits"]
        stroke = {"backswing/h": "back_h", "backswing/q": "back_q", "backswing/in_range": "back_in_range",
                  "backswing/below": "back_below", "backswing/above": "back_above", "backswing/apex_time": "back_apex_time",
                  "backswing/time": "back_time", "backswing/paid": "back_paid", "backswing/start_in_range": "back_start_in_range",
                  "backswing/start_h": "back_start_h", "downstroke/contact_speed": "down_contact", "downstroke/peak_speed": "down_peak",
                  "downstroke/eta": "down_eta", "downstroke/q": "down_q", "downstroke/peak_time": "down_peak_time",
                  "downstroke/time": "back_apex_time"}
        out.update({key: ratio(total[f"stroke_{name}"], n) for key, name in stroke.items()})
        out["downstroke/faster"] = ratio(total["stroke_down_faster"], total["stroke_down_moving"])
        out["downstroke/slower"] = ratio(total["stroke_down_slower"], total["stroke_down_moving"])
        out["stroke/hits"] = n
        edges = (0.0, *self.cfg.reward.phase.metric_bins, 1.0)
        for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):  # by intensity
            n = total["stroke_hits_bin"][i]
            tag = f"stroke_i{lo:.3f}-{hi:.3f}"
            out[f"{tag}/hits"] = n
            for key, name in (("h", "back_h"), ("in_range", "back_in_range"), ("back_q", "back_q"), ("eta", "down_eta"),
                              ("down_q", "down_q")):
                out[f"{tag}/{key}"] = ratio(total[f"stroke_{name}_bin"][i], n)
        return out

    def _cymbal_side(self, drum_names: list[str], drum_pos: torch.Tensor) -> torch.Tensor:
        """(M, 3): for a cymbal the unit vector in its plane from its axis towards the robot,
        level as far as the plane allows: the edge it is struck at from the side. 0 for a pad."""
        normal = self.detector.drum_normal
        toward = -drum_pos.clone()
        toward[:, 2] = 0.0
        toward = toward - (toward * normal).sum(dim=-1, keepdim=True) * normal
        toward = toward / toward.norm(dim=-1, keepdim=True)
        cymbal = torch.tensor([Path(DRUMS[name].spawn.usd_path).stem in CYMBALS for name in drum_names], device=self.device)
        return toward * cymbal[:, None]

    def close(self):
        """Release the simulation; needed before the app closes."""
        self.sim.clear_all_callbacks()
        self.sim.clear_instance()
