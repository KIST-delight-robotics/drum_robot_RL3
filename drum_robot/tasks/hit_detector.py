"""Hit detection: what each stick did to each drum zone during one physics step.

It reports facts only and knows nothing about a score or a reward: whether a hit was
wanted, on time or strong enough is for the task to decide. Call `step` once per physics
step; an environment that acts every several physics steps has to keep the results of
each of them, or it loses hits and their timing.

Terms, per stick and zone:
    tip_onset      the tip started to touch the zone
    hit            the tip came down on the drum, which it was not touching, on a zone that is
                   played (a pad's center inside CENTER_LIMIT, any zone of a cymbal). A stick
                   that bounces hits again; one that slides to another zone of the drum does not.

The speed of a hit is that of the tip towards the surface, along its normal; on a cymbal's
edge, which is struck from the side as well as from above, it is the speed into the edge:
towards the surface and towards the cymbal's axis, the parts that point inwards.
    off_center     as a hit, but on a pad's center outside CENTER_LIMIT
    tip_bad_zone   the tip started to touch a pad's rim or shell, sliding onto it included
    body_touch     the rest of the stick, or the wrist, started to touch the zone
"""

from dataclasses import dataclass

import torch

import isaaclab.utils.math as math_utils

from drum_robot.instruments.drum_cfg import DRUMS, PLAYING_RADIUS
from drum_robot.sensors.contact_cfg import STICK_PARTS, ZONES

# ESTIMATE, provisional: a hit on a pad counts if it lands within this fraction of the
# head radius from the centre.
CENTER_LIMIT = 0.8
# A stick part that stays on the drums longer than this is resting on them [s]. From
# drum_robot_RL2; longer than the contact of a stroke, which lasts a few ms.
REST_TIME = 0.02
# A force above this is a contact [N]. From drum_robot_RL2. It only keeps numerical noise
# out; it is not a threshold on how hard a hit is.
CONTACT_EPS = 0.001

STICKS = ["left", "right"]
PAD_ZONE_NAMES = ("center", "rim", "shell")


# Zones where the body of a stick is a bad contact: a pad's rim and shell, a cymbal's bow
# (with the bell of the hi-hat and the crashes, one zone with it). Not on a cymbal's edge or
# the ride's bell, which are struck with the shoulder of the stick, nor on a pad's head.
BODY_BAD_ZONES = ("rim", "shell", "bow")

@dataclass
class StickHits:
    """Result of one physics step. N environments, 2 sticks (left, right), Z zones (ZONES)."""

    physics_step: torch.Tensor  # (N,) long     physics steps since the reset, this one included
    tip_onset: torch.Tensor  # (N, 2, Z) bool
    hit: torch.Tensor  # (N, 2, Z) bool
    off_center: torch.Tensor  # (N, 2, Z) bool
    tip_bad_zone: torch.Tensor  # (N, 2, Z) bool
    body_touch: torch.Tensor  # (N, 2, Z) bool
    # For every zone of tip_onset, else 0:
    speed: torch.Tensor  # (N, 2, Z) float   tip speed towards the drum surface one step earlier [m/s]
    distance: torch.Tensor  # (N, 2, Z) float   tip distance from the drum axis / playing radius
    swing_speed: torch.Tensor  # (N, 2, Z) float   the part of `speed` that the wrist joint made [m/s]
    elbow_speed: torch.Tensor  # (N, 2, Z) float   the part of `speed` that the elbow joint made [m/s]
    angle: torch.Tensor  # (N, 2, Z) float   angle of the stick to the surface, same step as `speed` [rad]
    tangent_speed: torch.Tensor  # (N, 2, Z) float   tip speed along the surface, same step as `speed` [m/s]
    # Contact force at this step [N].
    tip_force: torch.Tensor  # (N, 2, Z) float
    body_force: torch.Tensor  # (N, 2, Z) float
    # Time the part has been on the drums without a break, whichever zones it touched [s].
    tip_contact_time: torch.Tensor  # (N, 2) float
    body_contact_time: torch.Tensor  # (N, 2) float
    tip_resting: torch.Tensor  # (N, 2) bool     tip_contact_time > REST_TIME
    # Bad contacts of each stick that begin at this step, 0 to 2: its body comes onto a zone
    # of BODY_BAD_ZONES, its tip onto the drums on a zone that is not played. The body counts
    # once for as long as it stays on such zones, the tip once for as long as it stays on the drums.
    bad_contact: torch.Tensor  # (N, 2) float
    body_resting: torch.Tensor  # (N, 2) bool
    hit_count: torch.Tensor  # (N, 2, Z) long    hits since the reset


class HitDetector:
    def __init__(self, env_origins: torch.Tensor, dt: float):
        """env_origins: (N, 3) origin of every environment. dt: physics step [s]."""
        device = env_origins.device
        num_envs, num_zones = env_origins.shape[0], len(ZONES)
        self.dt = dt

        # Drum frames: centre of the playing surface and its normal.
        names = list(DRUMS)
        position = torch.tensor([DRUMS[name].init_state.pos for name in names], device=device)
        rotation = torch.tensor([DRUMS[name].init_state.rot for name in names], device=device)
        up = torch.tensor([0.0, 0.0, 1.0], device=device).expand(len(names), 3)
        self.drum_pos = env_origins[:, None, :] + position  # (N, M, 3)
        self.drum_normal = math_utils.quat_apply(rotation, up)  # (M, 3)
        self.drum_radius = torch.tensor([PLAYING_RADIUS[name] for name in names], device=device)  # (M,)

        self.drum_of_zone = torch.tensor([names.index(drum) for drum, _ in ZONES], device=device)
        self.is_center = torch.tensor([zone == "center" for _, zone in ZONES], device=device)
        self.is_edge = torch.tensor([zone == "edge" for _, zone in ZONES], device=device)
        # Zones that are played: a pad's center, every zone of a cymbal.
        self.played = torch.tensor([zone not in PAD_ZONE_NAMES or zone == "center" for _, zone in ZONES], device=device)
        self.body_bad = torch.tensor([zone in BODY_BAD_ZONES for _, zone in ZONES], device=device)
        self.tip_parts = torch.tensor([STICK_PARTS.index(f"{stick}_tip") for stick in STICKS], device=device)
        self.body_parts = torch.tensor([STICK_PARTS.index(f"{stick}_body") for stick in STICKS], device=device)

        # State kept from the previous physics step.
        self.tip_touched = torch.zeros(num_envs, 2, num_zones, dtype=torch.bool, device=device)
        self.body_touched = torch.zeros_like(self.tip_touched)
        self.tip_on_drum = torch.zeros(num_envs, 2, len(names), dtype=torch.bool, device=device)
        self.tip_vel = torch.zeros(num_envs, 2, 3, device=device)
        self.swing_vel = torch.zeros(num_envs, 2, 3, device=device)
        self.elbow_vel = torch.zeros(num_envs, 2, 3, device=device)
        self.stick_dir = torch.zeros(num_envs, 2, 3, device=device)
        self.fresh = torch.ones(num_envs, dtype=torch.bool, device=device)  # no previous step yet
        self.tip_contact_time = torch.zeros(num_envs, 2, device=device)
        self.body_contact_time = torch.zeros(num_envs, 2, device=device)
        self.body_on_bad = torch.zeros(num_envs, 2, dtype=torch.bool, device=device)
        self.physics_step = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.hit_count = torch.zeros(num_envs, 2, num_zones, dtype=torch.long, device=device)

    def reset(self, env_ids: torch.Tensor):
        """Forget the past of the given environments."""
        self.tip_touched[env_ids] = False
        self.body_touched[env_ids] = False
        self.tip_on_drum[env_ids] = False
        self.fresh[env_ids] = True
        self.tip_contact_time[env_ids] = 0.0
        self.body_contact_time[env_ids] = 0.0
        self.body_on_bad[env_ids] = False
        self.physics_step[env_ids] = 0
        self.hit_count[env_ids] = 0

    def step(self, forces: torch.Tensor, tip_pos: torch.Tensor, tip_vel: torch.Tensor, swing_vel: torch.Tensor,
             stick_dir: torch.Tensor, elbow_vel: torch.Tensor | None = None) -> StickHits:
        """Process one physics step.

        forces: (N, 4, Z, 3) `stick_state.contact_forces`. tip_pos, tip_vel: (N, 2, 3)
        `stick_state.tip_position`, `stick_state.tip_velocity`. swing_vel, stick_dir:
        (N, 2, 3) `stick_state.wrist_swing`. elbow_vel: (N, 2, 3) `stick_state.elbow_swing`;
        None: the elbow adds nothing.
        """
        force = forces.norm(dim=-1)
        tip_force, body_force = force[:, self.tip_parts], force[:, self.body_parts]
        tip_touch, body_touch = tip_force > CONTACT_EPS, body_force > CONTACT_EPS
        tip_onset = tip_touch & ~self.tip_touched
        body_onset = body_touch & ~self.body_touched
        # A stroke needs the tip to arrive on the drum: moving to another zone of a drum it
        # is already on is not one.
        arrived = ~self.tip_on_drum[:, :, self.drum_of_zone]  # (N, 2, Z)
        tip_on_drum = torch.zeros_like(self.tip_on_drum, dtype=torch.int32)
        tip_on_drum = tip_on_drum.index_add_(2, self.drum_of_zone, tip_touch.int()) > 0  # (N, 2, M)

        # Where the tip is on each drum, and how fast it came down on it. The velocity is the
        # one before this step: at the step of the contact it has already been turned back.
        normal = self.drum_normal
        offset = tip_pos[:, :, None, :] - self.drum_pos[:, None, :, :]  # (N, 2, M, 3)
        height = (offset * normal).sum(dim=-1, keepdim=True)
        distance = (offset - height * normal).norm(dim=-1) / self.drum_radius  # (N, 2, M)
        before = torch.where(self.fresh[:, None, None], tip_vel, self.tip_vel)
        fresh = self.fresh[:, None, None]
        swing_before = torch.where(fresh, swing_vel, self.swing_vel)
        # Into the surface (-normal) and, for an edge, towards the axis (-outward), each
        # counted where it points inwards: the direction the tip came in along.
        inward_n = -normal.expand_as(offset)  # (N, 2, M, 3)
        outward = offset - height * normal
        outward = outward / outward.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        down = (before[:, :, None, :] * inward_n).sum(dim=-1)  # (N, 2, M)
        across = -(before[:, :, None, :] * outward).sum(dim=-1)
        edge_dir = down.clamp(min=0.0)[..., None] * inward_n + across.clamp(min=0.0)[..., None] * -outward
        edge_dir = torch.where(edge_dir.norm(dim=-1, keepdim=True) > 1e-9, edge_dir, inward_n)
        edge_dir = edge_dir / edge_dir.norm(dim=-1, keepdim=True)
        edge = self.is_edge[None, None, :, None]  # (1, 1, Z, 1)
        into = torch.where(edge, edge_dir[:, :, self.drum_of_zone], inward_n[:, :, self.drum_of_zone])  # (N, 2, Z, 3)
        speed = (before[:, :, None, :] * into).sum(dim=-1)  # (N, 2, Z)
        tangent_speed = (before.square().sum(dim=-1)[:, :, None] - speed.square()).clamp(min=0.0).sqrt()
        distance = distance[:, :, self.drum_of_zone]
        # How the stick moved at that same step before the contact: the part of the speed
        # that the wrist joint made, and its angle to the surface (0 along it, pi/2 upright).
        swing_speed = (swing_before[:, :, None, :] * into).sum(dim=-1)
        elbow_vel = torch.zeros_like(swing_vel) if elbow_vel is None else elbow_vel
        elbow_speed = (torch.where(fresh, elbow_vel, self.elbow_vel)[:, :, None, :] * into).sum(dim=-1)
        sine = (torch.where(fresh, stick_dir, self.stick_dir)[:, :, None, :] * normal).sum(dim=-1).abs()
        angle = torch.asin(sine.clamp(max=1.0))[:, :, self.drum_of_zone]

        outside = self.is_center & (distance > CENTER_LIMIT)
        hit = tip_onset & arrived & self.played & ~outside
        off_center = tip_onset & arrived & outside
        tip_bad_zone = tip_onset & ~self.played

        body_on_bad = (body_touch & self.body_bad).any(dim=-1)
        bad_contact = ((body_on_bad & ~self.body_on_bad).float()
                       + ((tip_touch & ~self.played).any(dim=-1) & (self.tip_contact_time == 0)).float())
        self.body_on_bad.copy_(body_on_bad)

        # Time on the drums, kept running when the part slides from one zone to another.
        # The state is written into the tensors it is in (copy_), never put in new ones: the
        # environment records this step as a CUDA graph, which keeps reading the old ones.
        self.tip_contact_time.copy_(torch.where(tip_touch.any(dim=-1), self.tip_contact_time + self.dt, 0.0))
        self.body_contact_time.copy_(torch.where(body_touch.any(dim=-1), self.body_contact_time + self.dt, 0.0))

        self.tip_touched.copy_(tip_touch)
        self.body_touched.copy_(body_touch)
        self.tip_on_drum.copy_(tip_on_drum)
        self.tip_vel.copy_(tip_vel)
        self.swing_vel.copy_(swing_vel)
        self.elbow_vel.copy_(elbow_vel)
        self.stick_dir.copy_(stick_dir)
        self.fresh[:] = False
        self.physics_step += 1
        self.hit_count += hit

        return StickHits(
            physics_step=self.physics_step.clone(),
            tip_onset=tip_onset,
            hit=hit,
            off_center=off_center,
            tip_bad_zone=tip_bad_zone,
            body_touch=body_onset,
            speed=speed * tip_onset,
            distance=distance * tip_onset,
            swing_speed=swing_speed * tip_onset,
            elbow_speed=elbow_speed * tip_onset,
            angle=angle * tip_onset,
            tangent_speed=tangent_speed * tip_onset,
            tip_force=tip_force,
            body_force=body_force,
            tip_contact_time=self.tip_contact_time.clone(),
            body_contact_time=self.body_contact_time.clone(),
            tip_resting=self.tip_contact_time > REST_TIME,
            bad_contact=bad_contact,
            body_resting=self.body_contact_time > REST_TIME,
            hit_count=self.hit_count.clone(),
        )
