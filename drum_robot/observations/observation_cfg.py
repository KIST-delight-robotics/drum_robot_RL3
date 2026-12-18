"""Settings of the observation. A plain dataclass, so that the observation code and its
tests do not need the simulator."""

from dataclasses import dataclass


@dataclass
class ObservationCfg:
    # Policy steps of joint position, joint velocity and action that the policy sees, the
    # newest included. 10 frames as in GEAR-SONIC; at 100 Hz they span 0.1 s.
    history_length: int = 10

    # Events of the score (notes, and later rests) that the policy sees ahead, for each hand.
    future_events: int = 8

    # The time to an event is cut at max_time [s] and divided by time_scale [s]. The scale is
    # fixed, not the beat: the arm needs the same seconds at any tempo.
    time_scale: float = 4.0
    max_time: float = 20.0

    # Joint velocity is divided by this [rad/s]. From drum_robot_RL2.
    joint_vel_scale: float = 5.0
