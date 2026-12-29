"""Conventions of the real robot side, as drum_robot_RL2 exported them and its robot code uses.

Values from drum_robot_RL2 drum_robot/tasks/drumrobot/specs.py (RobotSpec). Isaac-free.
"""

# Motor id of each joint (RL2 RobotSpec.joint_name_to_ik_result_idx).
MOTOR_ID = {
    "waist_joint": 0,
    "right_shoulder_1": 1,
    "left_shoulder_1": 2,
    "right_shoulder_2": 3,
    "right_elbow": 4,
    "left_shoulder_2": 5,
    "left_elbow": 6,
    "right_wrist": 7,
    "left_wrist": 8,
}

# Robot joint angle = USD joint angle x this (RL2 RobotSpec.joint_usd_dir). The robot code turns
# robot joint angles into motor angles with its own zeros and directions.
JOINT_USD_DIR = {
    "waist_joint": +1,
    "left_shoulder_1": -1,
    "left_shoulder_2": +1,
    "left_elbow": +1,
    "right_shoulder_1": -1,
    "right_shoulder_2": -1,
    "right_elbow": -1,
    "left_wrist": -1,
    "right_wrist": +1,
}

# Tick of the robot's control server [s]: the policy runs every policy_tick_stride ticks
# (RL2: 3 ticks, 15 ms).
SERVER_TICK_S = 0.005

# Instrument id of each drum (RL2 Instruments: ids 1 to 8 in this order).
DRUM_ID = {"snare": 1, "floor": 2, "mid": 3, "high": 4, "hihat": 5, "ride": 6, "crash_r": 7, "crash_l": 8}
