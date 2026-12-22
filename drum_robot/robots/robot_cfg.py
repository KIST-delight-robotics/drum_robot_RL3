"""Drum robot articulation: USD asset, physics properties and initial state.

Physics properties and the initial state are carried over from drum_robot_RL2
(env/scene.py). Motor parameters live in drum_robot/actuators/motor_cfg.py; this
file only assigns a motor to each joint.
"""

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

from drum_robot.actuators.motor_cfg import AK10_9, AK70_10, MAXON_GPX22HP

ROBOT_USD_PATH = str(Path(__file__).resolve().parents[2] / "assets" / "robot" / "usd" / "drum_robot.usd")

# The base is fixed to the world. The robot is placed so that the origin of the
# IK / real-robot coordinates (shoulder pitch axis height) is WAIST_JOINT_HEIGHT
# above the ground; the USD origin (waist link) is WAIST_JOINT_TO_LINK above that.
WAIST_JOINT_HEIGHT = 1.0
WAIST_JOINT_TO_LINK = 0.0755

# Three changes were made to the USD file taken from drum_robot_RL2:
# - The joints have the limits of the real robot (the file allowed +-180 deg everywhere, so
#   an arm could also reach a point with the elbow bent the other way). From
#   drum_robot_RL2 specs.joint_limit, which is in real-robot angles; a USD angle is that
#   angle times -1 for the shoulder_1 joints, right_shoulder_2, right_elbow and left_wrist.
#   Checked with drum_robot_RL2's IK: its poses, converted this way, put the stick tips
#   within 6 mm of the real robot's hit points. USD angles [deg]:
#       waist_joint       -90 ..  90
#       left_shoulder_1  -180 .. -30      right_shoulder_1  -150 ..   0
#       left_shoulder_2   -60 ..  90      right_shoulder_2   -90 ..  60
#       left_elbow          0 .. 140      right_elbow       -140 ..   0
#       left_wrist       -100 ..  90      right_wrist        -90 .. 100
#   Directions from the start pose (upper arm down, forearm forward), seen in the simulator:
#       shoulder_1 (yaw)    + turns the arm to the robot's right, - to its left (both arms)
#       shoulder_2 (pitch)  upper arm forward: left +, right -; backward: left -, right +
# - The last 20 mm of each stick is its own link (left_stick_tip, right_stick_tip), fixed
#   to the wrist link, so that a contact sensor can tell the tip from the rest of the
#   stick. The link origin is the centre of the rounded end. 20 mm and the tip mass of
#   2.5 g are estimates; the mass was taken out of the wrist link, so the mass, centre of
#   mass and inertia of wrist + tip equal the original wrist link. No joint was added to
#   the 11 movable ones.
# - The waist collides as ten boxes (waist/*_collider prims) and its mesh collider is off.
#   The mesh collider, the convex hull of a mesh of 190,000 points, did not stop the sticks:
#   they stayed inside the waist for seconds (scripts/checks/check_self_collision.py). The
#   boxes follow the two plates of the waist and close the space between them, where the
#   shoulder motors sit; sizes read from the mesh, steps of up to 5 mm along the outline.
# - The sticks have a contact material (/World/physics_materials/stick, bound to the
#   stick_collider and tip_collider prims): friction 1.0, restitution 0.
# The friction is high on purpose: the drums combine friction with "min" and restitution
# with "max", so the values written on each drum are the ones that apply.
# Narrower than the USD file, written into the simulation by DrumEnv [deg]. The wrists may not
# bend the stick down from the line of the forearm: it stays at least 10 deg above it (user,
# 2026-12-16: the sticks bent down too far; the policy then hit with the wrist 28 to 56 deg
# down). Down is + for the left wrist and - for the right (checked in the simulator). With
# this, the pads are reached from above with the stick at 10 to 30 deg to the head, and the
# cymbals from the side at their edge; from above, the hi-hat, the ride and the left crash are
# not (static reach, scripts in docs/robot_physics.md, 2026-12-16). The elbows stop 10 deg
# short of straight (0 deg), so that an arm is never locked out.
JOINT_LIMITS_DEG = {"left_wrist": (-100.0, -10.0), "right_wrist": (10.0, 100.0),
                    "left_elbow": (10.0, 140.0), "right_elbow": (-140.0, -10.0)}

DRUM_ROBOT_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=ROBOT_USD_PATH,
        activate_contact_sensors=True,  # lets the contact sensors read the links
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            # With the RL2 counts (4, 1) a stick rebounds at about half the restitution set
            # on the drum; with (16, 4) it follows it (scripts/checks/check_drums.py).
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=4,
        ),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=10.0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, WAIST_JOINT_HEIGHT + WAIST_JOINT_TO_LINK),
        # Start pose of the robot: facing forward, upper arms hanging straight down, elbows
        # bent 90 deg (forearms level, pointing forward), wrists bent 90 deg (sticks pointing
        # up). Angles worked out from the URDF, not checked in the simulator.
        joint_pos={
            "waist_joint": 0.0,
            "head": 0.0,
            "head_2": 0.0,
            "left_shoulder_1": -1.5708,
            "left_shoulder_2": 0.0,
            "left_elbow": 1.5708,
            "left_wrist": -1.5708,
            "right_shoulder_1": -1.5708,
            "right_shoulder_2": 0.0,
            "right_elbow": -1.5708,
            "right_wrist": 1.5708,
        },
    ),
    # Which motor drives which joint. Every joint is listed: a joint left out would
    # silently keep the position drive that the URDF importer wrote into the USD file.
    actuators={
        "waist": AK10_9.replace(joint_names_expr=["waist_joint"]),
        "arm": AK70_10.replace(
            joint_names_expr=[
                "left_shoulder_1",
                "left_shoulder_2",
                "left_elbow",
                "right_shoulder_1",
                "right_shoulder_2",
                "right_elbow",
            ]
        ),
        "wrist": MAXON_GPX22HP.replace(joint_names_expr=["left_wrist", "right_wrist"]),
        # The real head joints are driven by Dynamixel motors, which are not modelled yet.
        # TODO: define the Dynamixel motor in motor_cfg.py and assign it here.
        # Until then the head is not controlled, as in drum_robot_RL2: a PD position drive
        # holds it at its initial pose. The values below are not motor parameters. They are
        # the drive values the URDF importer wrote into the USD file, which RL2 relied on
        # implicitly, written out here so that the head does not depend on the USD drive.
        "head": ImplicitActuatorCfg(
            joint_names_expr=["head", "head_2"],
            stiffness={"head": 967.023, "head_2": 138.546},
            damping={"head": 0.386809, "head_2": 0.0554183},
            armature=0.0,
        ),
    },
)
