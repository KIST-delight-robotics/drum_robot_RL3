"""Isaac Lab actuator configs, one per motor type: control gains, limits and their sources.

Nothing here depends on the robot or its joint names: `joint_names_expr` is left
unset and `robot_cfg.py` assigns motors to joints.

All motors are implicit actuators (PD control solved inside PhysX). The effort limit
is the peak torque. Continuous torque limits, thermal behaviour, torque-speed curves
and communication delay are not modelled.

Units: stiffness N m/rad, damping N m s/rad, effort N m, velocity rad/s, armature kg m^2.
"""

from isaaclab.actuators import ImplicitActuatorCfg

# CubeMars AK10-9 V2.0 KV60, 48 V supply.
# https://www.cubemars.com/product/ak10-9-v2-0-kv60-robotic-actuator.html
#   peak torque 48 N m, rated torque 18 N m, maximum joint speed 26 rad/s,
#   rated speed 228 rpm, no-load speed 320 rpm, reduction ratio 9:1,
#   rated current 10.6 A, peak current 29.8 A, rotor inertia 1002 g cm^2
AK10_9 = ImplicitActuatorCfg(
    stiffness=80.0,  # MIT-mode Kp set on the real robot
    damping=4.0,  # MIT-mode Kd set on the real robot
    effort_limit_sim=48.0,  # peak torque
    velocity_limit_sim=26.0,  # maximum joint speed (not the no-load speed, 33.5 rad/s)
    # Rotor inertia reflected to the output shaft. Assumes the published value is
    # measured on the input (motor) side of the gearbox; the manufacturer does not say.
    armature=1002e-7 * 9**2,
)

# CubeMars AK70-10 V2.0 KV100, 48 V supply. The version is read from the product label.
# https://www.cubemars.com/es/product/ak70-10-kv100-robotic-actuator.html
#   peak torque 24.8 N m, rated torque 8.3 N m,
#   rated speed 310 rpm, no-load speed 480 rpm, reduction ratio 10:1,
#   rated current 7.2 A, peak current 23.2 A, rotor inertia 753.4788 g cm^2
AK70_10 = ImplicitActuatorCfg(
    stiffness=80.0,  # MIT-mode Kp set on the real robot
    damping=4.0,  # MIT-mode Kd set on the real robot
    effort_limit_sim=24.8,  # peak torque
    velocity_limit_sim=50.2655,  # no-load speed, 480 rpm; no maximum joint speed is published
    # Rotor inertia reflected to the output shaft, under the same assumption as above.
    armature=753.4788e-7 * 10**2,
)

# Wrist motor (Maxon).
# TODO: verify against the manufacturer's datasheet once it arrives (requested, not in yet).
# Until then the model name, the gear ratio (35), the gain conversion below and the limits
# are unverified values carried over from drum_robot_RL2.
MAXON_GPX22HP = ImplicitActuatorCfg(
    stiffness=1.4,  # controller kp (40) x gear ratio (35) / 1000
    damping=0.14,  # controller kd (4) x gear ratio (35) / 1000
    effort_limit_sim=2.5,
    velocity_limit_sim=30.0,
    armature=1.1e-3,
)
