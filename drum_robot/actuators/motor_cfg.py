"""Isaac Lab actuator configs, one per motor type: control gains, limits and their sources.

Nothing here depends on the robot or its joint names: `joint_names_expr` is left
unset and `robot_cfg.py` assigns motors to joints.

The waist motor is an implicit actuator (PD control solved inside PhysX). The arm and
wrist motors are explicit DC motor models: Isaac Lab computes the PD torque and cuts it
at a linear torque-speed curve (saturation_effort at zero speed, zero at velocity_limit)
and at the effort limit; the wrist also at its gearhead's power limit (dc_motor.py). The
limits use datasheet values only. Continuous torque limits,
thermal behaviour, driver current limits and communication delay are not modelled.

Units: stiffness N m/rad, damping N m s/rad, effort N m, velocity rad/s, armature kg m^2.
"""

import math

from isaaclab.actuators import DCMotorCfg, ImplicitActuatorCfg

from drum_robot.actuators.dc_motor import PowerLimitedDCMotorCfg

# CubeMars AK10-9 V2.0 KV60, 48 V supply.
# https://www.cubemars.com/product/ak10-9-v2-0-kv60-robotic-actuator.html
#   peak torque 48 N m, rated torque 18 N m, maximum joint speed 26 rad/s,
#   rated speed 228 rpm, no-load speed 320 rpm, reduction ratio 9:1,
#   rated current 10.6 A, peak current 29.8 A, rotor inertia 1002 g cm^2
AK10_9 = ImplicitActuatorCfg(
    # Provisional, chosen in simulation. The waist turns about 0.98 kg m^2, 120 times its
    # rotor inertia, and MIT mode accepts a Kd of at most 5, so it cannot be damped well:
    # (40, 5) overshoots 25 % and settles in 1.3 s; RL2's (80, 4) overshot 48 % and took 1.8 s.
    stiffness=40.0,
    damping=5.0,  # upper limit of MIT mode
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
AK70_10 = DCMotorCfg(
    # drum_robot_RL2 values, kept: with the inertia the shoulders and elbows turn they give
    # 6.5-11 Hz at a damping ratio of 1.0-1.7.
    stiffness=80.0,
    damping=4.0,
    effort_limit=24.8,  # peak torque
    effort_limit_sim=24.8,
    # Torque-speed curve: peak torque at zero speed, zero torque at the no-load speed.
    # It gives 8.8 N m at the rated 310 rpm (datasheet: 8.3 N m rated).
    saturation_effort=24.8,
    velocity_limit=50.2655,  # no-load speed, 480 rpm; no maximum joint speed is published
    velocity_limit_sim=50.2655,
    # Rotor inertia reflected to the output shaft, under the same assumption as above.
    armature=753.4788e-7 * 10**2,
)

# Maxon wrist drive: DCX22L GB KL 48 V motor + GPX22HP gearhead + ENX16 EASY 1024IMP encoder.
# Source: Maxon_wrist_motor.pdf, p.6-9 (manufacturer datasheet).
#   motor at 48 V (p.6): no-load speed 10100 rpm, stall torque 294 mN m, stall current 6.5 A
#   gearhead (p.8): reduction 4554/130 (about 35.03:1), maximum efficiency 75 %,
#   output torque 3.0 N m momentary and 2.4 N m intermittent,
#   input speed 10000 rpm intermittent and 8000 rpm continuous,
#   power through it 40 W intermittent and 30 W continuous
#   mass inertia: motor 8.85, gearhead 1.31, encoder 0.05 g cm^2
#   encoder 1024 pulses per turn
# TODO: the gains are provisional and chosen in simulation. Verify how the real controller
# converts its kp and kd, so that the same gains in N m/rad can be set on the real robot.
# drum_robot_RL2 used 1.4 and 0.14 (controller kp 40 and kd 4, x gear ratio 35 / 1000).
MAXON_GEAR_RATIO = 4554 / 130
MAXON_GPX22HP = PowerLimitedDCMotorCfg(
    # 10 Hz at a damping ratio of 1 for the 2.7e-3 kg m^2 the wrist turns (link + armature).
    # Settles in 0.09 s and sags 0.5 degrees under the stick's weight; RL2's values took
    # 0.32 s and sagged 3.8 degrees. Steps above 0.23 rad reach the torque limit.
    stiffness=10.6,
    damping=0.34,
    # Intermittent ratings of the gearhead, not the momentary 3.0 N m: strokes repeat.
    effort_limit=2.4,
    effort_limit_sim=2.4,
    power_limit=40.0,  # [W]
    # Motor torque-speed curve at the output shaft: stall torque x reduction x maximum
    # efficiency = 7.72 N m at zero speed, zero at the no-load speed (30.2 rad/s); the
    # maximum efficiency makes it an upper bound. Together: 2.4 N m up to 16.7 rad/s, then
    # 40 W up to 23.5 rad/s, then the curve.
    saturation_effort=0.294 * MAXON_GEAR_RATIO * 0.75,
    velocity_limit=10100 * 2 * math.pi / 60 / MAXON_GEAR_RATIO,
    # Intermittent input speed limit of the gearhead at the output shaft: 29.9 rad/s.
    velocity_limit_sim=10000 * 2 * math.pi / 60 / MAXON_GEAR_RATIO,
    # Motor, gearhead and encoder inertia reflected to the output shaft: 1.25e-3 kg m^2.
    # Assumes all three are given at the motor shaft. 1 g cm^2 = 1e-7 kg m^2.
    armature=(8.85 + 1.31 + 0.05) * 1e-7 * MAXON_GEAR_RATIO**2,
)
