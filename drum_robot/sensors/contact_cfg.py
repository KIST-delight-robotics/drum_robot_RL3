"""Contact sensors between the sticks and the drums.

Four sensors, one per stick part: the tip link (last 20 mm of the stick) and the wrist
link (rest of the stick and the wrist itself), left and right. Each reports the force it
receives from every drum collider separately; `drum_robot.state.stick_state` sums them
into the zones listed in ZONES.

The sensors are refreshed every physics step and keep the latest step only. An
environment that takes several physics steps per control step must raise
`history_length` to that number, or it will miss impacts that end between two readings.
"""

from isaaclab.sensors import ContactSensorCfg

from drum_robot.instruments.drum_cfg import DRUM_ZONES

LINK_PRIM_PATH = "{ENV_REGEX_NS}/Robot/drumrobot_RL_urdf"

# Stick parts, in the order of the sensors below.
STICK_PARTS = ["left_tip", "left_body", "right_tip", "right_body"]

# Zones a stick can touch: (drum, zone).
ZONES = [(drum, zone) for drum, zones in DRUM_ZONES.items() for zone in zones]

# One sensor column per collider (a column cannot cover several prims), and the zone each
# column belongs to.
FILTER_PRIM_PATHS = []
ZONE_OF_FILTER = []
for drum, zones in DRUM_ZONES.items():
    for zone, colliders in zones.items():
        for collider in colliders:
            FILTER_PRIM_PATHS.append(f"{{ENV_REGEX_NS}}/{drum}/collisions/{collider}")
            ZONE_OF_FILTER.append(ZONES.index((drum, zone)))

LEFT_TIP_CONTACT = ContactSensorCfg(
    prim_path=f"{LINK_PRIM_PATH}/left_stick_tip",
    filter_prim_paths_expr=FILTER_PRIM_PATHS,
    update_period=0.0,  # every physics step
    history_length=1,
)
LEFT_BODY_CONTACT = LEFT_TIP_CONTACT.replace(prim_path=f"{LINK_PRIM_PATH}/left_wrist")
RIGHT_TIP_CONTACT = LEFT_TIP_CONTACT.replace(prim_path=f"{LINK_PRIM_PATH}/right_stick_tip")
RIGHT_BODY_CONTACT = LEFT_TIP_CONTACT.replace(prim_path=f"{LINK_PRIM_PATH}/right_wrist")
