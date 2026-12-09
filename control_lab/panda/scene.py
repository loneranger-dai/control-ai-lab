"""Assemble a workcell around the pinned Menagerie Panda."""
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

ASSET = Path(__file__).resolve().parents[2] / "assets/menagerie/franka_emika_panda/panda.xml"
TABLE_Z = 0.20
HALF_CUBE = 0.018
CUBE_START = (0.51, 0.15, TABLE_Z + HALF_CUBE)
TARGET = (0.51, -0.16, TABLE_Z + HALF_CUBE)
TARGET_HALF_WIDTH = 0.05
GRASP_ROTATION = np.diag([1.0, -1.0, -1.0])
DEPTH_CAMERA = "rgbd_overview"
# Local centers and radii, in metres. Sites are visible only to the controller.
ARM_ENVELOPES = (
    ("base", "link0", (-.029, 0, .057), .145),
    ("shoulder", "link2", (0, -.06, .025), .115),
    ("upper_arm", "link3", (.044, .025, -.038), .105),
    ("elbow", "link4", (-.039, .04, .025), .095),
    ("forearm_proximal", "link5", (0, .025, -.210), .085),
    ("forearm_middle", "link5", (0, .08, -.120), .075),
    ("forearm_distal", "link5", (0, .069, -.005), .080),
    ("wrist", "link6", (.051, .007, .006), .083),
    ("wrist_flange", "link7", (.01, .01, .079), .075),
    ("palm", "hand", (0, 0, .024), .067),
    ("palm_left", "hand", (0, -.069, .020), .069),
    ("palm_right", "hand", (0, .069, .020), .069),
    ("left_pad", "left_finger", (0, .012, .032), .033),
    ("right_pad", "right_finger", (0, .012, .032), .033),
    ("tcp", "hand", (0, 0, .1034), .035),
)


@dataclass(frozen=True)
class Obstacle:
    center: tuple[float, float, float] = (0.82, 0.32, 0.36)
    radius: float = 0.035

    def __post_init__(self):
        if (len(self.center) != 3 or not all(isfinite(v) and abs(v) <= 2 for v in self.center)
                or not isfinite(self.radius) or not 0.005 <= self.radius <= 0.20):
            raise ValueError("障碍球坐标须在 ±2 m 内，半径须为 0.005 至 0.20 m")


BLOCKING_OBSTACLE = Obstacle((0.51, -0.06, 0.338))


@dataclass(frozen=True)
class MovingObstacle:
    start: tuple[float, float, float] = (0.76, 0.0, 0.42)
    end: tuple[float, float, float] = (0.43, 0.0, 0.42)
    speed: float = 0.09
    radius: float = 0.035

    def __post_init__(self):
        Obstacle(self.start, self.radius)
        Obstacle(self.end, self.radius)
        if self.distance < 0.01 or not isfinite(self.speed) or not 0.001 <= self.speed <= 0.4:
            raise ValueError("球体往复路径须至少 0.01 m，速度须为 0.001–0.4 m/s")

    @property
    def distance(self):
        return float(np.linalg.norm(np.subtract(self.end, self.start)))

    @property
    def leg_s(self):
        return self.distance / self.speed

    def sample(self, time_s):
        phase = (time_s / self.leg_s) % 2
        direction = np.subtract(self.end, self.start)
        fraction = phase if phase < 1 else 2 - phase
        return self.start + fraction * direction, direction / self.leg_s * (1 if phase < 1 else -1)


def _xyz(values):
    return " ".join(map(str, values))


@dataclass
class Scene:
    model: mujoco.MjModel
    data: mujoco.MjData
    qpos: np.ndarray
    dofs: np.ndarray
    actuators: np.ndarray
    fingers: frozenset
    tcp: int
    cube: int
    obstacle: Obstacle | MovingObstacle | None
    obstacle_mocap: int | None


@lru_cache(maxsize=1)
def _asset_source():
    return ASSET.read_bytes()


def build_scene(obstacle=None, *, torque_mode=False, augment_world=None, native_motor_limits=None) -> Scene:
    root = ET.fromstring(_asset_source())
    root.find("compiler").set("meshdir", (ASSET.parent / "assets").as_posix())
    root.find("option").set("timestep", "0.002")
    home = root.find("./keyframe/key[@name='home']")
    home_qpos = np.fromstring(home.attrib["qpos"], sep=" ")
    home_ctrl = np.fromstring(home.attrib["ctrl"], sep=" ")
    if torque_mode:
        for name in (f"actuator{i}" for i in range(1, 8)):
            actuator = root.find(f"./actuator/general[@name='{name}']")
            actuator.attrib.update(gaintype="fixed", gainprm="1", biastype="none", ctrllimited="false")
        home_ctrl[:7] = 0
    if native_motor_limits is not None:
        for index, limit in enumerate(native_motor_limits, 1):
            actuator = root.find(f"./actuator/general[@name='actuator{index}']")
            actuator.tag = "motor"
            actuator.attrib.clear()
            ctrl_range = f"{-limit:g} {limit:g}"
            actuator.attrib.update(name=f"actuator{index}", joint=f"joint{index}", gear="1",
                                   ctrllimited="true", ctrlrange=ctrl_range,
                                   forcelimited="true", forcerange=ctrl_range)
        home_ctrl[:7] = 0
    root.remove(root.find("keyframe"))
    world = root.find("worldbody")
    camera_pos = np.array([1.04, -0.46, 1.34])
    view = np.array([.50, 0, .45]) - camera_pos
    view /= np.linalg.norm(view)
    camera_right = np.cross(view, [0, 0, 1])
    camera_right /= np.linalg.norm(camera_right)
    camera_up = np.cross(camera_right, view)
    ET.SubElement(world, "camera", name=DEPTH_CAMERA, pos=_xyz(camera_pos),
                  xyaxes=_xyz(np.r_[camera_right, camera_up]), fovy="42")
    arm = world.find(".//body[@name='link1']")
    for body in arm.iter("body"):
        body.set("gravcomp", "1" if native_motor_limits is None else "0")
    hand = arm.find(".//body[@name='hand']")
    ET.SubElement(hand, "site", name="tcp", pos="0 0 0.1034", size="0.007",
                  rgba="1 .75 .12 1")
    for name, body_name, offset, radius in ARM_ENVELOPES[:-1]:
        body = world.find(f".//body[@name='{body_name}']")
        ET.SubElement(body, "site", name=f"cbf_{name}", pos=_xyz(offset),
                      size=str(radius), rgba="0 0 0 0", group="5")
    ET.SubElement(world, "geom", name="table", type="box", pos="0.56 0 0.17",
                  size="0.24 0.35 0.03", rgba=".28 .32 .37 1")
    ET.SubElement(world, "geom", name="floor", type="plane", pos="0 0 -0.031",
                  size="2 2 .02", rgba=".18 .19 .21 1")
    ET.SubElement(world, "site", name="target", type="box",
                  pos=_xyz((*TARGET[:2], TABLE_Z + 0.001)),
                  size=f"{TARGET_HALF_WIDTH} {TARGET_HALF_WIDTH} .001",
                  rgba=".2 .85 .55 .75")
    block = ET.SubElement(world, "body", name="cube", pos=_xyz(CUBE_START))
    ET.SubElement(block, "freejoint", name="cube_free")
    ET.SubElement(block, "geom", name="cube_geom", type="box", size=_xyz([HALF_CUBE]*3),
                  mass=".045", rgba=".25 .60 .95 1", friction="1.4 .02 .002", condim="4")
    if obstacle:
        body, center = world, obstacle.center if isinstance(obstacle, Obstacle) else obstacle.start
        if isinstance(obstacle, MovingObstacle):
            body = ET.SubElement(world, "body", name="moving_obstacle", mocap="true", pos=_xyz(center))
            center = (0, 0, 0)
        ET.SubElement(body, "geom", name="obstacle", type="sphere", pos=_xyz(center),
                      size=str(obstacle.radius), rgba=".87 .24 .27 1")
    if augment_world is not None:
        augment_world(world)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    joints = [model.joint(f"joint{i}") for i in range(1, 8)]
    qpos = np.array([joint.qposadr[0] for joint in joints])
    dofs = np.array([joint.dofadr[0] for joint in joints])
    actuators = np.array([model.actuator(f"actuator{i}").id for i in range(1, 8)])
    finger_joints = [model.joint(f"finger_joint{i}") for i in (1, 2)]
    data.qpos[qpos] = home_qpos[:7]
    data.qpos[[joint.qposadr[0] for joint in finger_joints]] = home_qpos[7:]
    data.ctrl[actuators] = home_ctrl[:7]
    data.ctrl[model.actuator("actuator8").id] = home_ctrl[7]
    mujoco.mj_forward(model, data)
    return Scene(model, data, qpos, dofs, actuators,
                 frozenset(model.body(name).id for name in ("left_finger", "right_finger")),
                 model.site("tcp").id, model.body("cube").id, obstacle,
                 int(model.body("moving_obstacle").mocapid[0]) if isinstance(obstacle, MovingObstacle) else None)
