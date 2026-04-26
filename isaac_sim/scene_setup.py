"""
Isaac Sim scene builder.

Spawns:
  - A table surface
  - Franka Panda arm (mounted at table edge)
  - 3 objects: red cube, blue sphere, green cylinder
  - 3 labeled bins: red bin, blue bin, green bin
  - RGB-D camera above the workspace

Run standalone:
    python main.py
"""

import numpy as np
from typing import Dict, Tuple

# Isaac Sim imports (resolved after SimulationApp is created in main.py)
from omni.isaac.core import World
from omni.isaac.core.objects import (
    DynamicCuboid,
    DynamicSphere,
    DynamicCylinder,
    FixedCuboid,
)
from omni.isaac.franka import Franka
from omni.isaac.sensor import Camera
import omni.isaac.core.utils.prims as prim_utils
from pxr import UsdGeom, Gf, UsdPhysics, Sdf
import omni.usd

from data_types import ObjectInfo, BoxInfo, SceneMetadata, Vec3


# ── World-frame layout constants (metres) ─────────────────────────────────────
TABLE_HEIGHT    = 0.75
OBJECT_RADIUS   = 0.04
OBJECT_HEIGHT   = TABLE_HEIGHT + OBJECT_RADIUS       # object centre = 0.79 m
BOX_SIZE        = (0.22, 0.22, 0.10)
BOX_HEIGHT      = TABLE_HEIGHT + BOX_SIZE[2] / 2

OBJECT_CONFIGS = [
    {"name": "red_cube",       "class": "cube",     "color": "red",
     "rgba": (0.9, 0.1, 0.1, 1.0), "pos": (0.40,  0.10, OBJECT_HEIGHT)},
    {"name": "blue_sphere",    "class": "sphere",   "color": "blue",
     "rgba": (0.1, 0.2, 0.9, 1.0), "pos": (0.45, -0.10, OBJECT_HEIGHT)},
    {"name": "green_cylinder", "class": "cylinder", "color": "green",
     "rgba": (0.1, 0.8, 0.2, 1.0), "pos": (0.35,  0.00, OBJECT_HEIGHT)},
]

BOX_CONFIGS = [
    {"id": "box_0", "label": "red",   "rgba": (0.9, 0.1, 0.1, 0.5),
     "pos": (0.65,  0.25, BOX_HEIGHT)},
    {"id": "box_1", "label": "blue",  "rgba": (0.1, 0.2, 0.9, 0.5),
     "pos": (0.65,  0.00, BOX_HEIGHT)},
    {"id": "box_2", "label": "green", "rgba": (0.1, 0.8, 0.2, 0.5),
     "pos": (0.65, -0.25, BOX_HEIGHT)},
]

FRANKA_POS   = np.array([0.00, 0.00, TABLE_HEIGHT])
CAMERA_POS   = np.array([0.45, 0.00, TABLE_HEIGHT + 0.90])
CAMERA_EULER = np.array([-90.0, 0.0, 0.0])   # looking straight down


class SortingScene:
    """Builds and manages the Isaac Sim sorting environment."""

    def __init__(self, world: World):
        self.world  = world
        self.franka: Franka = None
        self.camera: Camera = None
        self._object_prims: Dict[str, object] = {}
        self._box_prims:    Dict[str, object] = {}

    # ── Public ────────────────────────────────────────────────────────────────

    def build(self) -> SceneMetadata:
        """Populate the stage. Returns initial SceneMetadata."""
        self._add_lighting()
        self._add_table()
        self._add_franka()
        self._add_objects()
        self._add_boxes()
        self._add_camera()
        return self._initial_metadata()

    def get_object_world_pos(self, object_id: str) -> Vec3:
        """Query live physics position for an object."""
        prim = self._object_prims.get(object_id)
        if prim is None:
            return Vec3(0, 0, 0)
        pos = prim.get_world_pose()[0]
        return Vec3(float(pos[0]), float(pos[1]), float(pos[2]))

    def get_camera(self) -> Camera:
        return self.camera

    def get_franka(self) -> Franka:
        return self.franka

    def get_box_info(self, box_id: str) -> BoxInfo:
        for cfg in BOX_CONFIGS:
            if cfg["id"] == box_id:
                p = cfg["pos"]
                return BoxInfo(
                    box_id=box_id,
                    label=cfg["label"],
                    world_pos=Vec3(p[0], p[1], p[2]),
                )
        raise KeyError(f"Unknown box_id: {box_id}")

    # ── Private builders ──────────────────────────────────────────────────────

    def _add_lighting(self):
        prim_utils.create_prim(
            "/World/Lights/DomeLight",
            "DomeLight",
            attributes={"inputs:intensity": 1200.0},
        )

    def _add_table(self):
        # Use a thin top surface (5 cm) instead of a solid block.
        # This keeps the collision mesh below z=0.75 so Franka arm joints
        # never clip the table geometry during arm motion.
        TABLE_THICK = 0.05
        self.world.scene.add(
            FixedCuboid(
                prim_path="/World/Table",
                name="table",
                position=np.array([0.45, 0.00, TABLE_HEIGHT - TABLE_THICK / 2]),
                scale=np.array([1.20, 0.80, TABLE_THICK]),
                color=np.array([0.55, 0.40, 0.25]),
            )
        )

    def _add_franka(self):
        self.franka = self.world.scene.add(
            Franka(
                prim_path="/World/Franka",
                name="franka",
                position=FRANKA_POS,
            )
        )

    def _add_objects(self):
        for cfg in OBJECT_CONFIGS:
            pos = np.array(cfg["pos"])
            rgba = cfg["rgba"]
            color = np.array(rgba[:3])
            path = f"/World/Objects/{cfg['name']}"

            if cfg["class"] == "cube":
                prim = self.world.scene.add(
                    DynamicCuboid(
                        prim_path=path,
                        name=cfg["name"],
                        position=pos,
                        scale=np.array([0.08, 0.08, 0.08]),   # matches OBJECT_RADIUS so top=1.08m
                        color=color,
                    )
                )
            elif cfg["class"] == "sphere":
                prim = self.world.scene.add(
                    DynamicSphere(
                        prim_path=path,
                        name=cfg["name"],
                        position=pos,
                        radius=OBJECT_RADIUS,
                        color=color,
                    )
                )
            elif cfg["class"] == "cylinder":
                prim = self.world.scene.add(
                    DynamicCylinder(
                        prim_path=path,
                        name=cfg["name"],
                        position=pos,
                        radius=OBJECT_RADIUS,
                        height=0.08,
                        color=color,
                    )
                )

            self._object_prims[cfg["name"]] = prim

    def _add_boxes(self):
        for cfg in BOX_CONFIGS:
            pos = np.array(cfg["pos"])
            color = np.array(cfg["rgba"][:3])
            path = f"/World/Boxes/{cfg['id']}"

            # Outer walls — 4 thin fixed cuboids forming an open-top bin
            w, d, h = BOX_SIZE
            thickness = 0.012

            for name, offset, scale in [
                ("front",  (0,       d/2, 0), (w, thickness, h)),
                ("back",   (0,      -d/2, 0), (w, thickness, h)),
                ("left",  (-w/2,     0,   0), (thickness, d, h)),
                ("right",  (w/2,     0,   0), (thickness, d, h)),
                ("floor",  (0,       0,  -h/2 + thickness/2), (w, d, thickness)),
            ]:
                wall_pos = pos + np.array(offset)
                self.world.scene.add(
                    FixedCuboid(
                        prim_path=f"{path}/{name}",
                        name=f"{cfg['id']}_{name}",
                        position=wall_pos,
                        scale=np.array(scale),
                        color=color,
                    )
                )

            self._box_prims[cfg["id"]] = cfg["pos"]

    def _add_camera(self):
        try:
            self.camera = Camera(
                prim_path="/World/Camera",
                position=CAMERA_POS,
                frequency=30,
                resolution=(640, 480),
                orientation=euler_to_quat(CAMERA_EULER),
            )
            self.camera.initialize()
            try:
                self.camera.add_distance_to_image_plane_to_frame()
            except Exception as e:
                pass  # depth not available without RTX — ground-truth mode handles this
        except Exception as e:
            self.camera = None  # VisionWorker handles None camera gracefully

    def _initial_metadata(self) -> SceneMetadata:
        objects = []
        for i, cfg in enumerate(OBJECT_CONFIGS):
            p = cfg["pos"]
            objects.append(
                ObjectInfo(
                    object_id=cfg["name"],
                    class_label=cfg["class"],
                    color=cfg["color"],
                    confidence=1.0,
                    world_pos=Vec3(p[0], p[1], p[2]),
                    prim_path=f"/World/Objects/{cfg['name']}",
                )
            )

        boxes = []
        for cfg in BOX_CONFIGS:
            p = cfg["pos"]
            boxes.append(
                BoxInfo(
                    box_id=cfg["id"],
                    label=cfg["label"],
                    world_pos=Vec3(p[0], p[1], p[2]),
                )
            )

        return SceneMetadata(objects=objects, boxes=boxes)


# ── Utility ───────────────────────────────────────────────────────────────────

def euler_to_quat(euler_deg: np.ndarray) -> np.ndarray:
    """ZYX Euler degrees → WXYZ quaternion (Isaac Sim convention)."""
    from scipy.spatial.transform import Rotation
    r = Rotation.from_euler("xyz", euler_deg, degrees=True)
    xyzw = r.as_quat()
    return np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]])  # WXYZ
