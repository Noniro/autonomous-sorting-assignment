from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class Vec3:
    x: float
    y: float
    z: float

    def as_tuple(self) -> Tuple[float, float, float]:
        return (self.x, self.y, self.z)

    def nudge(self, dx=0.0, dy=0.0, dz=0.0) -> "Vec3":
        return Vec3(self.x + dx, self.y + dy, self.z + dz)


@dataclass
class ObjectInfo:
    object_id: str
    class_label: str          # "cube" | "sphere" | "cylinder"
    color: str                # "red" | "blue" | "green"
    confidence: float
    world_pos: Vec3
    prim_path: str = ""       # Isaac Sim prim path (sim only)


@dataclass
class BoxInfo:
    box_id: str               # "box_0" | "box_1" | "box_2"
    label: str                # "red" | "blue" | "green"
    world_pos: Vec3
    opening_size: Tuple[float, float] = (0.20, 0.20)  # metres


@dataclass
class SceneMetadata:
    objects: List[ObjectInfo] = field(default_factory=list)
    boxes:   List[BoxInfo]    = field(default_factory=list)


@dataclass
class SortAction:
    object_id: str
    target_box_id: str


@dataclass
class ActionPlan:
    actions: List[SortAction] = field(default_factory=list)
