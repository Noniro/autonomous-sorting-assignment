"""
VisionWorker — perception layer for the Isaac Sim sorting system.

Two modes:
  SIM_GROUND_TRUTH = True   Uses Isaac Sim physics state directly.
                            Reliable for development / CI / demo recording.
  SIM_GROUND_TRUTH = False  Captures camera frame → LLaVA-7B inference.
                            Full VLM pipeline (requires Ollama on localhost:11434).

The output is always a SceneMetadata object regardless of mode.
"""

import base64
import io
import json
import logging
from typing import List, Optional

import numpy as np

log = logging.getLogger("VisionWorker")

# Set to False to use real VLM inference (requires Ollama + LLaVA)
SIM_GROUND_TRUTH = True

# LLaVA-7B via Ollama (OpenAI-compatible vision endpoint)
VLA_API_URL  = "http://localhost:11434/api/chat"
VLA_MODEL    = "llava:7b"
VLA_TIMEOUT  = 20  # seconds

# Colour thresholds in HSV for rule-based colour classification (fallback)
COLOR_RANGES = {
    "red":   [(0, 100, 100), (10, 255, 255)],
    "blue":  [(100, 100, 100), (130, 255, 255)],
    "green": [(40, 100, 100), (80, 255, 255)],
}


class VisionWorker:
    """
    Processes camera frames and returns structured scene metadata.

    Parameters
    ----------
    scene        : SortingScene — provides ground-truth positions (GT mode)
    camera       : Isaac Sim Camera — provides RGB-D frames (VLM mode)
    log_callback : optional UI log function
    """

    def __init__(self, scene=None, camera=None,
                 log_callback=None):
        self.scene   = scene
        self.camera  = camera
        self._log    = log_callback or (lambda msg: log.info(msg))

    # ── Public ──────────────────────────────────────────────────────────────────

    def perceive(self) -> "SceneMetadata":
        """
        Return current SceneMetadata.
        Uses ground-truth or VLM depending on SIM_GROUND_TRUTH flag.
        """
        from data_types import SceneMetadata

        if SIM_GROUND_TRUTH:
            return self._ground_truth_perception()
        else:
            return self._vlm_perception()

    # ── Ground-truth mode ────────────────────────────────────────────────────

    def _ground_truth_perception(self) -> "SceneMetadata":
        """
        Reads object positions directly from Isaac Sim physics.
        Confidence = 1.0 by definition (no inference noise).
        """
        from data_types import ObjectInfo, BoxInfo, SceneMetadata, Vec3
        from scene_setup import OBJECT_CONFIGS, BOX_CONFIGS

        self._log("[VISION] Ground-truth perception")
        objects = []
        for cfg in OBJECT_CONFIGS:
            live_pos = self.scene.get_object_world_pos(cfg["name"])
            objects.append(ObjectInfo(
                object_id=cfg["name"],
                class_label=cfg["class"],
                color=cfg["color"],
                confidence=1.0,
                world_pos=live_pos,
                prim_path=f"/World/Objects/{cfg['name']}",
            ))

        boxes = []
        for cfg in BOX_CONFIGS:
            p = cfg["pos"]
            boxes.append(BoxInfo(
                box_id=cfg["id"],
                label=cfg["label"],
                world_pos=Vec3(p[0], p[1], p[2]),
            ))

        self._log(f"[VISION] Detected {len(objects)} objects: "
                  f"{[(o.object_id, o.color) for o in objects]}")
        return SceneMetadata(objects=objects, boxes=boxes)

    # ── VLM mode ─────────────────────────────────────────────────────────────

    def _vlm_perception(self) -> "SceneMetadata":
        """
        1. Capture RGB + depth frame from Isaac Sim camera.
        2. Run OpenVLA-7B for object detection and class/color labelling.
        3. Use depth map to back-project 2D detections to 3D world coords.
        """
        import requests
        from data_types import ObjectInfo, BoxInfo, SceneMetadata, Vec3
        from scene_setup import BOX_CONFIGS

        self._log("[VISION] VLM perception — capturing frame...")
        rgb_frame   = self._capture_rgb()
        depth_frame = self._capture_depth()

        if rgb_frame is None:
            self._log("[VISION] Camera not ready — falling back to ground truth")
            return self._ground_truth_perception()

        # Encode frame as base64 JPEG for VLA API
        img_b64 = self._frame_to_b64(rgb_frame)

        prompt = (
            "You are a robot perception system. Analyze this workspace image. "
            "List every visible object with its shape, color, and approximate "
            "pixel center. Output ONLY valid JSON, no explanation:\n"
            '{"objects": [{"class": "cube|sphere|cylinder", "color": "red|blue|green", '
            '"u": <int>, "v": <int>, "confidence": <float>}]}'
        )

        try:
            resp = requests.post(
                VLA_API_URL,
                json={
                    "model": VLA_MODEL,
                    "messages": [{
                        "role": "user",
                        "content": [
                            {"type": "image_url",
                             "image_url": f"data:image/jpeg;base64,{img_b64}"},
                            {"type": "text", "text": prompt},
                        ],
                    }],
                    "stream": False,
                },
                timeout=VLA_TIMEOUT,
            )
            resp.raise_for_status()
            content = resp.json()["message"]["content"]
            detections = json.loads(content).get("objects", [])
        except Exception as e:
            self._log(f"[VISION] VLA API error: {e} — falling back to ground truth")
            return self._ground_truth_perception()

        objects = []
        for i, det in enumerate(detections):
            u, v = det.get("u", 320), det.get("v", 240)
            world_pos = self._back_project(u, v, depth_frame)
            objects.append(ObjectInfo(
                object_id=f"{det['color']}_{det['class']}",
                class_label=det["class"],
                color=det["color"],
                confidence=det.get("confidence", 0.85),
                world_pos=world_pos,
            ))

        boxes = []
        for cfg in BOX_CONFIGS:
            p = cfg["pos"]
            boxes.append(BoxInfo(
                box_id=cfg["id"],
                label=cfg["label"],
                world_pos=Vec3(p[0], p[1], p[2]),
            ))

        self._log(f"[VISION] VLM detected {len(objects)} objects")
        return SceneMetadata(objects=objects, boxes=boxes)

    # ── Camera helpers ────────────────────────────────────────────────────────

    def _capture_rgb(self) -> Optional[np.ndarray]:
        if self.camera is None:
            return None
        try:
            rgba = self.camera.get_rgba()
            return rgba[:, :, :3].astype(np.uint8) if rgba is not None else None
        except Exception:
            return None

    def _capture_depth(self) -> Optional[np.ndarray]:
        if self.camera is None:
            return None
        try:
            depth = self.camera.get_distance_to_image_plane()
            return depth
        except Exception:
            return None

    def _back_project(self, u: int, v: int,
                      depth: Optional[np.ndarray]) -> "Vec3":
        """
        Convert pixel (u, v) + depth to world-frame Vec3.
        Assumes known intrinsics for Isaac Sim camera (640×480, 60° FOV).
        """
        from data_types import Vec3

        fx = fy = 554.26  # pixels  (640px, 60° FOV)
        cx, cy = 320.0, 240.0

        z = 0.05  # default if depth unavailable
        if depth is not None and 0 <= v < depth.shape[0] and 0 <= u < depth.shape[1]:
            z = float(depth[v, u])

        # Camera is mounted looking straight down at height TABLE_HEIGHT + 0.90
        cam_z = 0.75 + 0.90  # table + camera offset
        z_world = cam_z - z

        x = (u - cx) * z / fx + 0.45  # camera X offset
        y = (v - cy) * z / fy

        return Vec3(x=x, y=y, z=z_world)

    @staticmethod
    def _frame_to_b64(frame: np.ndarray) -> str:
        import cv2
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return base64.b64encode(buf.tobytes()).decode("utf-8")
