"""
ReasoningBridge — LLM-powered sorting logic + error-recovery state machine.

The LLM (Qwen2.5-7B-Instruct via LM Studio / Ollama) receives scene metadata
and returns a JSON action plan.  The state machine wraps every robot API call
and dispatches recovery actions on failure.
"""

import json
import logging
import time
from dataclasses import asdict
from enum import Enum, auto
from typing import Callable, List, Optional

import requests

from response_codes import ResponseCode
from data_types import (
    ActionPlan, BoxInfo, ObjectInfo, SceneMetadata,
    SortAction, Vec3,
)

log = logging.getLogger("ReasoningBridge")

# ── LLM endpoint (LM Studio / Ollama OpenAI-compatible API) ───────────────────
LLM_URL     = "http://localhost:1234/v1/chat/completions"
LLM_MODEL   = "qwen2.5-7b-instruct"
LLM_TIMEOUT = 30   # seconds

# ── Retry limits per error code ────────────────────────────────────────────────
MAX_RETRIES = {
    ResponseCode.IK_UNREACHABLE: 3,
    ResponseCode.COLLISION:      2,
    ResponseCode.OBJECT_SLIPPED: 2,
    ResponseCode.MISSING_OBJ:    1,
    ResponseCode.DOES_NOT_FIT:   0,
    ResponseCode.OBJECT_FELL:    2,
}

IK_NUDGE_OFFSETS = [
    ( 0.02,  0.00,  0.00),
    (-0.02,  0.00,  0.00),
    ( 0.00,  0.02,  0.00),
    ( 0.00, -0.02,  0.00),
    ( 0.00,  0.00,  0.02),
]


class SortState(Enum):
    IDLE           = auto()
    PERCEIVE       = auto()
    PLAN           = auto()
    GOTO_PREGRASP  = auto()
    GOTO_GRASP     = auto()
    GRASP          = auto()
    RETREAT        = auto()
    GOTO_BOX       = auto()
    PLACE          = auto()
    RETURN_HOME    = auto()
    RECOVER        = auto()
    FAILED         = auto()
    DONE           = auto()


# Distance from Franka EE flange to the contact/grasp point (downward orientation).
# Physical finger length ≈ 0.107 m; extra 5 cm accounts for RMPFlow equilibrium offset.
GZ = 0.16   # metres


class ReasoningBridge:
    """
    Orchestrates the full sort cycle using the RobotController API.

    Parameters
    ----------
    robot       : RobotController instance
    log_callback: optional UI log function
    use_llm     : if False, falls back to rule-based color matching
                  (useful when LM Studio is not running)
    """

    def __init__(self, robot, log_callback: Optional[Callable] = None,
                 use_llm: bool = True):
        self.robot        = robot
        self._log         = log_callback or (lambda msg: log.info(msg))
        self.use_llm      = use_llm
        self.state        = SortState.IDLE
        self._chat_history: List[dict] = []

    # ── Public ─────────────────────────────────────────────────────────────────

    def run_sort_cycle(self, metadata: SceneMetadata) -> bool:
        """
        Execute a full sorting cycle for all objects in `metadata`.

        Returns True if all objects were placed, False if unrecoverable failures
        prevented completion.
        """
        self._set_state(SortState.PERCEIVE)
        self._log(f"[BRAIN] Scene: {len(metadata.objects)} objects, "
                  f"{len(metadata.boxes)} boxes")

        self._set_state(SortState.PLAN)
        plan = self._build_action_plan(metadata)
        self._log(f"[BRAIN] Plan: {[(a.object_id, a.target_box_id) for a in plan.actions]}")

        all_success = True
        for action in plan.actions:
            obj  = self._find_object(metadata, action.object_id)
            box  = self._find_box(metadata, action.target_box_id)

            if obj is None or box is None:
                self._log(f"[BRAIN] Skipping {action.object_id} — not found in scene")
                continue

            success = self._execute_sort_action(obj, box)
            if not success:
                all_success = False

        self._set_state(SortState.DONE if all_success else SortState.FAILED)
        self._log(f"[BRAIN] Sort cycle complete — {'SUCCESS' if all_success else 'PARTIAL FAILURE'}")
        return all_success

    # ── Planning ────────────────────────────────────────────────────────────────

    def _build_action_plan(self, metadata: SceneMetadata) -> ActionPlan:
        if self.use_llm:
            try:
                return self._llm_plan(metadata)
            except Exception as e:
                self._log(f"[BRAIN] LLM failed ({e}), falling back to rule-based plan")

        return self._rule_based_plan(metadata)

    def _llm_plan(self, metadata: SceneMetadata) -> ActionPlan:
        """Ask the LLM to produce a JSON action plan."""
        scene_json = json.dumps({
            "objects": [
                {"id": o.object_id, "class": o.class_label, "color": o.color}
                for o in metadata.objects
            ],
            "boxes": [
                {"id": b.box_id, "label": b.label}
                for b in metadata.boxes
            ],
        }, indent=2)

        prompt = (
            "You are a robotic sorting assistant.\n"
            "Given the detected objects and available boxes below, return ONLY a JSON "
            "action plan — an ordered list of {object_id, target_box_id} pairs.\n"
            "Assign each object to the box whose label matches the object's color.\n\n"
            f"Scene:\n{scene_json}\n\n"
            "Respond with ONLY valid JSON, no explanation:\n"
            '{"actions": [{"object_id": "...", "target_box_id": "..."}, ...]}'
        )

        messages = [{"role": "user", "content": prompt}]
        response = requests.post(
            LLM_URL,
            json={"model": LLM_MODEL, "messages": messages,
                  "temperature": 0.0, "max_tokens": 256},
            timeout=LLM_TIMEOUT,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]

        parsed = json.loads(content)
        actions = [SortAction(**a) for a in parsed["actions"]]
        self._log(f"[BRAIN] LLM plan: {[(a.object_id, a.target_box_id) for a in actions]}")
        return ActionPlan(actions=actions)

    def _rule_based_plan(self, metadata: SceneMetadata) -> ActionPlan:
        """Fallback: match object color to box label directly."""
        color_to_box = {b.label: b.box_id for b in metadata.boxes}
        actions = []
        for obj in metadata.objects:
            box_id = color_to_box.get(obj.color)
            if box_id:
                actions.append(SortAction(object_id=obj.object_id,
                                          target_box_id=box_id))
            else:
                self._log(f"[BRAIN] No matching box for {obj.object_id} (color={obj.color})")
        return ActionPlan(actions=actions)

    # ── Execution with state machine ───────────────────────────────────────────

    def _execute_sort_action(self, obj: ObjectInfo, box: BoxInfo) -> bool:
        """
        Full pick-place for one object. Returns True on success.
        Handles all error codes with retry logic.
        """
        self._log(f"\n[BRAIN] -- Sorting {obj.object_id} ({obj.color} {obj.class_label}) "
                  f"-> {box.box_id} ({box.label}) --")

        # ── Step 1: go to pre-grasp hover ─────────────────────────────────────
        pos = obj.world_pos
        nudge_idx = 0

        self._set_state(SortState.GOTO_PREGRASP)
        for attempt in range(MAX_RETRIES[ResponseCode.IK_UNREACHABLE] + 1):
            # EE hover above object — includes gripper finger length offset (GZ)
            code = self.robot.goto_pose(pos.x, pos.y, pos.z + GZ + 0.18)

            if code == ResponseCode.AT_TARGET:
                break
            elif code == ResponseCode.IK_UNREACHABLE:
                if nudge_idx >= len(IK_NUDGE_OFFSETS):
                    self._log(f"[BRAIN] {obj.object_id}: pre-grasp IK exhausted — skipping")
                    return False
                dx, dy, dz = IK_NUDGE_OFFSETS[nudge_idx]
                nudge_idx += 1
                pos = pos.nudge(dx, dy, dz)
                self._log(f"[BRAIN] IK_UNREACHABLE → nudge #{nudge_idx}: "
                          f"({pos.x:.3f},{pos.y:.3f},{pos.z:.3f})")
                self._set_state(SortState.RECOVER)
            elif code == ResponseCode.COLLISION:
                self._log(f"[BRAIN] COLLISION on pre-grasp — replanning via waypoint")
                self._set_state(SortState.RECOVER)
                wp = self.robot.goto_pose(pos.x, pos.y, pos.z + GZ + 0.32)
                if wp.is_success():
                    break   # reached the high waypoint — proceed to descent
                self._log(f"[BRAIN] Waypoint also failed — skipping {obj.object_id}")
                return False
        else:
            return False

        # ── Step 2: descend — disable object/pedestal collision first so
        #    RMPFlow's 4 cm safety margin doesn't block the approach ────────────
        self._set_state(SortState.GOTO_GRASP)
        self.robot.prepare_for_grasp(obj.object_id)   # kinematic + collision off
        code = self.robot.goto_pose(pos.x, pos.y, pos.z + GZ)
        if not code.is_success():
            self._log(f"[BRAIN] Descent failed ({code}) — skipping {obj.object_id}")
            return False

        # ── Step 3: grasp ──────────────────────────────────────────────────────
        self._set_state(SortState.GRASP)
        # (held object already registered in prepare_for_grasp)

        for attempt in range(MAX_RETRIES[ResponseCode.OBJECT_SLIPPED] + 1):
            code = self.robot.execute_grasp()

            if code == ResponseCode.GRASP_SUCCESS:
                break
            elif code == ResponseCode.MISSING_OBJ:
                self._log(f"[BRAIN] MISSING_OBJ — re-scanning scene")
                self._set_state(SortState.RECOVER)
                live_pos = self.robot.scene.get_object_world_pos(obj.object_id)
                if live_pos.z < 0.5:
                    self._log(f"[BRAIN] {obj.object_id} fell off table — skipping")
                    return False
                obj = ObjectInfo(**{**obj.__dict__, "world_pos": live_pos})
                self.robot.goto_pose(live_pos.x, live_pos.y, live_pos.z + GZ)
            elif code == ResponseCode.OBJECT_SLIPPED:
                self._log(f"[BRAIN] OBJECT_SLIPPED (attempt {attempt+1}) — re-grasping")
                self._set_state(SortState.RECOVER)
                self.robot.open_gripper()
                self.robot.prepare_for_grasp(obj.object_id)   # re-disable collision
                self.robot.goto_pose(pos.x, pos.y, pos.z + GZ + 0.05)
                self.robot.goto_pose(pos.x, pos.y, pos.z + GZ)
        else:
            self._log(f"[BRAIN] Grasp failed after retries — skipping {obj.object_id}")
            return False

        # ── Step 4: retreat ────────────────────────────────────────────────────
        self._set_state(SortState.RETREAT)
        self.robot.goto_pose(pos.x, pos.y, pos.z + GZ + 0.22)

        # ── Step 5: transit to box ─────────────────────────────────────────────
        self._set_state(SortState.GOTO_BOX)
        bp = box.world_pos
        # Place EE above box opening; GZ offset puts fingers at release height
        code = self.robot.goto_pose(bp.x, bp.y, bp.z + GZ + 0.12)
        if not code.is_success():
            self._log(f"[BRAIN] Transit to box failed ({code})")
            return False

        # ── Step 6: place ──────────────────────────────────────────────────────
        self._set_state(SortState.PLACE)

        for attempt in range(MAX_RETRIES[ResponseCode.OBJECT_FELL] + 1):
            code = self.robot.place_in_box(box)

            if code == ResponseCode.PLACE_SUCCESS:
                self._log(f"[BRAIN] {obj.object_id} placed in {box.box_id}")
                break
            elif code == ResponseCode.DOES_NOT_FIT:
                self._log(f"[BRAIN] DOES_NOT_FIT — cannot recover, skipping")
                return False
            elif code == ResponseCode.OBJECT_FELL:
                self._log(f"[BRAIN] OBJECT_FELL (attempt {attempt+1}) — recovering")
                self._set_state(SortState.RECOVER)
                dropped_pos = self.robot.scene.get_object_world_pos(obj.object_id)
                self._log(f"[BRAIN] Object found at {dropped_pos} — re-grasping")
                self.robot.prepare_for_grasp(obj.object_id)   # re-disable collision
                self.robot.goto_pose(dropped_pos.x, dropped_pos.y, dropped_pos.z + GZ + 0.18)
                self.robot.goto_pose(dropped_pos.x, dropped_pos.y, dropped_pos.z + GZ)
                g = self.robot.execute_grasp()
                if not g.is_success():
                    self._log(f"[BRAIN] Re-grasp failed — skipping {obj.object_id}")
                    return False
                self.robot.goto_pose(dropped_pos.x, dropped_pos.y, dropped_pos.z + GZ + 0.22)
                self.robot.goto_pose(bp.x, bp.y, bp.z + GZ + 0.12)
        else:
            self._log(f"[BRAIN] Placement failed after retries — skipping {obj.object_id}")
            return False

        # ── Step 7: return home ────────────────────────────────────────────────
        self._set_state(SortState.RETURN_HOME)
        self.robot.go_home()
        return True

    # ── Helpers ─────────────────────────────────────────────────────────────────

    def _set_state(self, state: SortState):
        self.state = state
        self._log(f"[STATE] → {state.name}")

    @staticmethod
    def _find_object(metadata: SceneMetadata, object_id: str) -> Optional[ObjectInfo]:
        return next((o for o in metadata.objects if o.object_id == object_id), None)

    @staticmethod
    def _find_box(metadata: SceneMetadata, box_id: str) -> Optional[BoxInfo]:
        return next((b for b in metadata.boxes if b.box_id == box_id), None)
