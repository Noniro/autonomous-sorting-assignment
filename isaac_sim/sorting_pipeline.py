"""
SortingPipeline — top-level orchestration of the Perceive → Reason → Act loop.

Wires together:
  VisionWorker  (perception)
  ReasoningBridge (reasoning + state machine)
  RobotController (execution)

Two run modes:
  run_success_demo()  — clean sort of all 3 objects (for success video)
  run_failure_demo()  — injects OBJECT_FELL mid-task to showcase recovery
"""

import logging
import time
from typing import Optional

from response_codes import ResponseCode

log = logging.getLogger("SortingPipeline")


class SortingPipeline:
    """
    Parameters
    ----------
    vision  : VisionWorker
    brain   : ReasoningBridge
    robot   : RobotController
    world   : Isaac Sim World (for manual physics stepping if needed)
    """

    def __init__(self, vision, brain, robot, world,
                 log_callback=None):
        self.vision = vision
        self.brain  = brain
        self.robot  = robot
        self.world  = world
        self._log   = log_callback or (lambda msg: log.info(msg))

    # ── Public entry points ────────────────────────────────────────────────────

    def run_success_demo(self):
        """Clean run — all 3 objects sorted successfully."""
        self._log("\n" + "="*60)
        self._log("  AUTONOMOUS SORTING — SUCCESS DEMO")
        self._log("="*60 + "\n")

        metadata = self._perceive_scene()
        success  = self.brain.run_sort_cycle(metadata)

        self._log("\n" + "="*60)
        self._log(f"  RESULT: {'ALL OBJECTS SORTED' if success else 'PARTIAL SUCCESS'}")
        self._log("="*60 + "\n")

    def run_failure_demo(self):
        """
        Injects OBJECT_FELL on the first place_in_box call to demonstrate
        the full error-recovery path:
          → OBJECT_FELL detected
          → Robot locates dropped object via re-perception
          → Re-grasps and re-places successfully
        """
        self._log("\n" + "="*60)
        self._log("  AUTONOMOUS SORTING — FAILURE RECOVERY DEMO")
        self._log("  (OBJECT_FELL injected on first placement)")
        self._log("="*60 + "\n")

        # Inject the failure — only fires once (consumed on use)
        self.robot.inject_next_failure("place_in_box", ResponseCode.OBJECT_FELL)

        metadata = self._perceive_scene()
        success  = self.brain.run_sort_cycle(metadata)

        self._log("\n" + "="*60)
        self._log(f"  RESULT: {'RECOVERED & COMPLETED' if success else 'FAILED'}")
        self._log("="*60 + "\n")

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _perceive_scene(self):
        self._log("[PIPELINE] Perceiving scene...")
        metadata = self.vision.perceive()
        self._log(f"[PIPELINE] Found {len(metadata.objects)} objects, "
                  f"{len(metadata.boxes)} boxes")
        return metadata
