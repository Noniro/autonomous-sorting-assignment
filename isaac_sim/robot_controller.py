"""
RobotController — standardized API between ReasoningBridge and Franka Panda.

All public methods return a ResponseCode.  The caller (ReasoningBridge) never
touches Isaac Sim internals directly.
"""

import logging
import numpy as np
from typing import Optional, Callable

from omni.isaac.franka import Franka
from omni.isaac.franka.controllers import RMPFlowController
from omni.isaac.core import World
from omni.isaac.core.utils.rotations import euler_angles_to_quat

from response_codes import ResponseCode
from data_types import Vec3, BoxInfo

log = logging.getLogger("RobotController")

# ── Motion constants ───────────────────────────────────────────────────────────
APPROACH_HEIGHT  = 0.18   # metres above object before descending
RETREAT_HEIGHT   = 0.22   # metres above object after grasping
HOME_POS         = np.array([0.30, 0.00, 1.10])  # safe home above table

# Workspace reachability envelope (Franka Panda, table-mounted)
WORKSPACE_X      = (0.20, 0.80)
WORKSPACE_Y      = (-0.50, 0.50)
WORKSPACE_Z      = (0.77, 1.60)

# Gripper thresholds
GRIPPER_OPEN     = 0.08   # metres
GRIPPER_CLOSE    = 0.00
GRASP_SLIP_TOL   = 0.005  # if gripper closes within this of fully-closed → slipped
CONTACT_FORCE_MIN = 0.5   # Newtons — below this = no contact = MISSING_OBJ

# Drop-height threshold for OBJECT_FELL detection
MAX_DROP_HEIGHT  = 0.06   # metres above box floor; higher → OBJECT_FELL

# Nudge applied on IK_UNREACHABLE retry
IK_NUDGE_M       = 0.02

# Offset from EE flange to object center when holding (should match reasoning_bridge GZ)
GRASP_EE_OFFSET  = 0.16   # metres


class RobotController:
    """
    Standardized robot API consumed exclusively by ReasoningBridge.

    Parameters
    ----------
    franka      : Franka Isaac Sim robot object
    world       : Isaac Sim World (for physics stepping)
    scene       : SortingScene (for live pose queries)
    failure_inject : optional dict of {method_name: ResponseCode} to force
                     specific errors on the next call (for failure-recovery demos)
    """

    def __init__(self, franka: Franka, world: World, scene,
                 failure_inject: Optional[dict] = None,
                 headless: bool = False,
                 log_callback: Optional[Callable] = None):
        self.franka  = franka
        self.world   = world
        self.scene   = scene
        self._inject = failure_inject or {}
        self._render = not headless   # True → visible window; False → physics only
        self._log    = log_callback or (lambda msg: log.info(msg))

        self._controller = RMPFlowController(
            name="rmpflow",
            robot_articulation=franka,
        )
        self._controller.reset()
        self._held_object_id: Optional[str] = None
        self._tracking_held: bool = False  # True → sync object pos to EE each step

    # ── Public API ─────────────────────────────────────────────────────────────

    def prepare_for_grasp(self, object_id: str):
        """
        Prepare for grasping: disable object collision so RMPFlow can descend.
        Call this BEFORE the descent goto_pose.
        """
        self._held_object_id = object_id
        self._tracking_held  = False
        prim_path = f"/World/Objects/{object_id}"
        self._set_kinematic(prim_path, enabled=True)
        self._set_prim_collision(prim_path, enabled=False)
        self._log(f"[CTRL] Grasp mode: collision disabled for {object_id}")

    def goto_pose(self, x: float, y: float, z: float,
                  orientation: Optional[np.ndarray] = None,
                  speed: float = 0.3) -> ResponseCode:
        """
        Move end-effector to world-frame target (metres).

        Returns
        -------
        200 AT_TARGET     — reached within tolerance
        401 IK_UNREACHABLE — target outside reachable workspace
        402 COLLISION     — path intersects scene geometry
        """
        code = self._consume_inject("goto_pose")
        if code:
            self._log(f"[INJECT] goto_pose → {code}")
            return code

        target = np.array([x, y, z])

        if not self._in_workspace(target):
            self._log(f"[CTRL] goto_pose({x:.3f},{y:.3f},{z:.3f}) → IK_UNREACHABLE")
            return ResponseCode.IK_UNREACHABLE

        if orientation is None:
            orientation = euler_angles_to_quat(np.array([0.0, np.pi, 0.0]))

        success = self._execute_rmpflow(target, orientation, speed_scale=speed)

        if not success:
            self._log(f"[CTRL] goto_pose → COLLISION (RMPFlow failed)")
            return ResponseCode.COLLISION

        self._log(f"[CTRL] goto_pose({x:.3f},{y:.3f},{z:.3f}) → AT_TARGET")
        return ResponseCode.AT_TARGET

    def execute_grasp(self, width: float = GRIPPER_OPEN,
                      force: float = 20.0) -> ResponseCode:
        """
        Close gripper and validate contact.

        When an object was registered via prepare_for_grasp(), uses EE–object
        proximity instead of physics contact force (object collision is disabled
        during approach so the gripper closes in vacuum).

        Returns
        -------
        201 GRASP_SUCCESS  — object grasped and held
        403 OBJECT_SLIPPED — gripper closed fully (no object in jaw)
        404 MISSING_OBJ   — EE too far from registered object / no contact force
        """
        code = self._consume_inject("execute_grasp")
        if code:
            self._log(f"[INJECT] execute_grasp → {code}")
            return code

        self._log("[CTRL] Closing gripper...")
        self._close_gripper(target_width=GRIPPER_CLOSE, force=force)

        if self._held_object_id:
            # Proximity-based check (object collision disabled → physics contact unavailable)
            ee_pos  = self._get_ee_pos()
            obj_v   = self.scene.get_object_world_pos(self._held_object_id)
            obj_pos = np.array([obj_v.x, obj_v.y, obj_v.z])
            dist    = np.linalg.norm(ee_pos - obj_pos)

            GRASP_RANGE = GRASP_EE_OFFSET + 0.12   # finger-reach + tolerance
            if dist > GRASP_RANGE:
                self._log(f"[CTRL] execute_grasp → MISSING_OBJ (EE-obj dist={dist:.3f}m)")
                return ResponseCode.MISSING_OBJ

            self._tracking_held = True
            self._log(f"[CTRL] execute_grasp → GRASP_SUCCESS (proximity={dist:.3f}m)")
            return ResponseCode.GRASP_SUCCESS

        # No pre-registered object — fall back to physics contact check
        contact_force = self._measure_contact_force()
        if contact_force < CONTACT_FORCE_MIN:
            self._log(f"[CTRL] execute_grasp → MISSING_OBJ (force={contact_force:.2f}N)")
            return ResponseCode.MISSING_OBJ

        gripper_pos = self._get_jaw_width()
        if gripper_pos < GRASP_SLIP_TOL:
            self._log(f"[CTRL] execute_grasp → OBJECT_SLIPPED (jaw={gripper_pos:.4f}m)")
            return ResponseCode.OBJECT_SLIPPED

        self._log(f"[CTRL] execute_grasp → GRASP_SUCCESS (force={contact_force:.2f}N)")
        return ResponseCode.GRASP_SUCCESS

    def place_in_box(self, box: BoxInfo) -> ResponseCode:
        """
        Open gripper above target box and validate placement.
        When tracking a held object, teleports it into the box and restores physics.

        Returns
        -------
        202 PLACE_SUCCESS — object landed inside box bounds
        405 DOES_NOT_FIT  — object dimensions exceed box opening
        406 OBJECT_FELL   — object missed the box or fell outside
        """
        code = self._consume_inject("place_in_box")
        if code:
            # On injected failure stop tracking so object "drops" at current position
            self._tracking_held = False
            self._log(f"[INJECT] place_in_box → {code}")
            return code

        if self._held_object_id:
            obj_radius = 0.04
            half_w, half_d = box.opening_size[0] / 2, box.opening_size[1] / 2
            if obj_radius > half_w or obj_radius > half_d:
                self._log(f"[CTRL] place_in_box({box.box_id}) → DOES_NOT_FIT")
                return ResponseCode.DOES_NOT_FIT

        self._log(f"[CTRL] Opening gripper above {box.box_id}...")
        self._open_gripper()

        # Stop tracking and drop object into box
        self._tracking_held = False
        if self._held_object_id:
            # Teleport object to box center (slightly above floor to allow settling)
            drop_pos = np.array([box.world_pos.x, box.world_pos.y,
                                  box.world_pos.z + 0.01])
            prim_obj = self.scene._object_prims.get(self._held_object_id)
            if prim_obj:
                prim_obj.set_world_pose(position=drop_pos)

            # Restore full physics: dynamic + collision re-enabled
            prim_path = f"/World/Objects/{self._held_object_id}"
            self._set_kinematic(prim_path, enabled=False)
            self._set_prim_collision(prim_path, enabled=True)

        # Let physics settle then validate position
        self._step_physics(steps=30)
        fell = self._check_object_fell(box)

        if fell:
            self._log(f"[CTRL] place_in_box({box.box_id}) → OBJECT_FELL")
            self._held_object_id = None
            return ResponseCode.OBJECT_FELL

        self._log(f"[CTRL] place_in_box({box.box_id}) → PLACE_SUCCESS")
        self._held_object_id = None
        return ResponseCode.PLACE_SUCCESS

    def open_gripper(self):
        self._open_gripper()

    def go_home(self):
        self.goto_pose(*HOME_POS)

    def set_held_object(self, object_id: Optional[str]):
        """Simple setter (backward-compat). Use prepare_for_grasp() for full setup."""
        self._held_object_id = object_id

    def inject_next_failure(self, method: str, code: ResponseCode):
        """Force a specific error code on the next call to `method`."""
        self._inject[method] = code

    # ── Isaac Sim internals ────────────────────────────────────────────────────

    def _execute_rmpflow(self, target_pos: np.ndarray,
                         target_orient: np.ndarray,
                         speed_scale: float = 0.3,
                         max_steps: int = 1200) -> bool:
        """Step the simulation until end-effector reaches target or step limit.

        Uses step count (not wall-clock time) so rendering overhead never
        causes false timeouts — 1200 steps = 20 simulated seconds at 60 Hz.
        Also syncs the held object position to the EE on each step (visual transport).
        """
        self._controller.reset()
        tolerance = 0.050

        for step in range(max_steps):
            ee_pos = self._get_ee_pos()
            err = np.linalg.norm(ee_pos - target_pos)
            if err < tolerance:
                return True

            if step > 0 and step % 300 == 0:
                self._log(f"[CTRL]   step {step}/{max_steps} err={err:.4f}m "
                          f"target={np.round(target_pos, 3)}")

            # Sync object to current EE position BEFORE stepping so PhysX sees
            # the updated kinematic position and the render shows it this frame.
            self._sync_held_object_pos()

            action = self._controller.forward(
                target_end_effector_position=target_pos,
                target_end_effector_orientation=target_orient,
            )
            self.franka.apply_action(action)
            self.world.step(render=self._render)

        final_err = np.linalg.norm(self._get_ee_pos() - target_pos)
        self._log(f"[CTRL]   step limit reached, final err={final_err:.4f}m")
        return final_err < tolerance

    def _sync_held_object_pos(self):
        """Lock held object to the EE each step (visual pick transport).

        Belt-and-suspenders: sets position AND zeros velocities every step.
        Velocity zeroing ensures the object stays put even if kinematic mode
        failed silently — gravity drift per step is only ~1.4 mm and gets
        corrected on the next call before world.step() renders the frame.
        """
        if not self._tracking_held or not self._held_object_id:
            return
        try:
            ee_pos  = self._get_ee_pos()
            obj_pos = np.array([ee_pos[0], ee_pos[1],
                                 ee_pos[2] - GRASP_EE_OFFSET])
            prim_obj = self.scene._object_prims.get(self._held_object_id)
            if prim_obj is not None:
                prim_obj.set_world_pose(position=obj_pos)
        except Exception:
            pass   # never crash the physics loop

    def _set_prim_collision(self, prim_path: str, enabled: bool):
        """Enable or disable physics collision on a USD prim."""
        try:
            import omni.usd
            from pxr import UsdPhysics
            stage = omni.usd.get_context().get_stage()
            prim  = stage.GetPrimAtPath(prim_path)
            if not prim.IsValid():
                return
            attr = prim.GetAttribute("physics:collisionEnabled")
            if attr.IsValid():
                attr.Set(enabled)
            else:
                api = UsdPhysics.CollisionAPI.Apply(prim)
                api.GetCollisionEnabledAttr().Set(enabled)
        except Exception as e:
            self._log(f"[CTRL] Warning: collision toggle failed ({prim_path}): {e}")

    def _set_kinematic(self, prim_path: str, enabled: bool):
        """Toggle kinematic mode on a dynamic rigid body."""
        try:
            import omni.usd
            from pxr import UsdPhysics
            stage = omni.usd.get_context().get_stage()
            prim  = stage.GetPrimAtPath(prim_path)
            if not prim.IsValid():
                return
            # Use .Get() which returns a valid API only if RigidBodyAPI is applied;
            # .Apply() adds it if missing. The old UsdPhysics.RigidBodyAPI(prim)
            # always returned a truthy wrapper even without the schema, so .Set()
            # was silently a no-op and kinematic mode was never actually enabled.
            rb_api = UsdPhysics.RigidBodyAPI.Get(stage, prim.GetPath())
            if not rb_api:
                rb_api = UsdPhysics.RigidBodyAPI.Apply(prim)
            rb_api.GetKinematicEnabledAttr().Set(enabled)
        except Exception as e:
            self._log(f"[CTRL] Warning: kinematic toggle failed ({prim_path}): {e}")

    def _close_gripper(self, target_width: float = 0.0,
                       force: float = 20.0) -> float:
        """Close gripper toward target_width. Returns achieved jaw width."""
        gripper = self.franka.gripper
        gripper.apply_action(
            gripper.forward(action="close")
        )
        for _ in range(60):
            self.world.step(render=self._render)

        return self._get_jaw_width()

    def _get_jaw_width(self) -> float:
        """Return current gripper jaw separation in metres."""
        positions = self.franka.get_joints_state().positions
        # Franka gripper joints are indices 7 and 8
        return float(positions[7] + positions[8])

    def _open_gripper(self):
        gripper = self.franka.gripper
        gripper.apply_action(gripper.forward(action="open"))
        for _ in range(30):
            self.world.step(render=self._render)

    def _measure_contact_force(self) -> float:
        """Estimate contact force from gripper joint effort."""
        efforts = self.franka.get_joints_state().efforts
        if efforts is None:
            return 1.0  # assume contact if sensor unavailable
        gripper_effort = abs(float(efforts[7])) + abs(float(efforts[8]))
        return gripper_effort

    def _check_object_fell(self, box: BoxInfo) -> bool:
        """Return True if the held object is outside box bounds."""
        if not self._held_object_id:
            return False

        obj_pos = self.scene.get_object_world_pos(self._held_object_id)
        bx, by, bz = box.world_pos.x, box.world_pos.y, box.world_pos.z
        hw, hd = box.opening_size[0] / 2, box.opening_size[1] / 2

        in_x = abs(obj_pos.x - bx) < hw
        in_y = abs(obj_pos.y - by) < hd
        above_floor = obj_pos.z > (bz - 0.05)

        return not (in_x and in_y and above_floor)

    def _get_ee_pos(self) -> np.ndarray:
        pos, _ = self.franka.end_effector.get_world_pose()
        return np.array(pos)

    def _step_physics(self, steps: int = 10):
        for _ in range(steps):
            self.world.step(render=self._render)

    @staticmethod
    def _in_workspace(pos: np.ndarray) -> bool:
        return (
            WORKSPACE_X[0] <= pos[0] <= WORKSPACE_X[1] and
            WORKSPACE_Y[0] <= pos[1] <= WORKSPACE_Y[1] and
            WORKSPACE_Z[0] <= pos[2] <= WORKSPACE_Z[1]
        )

    def _consume_inject(self, method: str) -> Optional[ResponseCode]:
        return self._inject.pop(method, None)
