"""
main.py — Entry point for the Isaac Sim Autonomous Sorting System.

Requirements:
    - Isaac Sim 5.1.0  (NOT 4.x — RTX 5000/Blackwell requires 5.x)
    - Python 3.11      (Isaac Sim 5.x requires 3.11, NOT 3.10)
    - venv:            python -m venv isaac511_env

Usage:
    # Activate env first:
    ...\\isaac511_env\\Scripts\\activate

    # Success demo (for success video)
    python main.py --mode success

    # Failure-recovery demo (OBJECT_FELL injected automatically)
    python main.py --mode failure

    # With real VLM inference (requires VLA server on localhost:8765)
    python main.py --mode success --use-vlm

    # With LLM planning (requires LM Studio on localhost:1234)
    python main.py --mode success --use-llm

    # Headless (no GUI — for CI / remote)
    python main.py --mode success --headless
"""

import os
import sys

# Force UTF-8 stdout so box-drawing / arrow chars don't hit cp1252 errors
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
os.environ["PYTHONIOENCODING"] = "utf-8"

# ── Accept EULA non-interactively (required when running without a terminal) ──
os.environ["OMNI_KIT_ACCEPT_EULA"] = "yes"

import argparse
import logging

# ── SimulationApp MUST be created before any other omni imports ───────────────
def parse_args():
    p = argparse.ArgumentParser(description="Autonomous Sorting System")
    p.add_argument("--mode",     choices=["success", "failure"], default="success")
    p.add_argument("--use-vlm",  action="store_true",
                   help="Use OpenVLA-7B for perception (default: ground-truth)")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--use-llm",  action="store_true",
                   help="Use Qwen2.5 LLM for planning (default: rule-based)")
    p.add_argument("--record",   action="store_true",
                   help="Save camera frames to video file (requires imageio)")
    p.add_argument("--delay",    type=int, default=0,
                   help="Seconds to count down before starting (gives time to start screen recorder)")
    return p.parse_args()


def main():
    args = parse_args()

    # Must happen before any omni.isaac import
    from isaacsim import SimulationApp
    sim_app = SimulationApp({
        "headless":      args.headless,
        "width":         1280,
        "height":        720,
        "renderer":      "RasterizedLighting",   # RTX ray-trace unavailable on Blackwell in 5.1.0 pip build
        "open_usd":      None,
    })

    # ── Now safe to import omni / isaac modules ────────────────────────────────
    from omni.isaac.core import World

    from scene_setup      import SortingScene
    from robot_controller import RobotController
    from vision_worker    import VisionWorker, SIM_GROUND_TRUTH
    from reasoning_bridge import ReasoningBridge
    from sorting_pipeline import SortingPipeline

    # ── Logging setup ──────────────────────────────────────────────────────────
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(name)-20s  %(message)s",
        datefmt="%H:%M:%S",
    )

    def log(msg: str):
        print(msg, flush=True)

    # ── Override VLM flag from args ────────────────────────────────────────────
    import vision_worker as vw_module
    vw_module.SIM_GROUND_TRUTH = not args.use_vlm

    # ── Build world ────────────────────────────────────────────────────────────
    log("[MAIN] Initialising Isaac Sim world...")
    world = World(stage_units_in_meters=1.0, physics_dt=1/60.0, rendering_dt=1/30.0)
    world.scene.add_default_ground_plane()

    # ── Build scene ────────────────────────────────────────────────────────────
    log("[MAIN] Building sorting scene...")
    scene    = SortingScene(world)
    metadata = scene.build()          # spawns Franka, objects, boxes, camera

    world.reset()

    # Warm-up: let physics settle before we start
    log("[MAIN] Warming up physics (60 steps)...")
    for _ in range(60):
        world.step(render=not args.headless)

    # ── Instantiate layers ─────────────────────────────────────────────────────
    robot  = RobotController(
        franka=scene.get_franka(),
        world=world,
        scene=scene,
        headless=args.headless,
        log_callback=log,
    )

    vision = VisionWorker(
        scene=scene,
        camera=scene.get_camera(),
        log_callback=log,
    )

    brain  = ReasoningBridge(
        robot=robot,
        log_callback=log,
        use_llm=args.use_llm,
    )

    pipeline = SortingPipeline(
        vision=vision,
        brain=brain,
        robot=robot,
        world=world,
        log_callback=log,
    )

    # ── Optional camera-based frame recording ─────────────────────────────────
    frames      = []
    step_count  = [0]
    CAPTURE_EVERY = 6  # capture 1 frame per 6 physics steps ≈ 10 fps at 60 Hz

    if args.record:
        orig_step = world.step
        def recording_step(render=True):
            result = orig_step(render=render)
            step_count[0] += 1
            if step_count[0] % CAPTURE_EVERY == 0 and scene.camera is not None:
                try:
                    frame = scene.camera.get_rgba()
                    if frame is not None:
                        frames.append(frame[:, :, :3].copy())
                except Exception:
                    pass
            return result
        world.step = recording_step
        log("[MAIN] Frame capture enabled (capturing every 6th step)")

    # ── Optional countdown so user can start screen recorder ─────────────────
    if args.delay > 0 and not args.headless:
        import time
        log(f"\n[MAIN] Waiting {args.delay}s before starting — start your screen recorder now!")
        for remaining in range(args.delay, 0, -1):
            log(f"[MAIN]   Starting in {remaining}...")
            deadline = time.time() + 1.0
            while time.time() < deadline:
                world.step(render=True)   # keep window live during countdown
        log("[MAIN] GO!\n")

    # ── Run ────────────────────────────────────────────────────────────────────
    log(f"\n[MAIN] Starting {args.mode.upper()} demo...\n")

    if args.mode == "success":
        pipeline.run_success_demo()
    else:
        pipeline.run_failure_demo()

    # Keep window open so user can record video
    if not args.headless:
        log("[MAIN] Demo complete — press Ctrl+C or close the window to exit.")
        try:
            while sim_app.is_running():
                world.step(render=True)
        except KeyboardInterrupt:
            pass

    # ── Save video if recording ───────────────────────────────────────────────
    if args.record and frames:
        try:
            import imageio
            outfile = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{args.mode}_demo.mp4")
            imageio.mimsave(outfile, frames, fps=10)
            log(f"[MAIN] Video saved → {outfile} ({len(frames)} frames)")
        except Exception as e:
            log(f"[MAIN] Video save failed: {e} — install imageio: pip install imageio[ffmpeg]")
    elif args.record:
        log("[MAIN] No frames captured (camera not initialized or RTX unavailable)")

    sim_app.close()
    log("[MAIN] Done.")


if __name__ == "__main__":
    main()
