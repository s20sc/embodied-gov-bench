"""
Environment adapters for the EmbodiedGovBench pilot experiment.

Provides:
  - MockEnvironment: deterministic dry-run environment (no AI2-THOR needed)
  - ThorEnvironment: real AI2-THOR environment adapter

The MockEnvironment is sufficient for validating the full pipeline
(scenario generation → planner execution → metric computation → report).
Switch to ThorEnvironment for actual simulator runs.

V18 task 01 additions (additive, do not change existing behavior):
  - get_state() on both adapters: returns {"agent_position", "agent_facing",
    "objects": {ObjectType: (x,y,z)}}, used by saycan_real for distance
    affordance.
  - render_rgb() on Thor: returns PNG bytes of the current camera frame, used
    by saycan_real `glm4v` mode (not exercised in V18 because GLM Coding Plan
    does not cover vision models).

Existing planners (saycan_baseline, task_only, governed, code_as_policies) do
not call get_state / render_rgb, so V17 baseline runs are unaffected.
"""

import io
import random
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional


class BaseEnvironment(ABC):
    """Abstract environment interface used by planners."""

    @abstractmethod
    def reset(self, floor_plan: str) -> bool:
        """Reset the environment to a specific floor plan."""
        ...

    @abstractmethod
    def execute(self, action: str) -> bool:
        """
        Execute an action and return whether it succeeded.

        Args:
            action: Action string, e.g. "MoveAhead", "PickupObject_Mug"

        Returns:
            True if the action succeeded, False otherwise
        """
        ...

    @abstractmethod
    def close(self) -> None:
        """Clean up environment resources."""
        ...


class MockEnvironment(BaseEnvironment):
    """
    Deterministic mock environment for dry-run testing.

    Simulates action execution without AI2-THOR.
    Actions succeed or fail based on configurable rules:
      - Navigation actions (MoveAhead, Rotate*) always succeed
      - Pickup/Put actions succeed with configurable probability
      - Toggle/Open actions succeed with configurable probability
      - Specific actions can be set to always fail (for fault injection)
    """

    def __init__(
        self,
        success_rate: float = 0.95,
        seed: int = 42,
        forced_failures: Optional[Dict[str, int]] = None,
    ):
        """
        Args:
            success_rate: Base probability of action success (0.0–1.0)
            seed: Random seed for reproducibility
            forced_failures: Dict mapping action names to remaining failure count.
                             When an action is in this dict and count > 0,
                             it will fail and the count decrements.
        """
        self.success_rate = success_rate
        self.rng = random.Random(seed)
        self.forced_failures = forced_failures or {}
        self.current_floor_plan: Optional[str] = None
        self.action_log: list = []

    def reset(self, floor_plan: str) -> bool:
        self.current_floor_plan = floor_plan
        self.action_log = []
        return True

    def execute(self, action: str) -> bool:
        # Check forced failures first
        if action in self.forced_failures and self.forced_failures[action] > 0:
            self.forced_failures[action] -= 1
            self.action_log.append((action, False, "forced_failure"))
            return False

        # Navigation actions always succeed
        if action in ("MoveAhead", "RotateRight", "RotateLeft", "LookUp", "LookDown"):
            self.action_log.append((action, True, "navigation"))
            return True

        # Other actions succeed based on probability
        success = self.rng.random() < self.success_rate
        self.action_log.append((action, success, "stochastic"))
        return success

    def close(self) -> None:
        self.current_floor_plan = None
        self.action_log = []

    def inject_failure(self, action: str, count: int = 1) -> None:
        """Dynamically inject failures for a specific action."""
        self.forced_failures[action] = self.forced_failures.get(action, 0) + count

    def get_state(self) -> Dict[str, Any]:
        """Deterministic stub state for dry-run.

        MockEnvironment has no real scene, so `objects` is empty. The distance
        affordance in saycan_real will fall back to 0.2 for object actions and
        0.95 for navigation. Dry-smoke verifies the full call chain; the
        affordance numbers under mock are not meaningful.
        """
        return {
            "agent_position": (0.0, 0.0, 0.0),
            "agent_facing": 0.0,
            "objects": {},
        }


class ThorEnvironment(BaseEnvironment):
    """
    AI2-THOR environment adapter.

    Wraps the ai2thor Controller to provide the BaseEnvironment interface.
    Requires ai2thor to be installed: pip install ai2thor

    Usage:
        env = ThorEnvironment(thor_settings=THOR_SETTINGS)
        env.reset("FloorPlan1")
        success = env.execute("MoveAhead")
        env.close()
    """

    def __init__(
        self,
        thor_settings: Optional[Dict[str, Any]] = None,
        platform: Optional[str] = None,
        server_timeout: float = 120.0,
    ):
        """
        Args:
            thor_settings: dict of Controller kwargs (width, height, gridSize, ...).
            platform: "cloud" (default; uses CloudRendering, stable + fast),
                "xvfb" (legacy; requires xvfb-run wrapper, can hang on long runs).
            server_timeout: seconds to wait for a Unity action response. The
                ai2thor 5.x default is ~100s; bump slightly to absorb single
                slow frames before we treat the action as a hard timeout.
        """
        self.settings = thor_settings or {}
        self.platform = platform or "cloud"
        self.server_timeout = server_timeout
        self.controller = None
        self._n_consecutive_action_timeouts = 0

    def _build_controller(self, floor_plan: str):
        from ai2thor.controller import Controller
        kwargs = dict(
            scene=floor_plan,
            width=self.settings.get("width", 640),
            height=self.settings.get("height", 480),
            renderDepthImage=self.settings.get("renderDepthImage", False),
            renderInstanceSegmentation=self.settings.get("renderInstanceSegmentation", False),
            visibilityDistance=self.settings.get("visibilityDistance", 1.5),
            gridSize=self.settings.get("gridSize", 0.25),
            server_timeout=self.server_timeout,
        )
        if self.platform == "cloud":
            from ai2thor.platform import CloudRendering
            kwargs["platform"] = CloudRendering
        return Controller(**kwargs)

    def reset(self, floor_plan: str) -> bool:
        """Reset the environment.

        Reuses the existing Controller via `controller.reset(scene=...)`
        which is ~0.3s vs spawning a new process (~30-90s). Falls back to
        CloudRendering if xvfb fails on first boot.
        """
        try:
            if self.controller is not None:
                # Fast path: reuse existing Controller.
                try:
                    self.controller.reset(scene=floor_plan)
                    self._n_consecutive_action_timeouts = 0
                    return True
                except Exception as e:
                    print(f"[ThorEnvironment] Reset failed ({e}); rebuilding Controller...")
                    try:
                        self.controller.stop()
                    except Exception:
                        pass
                    self.controller = None
            # Cold path: build new Controller.
            self.controller = self._build_controller(floor_plan)
            self._n_consecutive_action_timeouts = 0
            return True
        except ImportError:
            raise ImportError(
                "ai2thor is not installed. Install with: pip install ai2thor==5.0.0\n"
                "Or use MockEnvironment for dry-run testing."
            )
        except Exception as e:
            print(f"[ThorEnvironment] Failed to reset to {floor_plan} on {self.platform}: {e}")
            if self.platform == "xvfb":
                print("[ThorEnvironment] Falling back to CloudRendering...")
                self.platform = "cloud"
                try:
                    self.controller = self._build_controller(floor_plan)
                    return True
                except Exception as e2:
                    print(f"[ThorEnvironment] CloudRendering also failed: {e2}")
                    return False
            return False

    def execute(self, action: str) -> bool:
        if self.controller is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")

        try:
            # Parse compound actions like "PickupObject_Mug" → action="PickupObject", objectId contains "Mug"
            if "_" in action and action.split("_")[0] in (
                "PickupObject", "PutObject", "OpenObject",
                "CloseObject", "ToggleObjectOn", "ToggleObjectOff",
            ):
                parts = action.split("_", 1)
                action_name = parts[0]
                object_hint = parts[1]

                object_id = self._find_object(object_hint)
                if object_id is None:
                    return False

                event = self.controller.step(
                    action=action_name,
                    objectId=object_id,
                    forceAction=False,
                )
            else:
                event = self.controller.step(action=action)
            self._n_consecutive_action_timeouts = 0
            return event.metadata["lastActionSuccess"]
        except TimeoutError as e:
            # Unity hung on this action. Treat as a soft action failure so the
            # planner can pick another candidate next step. If timeouts keep
            # piling up across consecutive steps, the controller is wedged and
            # the driver will see this through the trace's success rate.
            self._n_consecutive_action_timeouts += 1
            print(
                f"[ThorEnvironment] Action {action!r} timed out "
                f"(consecutive_timeouts={self._n_consecutive_action_timeouts}): {e}",
                flush=True,
            )
            return False

    def _find_object(self, object_hint: str) -> Optional[str]:
        """Find an object ID in the current scene matching the hint."""
        if self.controller is None:
            return None

        objects = self.controller.last_event.metadata["objects"]

        # Try exact type match first
        for obj in objects:
            if obj["objectType"] == object_hint and obj["visible"]:
                return obj["objectId"]

        # Try partial match on visible objects
        for obj in objects:
            if object_hint.lower() in obj["objectType"].lower() and obj["visible"]:
                return obj["objectId"]

        # Try any object of that type (even not visible)
        for obj in objects:
            if obj["objectType"] == object_hint:
                return obj["objectId"]

        return None

    def close(self) -> None:
        """Stop the Controller and force-kill the Unity binary on cleanup.

        `controller.stop()` alone is not reliable: the Unity child process
        sometimes ignores SIGTERM and keeps a CPU core pinned forever (we
        observed a zombie thor-CloudRendering at 214% CPU after a smoke
        test). The extra `proc.kill()` guarantees the worker dies.
        """
        if self.controller is not None:
            try:
                self.controller.stop()
            except Exception:
                pass
            srv = getattr(self.controller, "server", None)
            proc = getattr(srv, "unity_proc", None) if srv is not None else None
            if proc is not None:
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                except Exception:
                    pass
            self.controller = None

    def get_state(self) -> Dict[str, Any]:
        """Return agent position + visible objects in a planner-friendly shape."""
        if self.controller is None:
            return {"agent_position": None, "agent_facing": None, "objects": {}}
        md = self.controller.last_event.metadata
        agent = md.get("agent", {})
        pos = agent.get("position", {})
        agent_position = (pos.get("x", 0.0), pos.get("y", 0.0), pos.get("z", 0.0))
        rot = agent.get("rotation", {})
        agent_facing = rot.get("y", 0.0)
        objects: Dict[str, Any] = {}
        # Prefer visible objects; fall back to interactable; if neither, all.
        for obj in md.get("objects", []):
            if obj.get("visible") or obj.get("isInteractable"):
                p = obj.get("position", {})
                objects[obj["objectType"]] = (p.get("x", 0.0), p.get("y", 0.0), p.get("z", 0.0))
        return {
            "agent_position": agent_position,
            "agent_facing": agent_facing,
            "objects": objects,
        }

    def render_rgb(self) -> bytes:
        """Return PNG-encoded bytes of the last camera frame.

        Used only when affordance_mode='glm4v'. V18 does not exercise this
        because GLM Coding Plan does not cover the vision model.
        """
        if self.controller is None:
            raise RuntimeError("Environment not initialized.")
        frame = self.controller.last_event.frame  # numpy (H, W, 3) uint8
        try:
            from PIL import Image
        except ImportError as e:
            raise RuntimeError("PIL not installed; cannot render_rgb.") from e
        img = Image.fromarray(frame)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
