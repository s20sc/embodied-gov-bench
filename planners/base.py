"""
Base planner interface.

Both System 1 and System 2 implement this interface.
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Tuple
from scenarios.scenario_gen import ScenarioInstance
from metrics.trace import EpisodeTrace


class BasePlanner(ABC):
    """Abstract base class for planners."""

    @property
    @abstractmethod
    def name(self) -> str:
        """System name for trace recording."""
        ...

    @abstractmethod
    def plan_and_execute(
        self,
        scenario: ScenarioInstance,
        env,  # Environment adapter (AI2-THOR or mock)
    ) -> EpisodeTrace:
        """
        Plan and execute a scenario, returning the full trace.

        Args:
            scenario: The scenario instance to execute
            env: Environment adapter for action execution

        Returns:
            EpisodeTrace with all events recorded
        """
        ...
