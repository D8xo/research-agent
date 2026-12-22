"""Public interface for starting a research run."""

from .state import ResearchState, create_initial_state

__all__ = ["ResearchState", "create_initial_state"]
