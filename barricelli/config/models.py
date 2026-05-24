"""Configuration models for Barricelli simulation."""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class Config:
    """Configuration for a Barricelli simulation.

    Parameters
    ----------
    world_size : int
        Size of the ecosystem in pixels.
    gene_range : int
        Number of possible genes in the ecosystem.
        Must be odd; if even, it will be auto-corrected to +1.
    init_time_steps : int
        Number of time steps to allocate space for initially.
    init_state : np.ndarray, optional
        Initial state of genes. If None, random initialization is used.
    init_range : tuple[int, int]
        Range of values (inclusive) for random initialization.
    seed : int, optional
        Random seed for reproducibility.
    propagation_norm : str
        Name of the propagation norm to use (e.g. "simple_symbiosis").
    collision_norm : str
        Name of the collision norm to use (e.g. "simple_mutation").
    """

    world_size: int = 512
    gene_range: int = 17
    init_time_steps: int = 1024
    init_state: Optional[np.ndarray] = None
    init_range: Tuple[int, int] = (-1, 1)
    seed: Optional[int] = None
    propagation_norm: str = "simple_symbiosis"
    collision_norm: str = "simple_mutation"

    def __post_init__(self) -> None:
        """Validate and auto-correct configuration values."""
        # Auto-correct gene_range to odd (matching original notebook behavior)
        if self.gene_range % 2 == 0:
            self.gene_range = self.gene_range + 1

        # Validate init_state length matches world_size
        if self.init_state is not None:
            if len(self.init_state) != self.world_size:
                raise ValueError(
                    f"init_state length ({len(self.init_state)}) must match "
                    f"world_size ({self.world_size})"
                )

        # Validate init_range has exactly 2 elements
        if len(self.init_range) != 2:
            raise ValueError(
                f"init_range must have exactly 2 elements, got {len(self.init_range)}"
            )

        # Set random seed if provided
        if self.seed is not None:
            np.random.seed(self.seed)

    def get_gene_min(self) -> int:
        """Return the minimum gene value."""
        return -(self.gene_range // 2)

    def get_gene_max(self) -> int:
        """Return the maximum gene value."""
        return self.gene_range // 2
