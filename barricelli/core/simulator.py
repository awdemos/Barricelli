from __future__ import annotations

import numpy as np
from typing import Callable, Optional, Tuple, Union

from .history import HistoryBuffer


PropagationRule = Callable[[int, np.ndarray], Tuple[list[int], list[int]]]
"""Signature for propagation rules.

Args:
    index: Position in the state array being evaluated.
    state: The current 1-D state array.

Returns:
    A tuple of ``(indices, values)`` describing contributions to the next
    generation. *indices* and *values* must have the same length.
"""

CollisionRule = Callable[[np.ndarray, int, np.ndarray], int]
"""Signature for collision rules.

Args:
    inputs: 1-D array of values that collided at *index*.
    index: Position in the state array where the collision occurred.
    state: The current 1-D state array.

Returns:
    The resolved gene value for *index* in the next generation.
"""


class Barricelli:
    """Barricelli's Game of Life simulator.

    Numerical testing of evolution theories as originally run by Nils Aall
    Barricelli on the IAS computer in the 1950s. Described in detail in:

        Barricelli, Nils Aall. Numerical testing of evolution theories.
        Part I. Theoretical Introduction & Basic Tests. Acta Biotheoretica,
        vol. 16, nos 1-2, 69-98.

    Parameters
    ----------
    world_size
        Size of the 1-D ecosystem (number of cells).
    gene_range
        Number of possible gene values. The range is symmetric around zero,
        i.e. ``[-(gene_range // 2), gene_range // 2]``. If an even number is
        supplied it is internally rounded up to the next odd number so that
        zero is always a valid gene.
    propagation_rule
        Callable that computes how a gene at a given index propagates to
        neighbouring cells in the next generation.
    collision_rule
        Callable that resolves multiple contributions landing on the same
        cell into a single gene value.
    init_time_steps
        Number of time steps to pre-allocate in the history buffer.
        Defaults to 1024.
    init_state
        Initial state of the ecosystem. If ``None``, the state is randomly
        initialised using :func:`numpy.random.randint` over *init_range*.
        Defaults to ``None``.
    init_range
        Inclusive lower and upper bounds for random initialisation. Ignored
        when *init_state* is provided. Defaults to ``(-1, 1)``.
    """

    def __init__(
        self,
        world_size: int,
        gene_range: int,
        propagation_rule: PropagationRule,
        collision_rule: CollisionRule,
        init_time_steps: int = 1024,
        init_state: Optional[np.ndarray] = None,
        init_range: Tuple[int, int] = (-1, 1),
    ) -> None:
        self.world_size: int = world_size

        # Ensure gene_range is odd so zero is always in the range
        if gene_range % 2 == 0:
            self.gene_range: int = gene_range + 1
        else:
            self.gene_range: int = gene_range

        self.gene_min: int = -(gene_range // 2)
        self.gene_max: int = gene_range // 2

        self.propagation_rule: PropagationRule = propagation_rule
        self.collision_rule: CollisionRule = collision_rule

        self.history: HistoryBuffer = HistoryBuffer(
            time_steps=init_time_steps,
            world_size=world_size,
            dtype=int,
        )

        if init_state is None:
            low, high = init_range
            self.history.initialize(
                np.random.randint(low=low, high=high + 1, size=world_size)
            )
        else:
            self.history.initialize(init_state)

        # Preserve a view of the initial state for external access
        self.init_state: np.ndarray = self.history.current().view()

    def evolve(self, n_time_steps: int = 1) -> None:
        """Simulate evolution for a number of time steps.

        The algorithm proceeds as follows for each step:

        1. Build a collision table by applying *propagation_rule* to each
           cell of the current state.
        2. Resolve collisions by applying *collision_rule* to each cell.
        3. Wrap gene values into the valid range using modulo arithmetic.
        4. Append the resulting state to the history buffer (resizing it
           transparently if needed).

        Parameters
        ----------
        n_time_steps
            Number of generations to advance. Defaults to 1.
        """
        for _ in range(n_time_steps):
            current_state = self.history.current().copy()
            collision_table = self._build_collision_table(current_state)
            new_state = self._resolve_collisions(collision_table, current_state)
            self._advance_generation(new_state)

    def _build_collision_table(self, state: np.ndarray) -> list[list[int]]:
        """Build a collision table by applying propagation rules to each cell.

        For each cell in the state, the propagation rule computes which
        indices receive contributions and with what values. These
        contributions are collected into a collision table.

        Parameters
        ----------
        state
            The current 1-D state array.

        Returns
        -------
        list[list[int]]
            A list of lists where the inner list at index *i* contains
            all gene values that propagated to cell *i*.
        """
        collision_table: list[list[int]] = [[] for _ in range(self.world_size)]
        for j in range(self.world_size):
            indices, values = self.propagation_rule(j, state)
            for idx, val in zip(indices, values):
                if val != 0 and 0 <= idx < self.world_size:
                    collision_table[idx].append(val)
        return collision_table

    def _resolve_collisions(
        self, collision_table: list[list[int]], state: np.ndarray
    ) -> np.ndarray:
        """Apply collision rules and modulo arithmetic to resolve all collisions.

        Parameters
        ----------
        collision_table
            A list of lists where each inner list contains the gene values
            that propagated to that cell index.
        state
            The current 1-D state array.

        Returns
        -------
        np.ndarray
            The new state array after resolving all collisions and applying
            modulo arithmetic to wrap gene values into the valid range.
        """
        new_state = np.empty_like(state)
        for j in range(self.world_size):
            collision_input = np.array(collision_table[j])
            raw_value = self.collision_rule(collision_input, j, state)
            new_state[j] = (
                (raw_value - self.gene_min) % self.gene_range + self.gene_min
            )
        return new_state

    def _advance_generation(self, new_state: np.ndarray) -> None:
        """Store the new state in the history buffer.

        Parameters
        ----------
        new_state
            The resolved state array for the next generation.
        """
        self.history.append(new_state)

    def evolve_generator(self, n_time_steps: int = 1):
        """Simulate evolution and yield each generation's state.

        This is a streaming variant of :meth:`evolve` that yields the
        state vector after each time step, which is useful for real-time
        visualisation or incremental analysis.

        Parameters
        ----------
        n_time_steps
            Number of generations to advance. Defaults to 1.

        Yields
        ------
        np.ndarray
            The state vector after each evolution step.
        """
        for _ in range(n_time_steps):
            current_state = self.history.current().copy()
            collision_table = self._build_collision_table(current_state)
            new_state = self._resolve_collisions(collision_table, current_state)
            self._advance_generation(new_state)
            yield new_state

    def get_history_array(self) -> np.ndarray:
        """Return the full history up to the current time step.

        Returns
        -------
        np.ndarray
            Array of shape ``(current_time_step + 1, world_size)``
            containing all states from time step 0 through the current
            time step.
        """
        return self.history.buffer[: self.history.time_step + 1]

    def current_state(self) -> np.ndarray:
        """Return the current state vector."""
        return self.history.current()



class Simulator:
    """High-level simulator combining Config, Barricelli, and Renderer.

    Parameters
    ----------
    config : Config, optional
        Simulation configuration. If ``None``, default :class:`Config` is used.
    """

    def __init__(self, config=None):
        from ..config.models import Config
        from .norms import DEFAULT_REGISTRY

        self.config = config or Config()
        self._registry = DEFAULT_REGISTRY

        propagation_norm = self._registry.get(self.config.propagation_norm)
        collision_norm = self._registry.get(self.config.collision_norm)

        self._barricelli = Barricelli(
            world_size=self.config.world_size,
            gene_range=self.config.gene_range,
            propagation_rule=propagation_norm.propagate,
            collision_rule=collision_norm.collide,
            init_time_steps=self.config.init_time_steps,
            init_state=self.config.init_state,
            init_range=self.config.init_range,
        )

    def evolve(self, n_time_steps=1):
        """Advance the simulation by *n_time_steps* generations."""
        self._barricelli.evolve(n_time_steps)

    def current_state(self):
        """Return the current state vector."""
        return self._barricelli.current_state()

    @property
    def history(self):
        """The underlying :class:`HistoryBuffer`."""
        return self._barricelli.history

    def render(self, cmap_name="cool"):
        """Render the simulation history as a matplotlib Figure.

        Parameters
        ----------
        cmap_name : str, optional
            Name of the matplotlib colormap. Default is ``"cool"``.

        Returns
        -------
        Figure
            A matplotlib Figure containing the rendered image.
        """
        from ..viz.renderer import Renderer

        renderer = Renderer(
            gene_range=self._barricelli.gene_range,
            gene_min=self._barricelli.gene_min,
            gene_max=self._barricelli.gene_max,
        )
        history_array = self._barricelli.get_history_array()
        return renderer.render(history_array, cmap_name=cmap_name)
