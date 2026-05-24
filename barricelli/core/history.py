from __future__ import annotations

import numpy as np
from typing import Union


class HistoryBuffer:
    """Manages a dynamically-resizing 2D NumPy array for time-series state history.

    The buffer stores rows of state vectors indexed by time step. When the
    current time step reaches the allocated capacity, the underlying array is
    transparently resized in chunks to avoid repeated reallocation.

    Parameters
    ----------
    time_steps
        Initial number of time steps (rows) to allocate. This also becomes the
        growth chunk size used when resizing.
    world_size
        Width of each state vector (columns).
    dtype
        NumPy data type for the buffer. Defaults to ``int64``.
    """

    def __init__(
        self,
        time_steps: int,
        world_size: int,
        dtype: Union[np.dtype, type] = np.int64,
    ) -> None:
        self._buffer: np.ndarray = np.zeros((time_steps, world_size), dtype=dtype)
        self._time_step: int = 0
        self._growth_chunk: int = time_steps
        self._world_size: int = world_size

    @property
    def buffer(self) -> np.ndarray:
        """The underlying NumPy array of shape (time_steps, world_size)."""
        return self._buffer

    @property
    def time_step(self) -> int:
        """Current time step index."""
        return self._time_step

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of the underlying buffer."""
        return self._buffer.shape

    def initialize(self, state: np.ndarray) -> None:
        """Set the initial state at time step 0 and reset the counter."""
        self._buffer[0] = state
        self._time_step = 0

    def current(self) -> np.ndarray:
        """Return the state vector at the current time step."""
        return self._buffer[self._time_step]

    def append(self, state: np.ndarray) -> None:
        """Advance by one time step and store *state*.

        Resizes the internal buffer transparently if needed.
        """
        self._time_step += 1
        if self._time_step >= self._buffer.shape[0]:
            self._buffer.resize(
                (self._time_step + self._growth_chunk, self._world_size),
                refcheck=False,
            )
        self._buffer[self._time_step] = state

    def __getitem__(self, idx: int) -> np.ndarray:
        return self._buffer[idx]

    def __repr__(self) -> str:
        return (
            f"HistoryBuffer(shape={self._buffer.shape}, "
            f"time_step={self._time_step}, dtype={self._buffer.dtype})"
        )
