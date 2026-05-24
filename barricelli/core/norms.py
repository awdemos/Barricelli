"""Norm definitions for Barricelli's evolutionary simulation.

This module implements the propagation and collision rules (norms) described in
Barricelli's 1962 paper *Numerical testing of evolution theories*, as well as
custom norms from the original notebook implementation.

References
----------
Barricelli, Nils Aall. Numerical testing of evolution theories.
    Part I. Theoretical Introduction & Basic Tests. Acta Biotheoretica,
    vol. 16, nos 1-2, 69–98.
"""

from __future__ import annotations

from typing import Optional, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Norm(Protocol):
    """Protocol defining a norm for Barricelli's evolutionary simulation.

    A norm specifies both how genes propagate (reproduce) and how collisions
    are resolved when multiple genes land on the same cell.  Propagation-only
    or collision-only norms may raise :exc:`NotImplementedError` for the
    method they do not support.
    """

    def propagate(self, index: int, state: np.ndarray) -> tuple[list[int], list[int]]:
        """Determine where and how the gene at *index* reproduces.

        Parameters
        ----------
        index :
            Position of the parent gene in *state*.
        state :
            Current generation state array.

        Returns
        -------
        tuple[list[int], list[int]]
            ``(indices, values)`` of offspring contributions to the next
            generation.  Both lists have the same length.
        """

    def collide(self, inputs: np.ndarray, index: int, state: np.ndarray) -> int:
        """Resolve a collision at *index*.

        Parameters
        ----------
        inputs :
            Values of all genes that landed on *index*.
        index :
            Position of the collision.
        state :
            Current generation state array (before collision resolution).

        Returns
        -------
        int
            Resolved value for the cell at *index* in the next generation.
        """


class NormRegistry:
    """Registry for looking up :class:`Norm` instances by name."""

    def __init__(self) -> None:
        self._norms: dict[str, Norm] = {}

    def register(self, name: str, norm: Norm) -> None:
        """Register *norm* under *name*."""
        self._norms[name] = norm

    def get(self, name: str) -> Norm:
        """Retrieve the norm registered under *name*.

        Raises
        ------
        KeyError
            If *name* has not been registered.
        """
        try:
            return self._norms[name]
        except KeyError as exc:
            raise KeyError(
                f"Unknown norm: {name!r}. "
                f"Available: {sorted(self._norms.keys())}"
            ) from exc

    def list(self) -> list[str]:
        """Return a sorted list of registered norm names."""
        return sorted(self._norms.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._norms


# ---------------------------------------------------------------------------
# Propagation norms
# ---------------------------------------------------------------------------

class SelfReplicatingNumbers:
    """Self-replicating numbers propagation rule.

    The gene at position *i* copies itself to position ``i + gene_value``.
    The parent also persists at its original position.

    This is the basic propagation mechanism described in Barricelli's 1962
    paper (Section 3, "Self-reproducing numbers").
    """

    def propagate(self, index: int, state: np.ndarray) -> tuple[list[int], list[int]]:
        value = int(state[index])
        return [index, index + value], [value, value]

    def collide(self, inputs: np.ndarray, index: int, state: np.ndarray) -> int:
        raise NotImplementedError("SelfReplicatingNumbers is propagation-only")


class SimpleSymbiosis:
    """Simple symbiosis propagation rule.

    When a gene at position *i* with value *v* lands on position ``i + v``:

    - If that cell is occupied (non-zero), the occupying value *u* triggers
      a secondary replication to ``i + u`` with the original value *v*.
    - This models a simple symbiotic / parasitic chaining effect.

    Adapted from the original notebook implementation.
    """

    def propagate(self, index: int, state: np.ndarray) -> tuple[list[int], list[int]]:
        value = int(state[index])
        child_index = index + value
        if 0 <= child_index < len(state):
            parent_value = int(state[child_index])
            indices = [child_index]
            values = [value]
            if parent_value != 0:
                secondary_index = index + parent_value
                if 0 <= secondary_index < len(state):
                    indices.append(secondary_index)
                    values.append(value)
            return indices, values
        return [], []

    def collide(self, inputs: np.ndarray, index: int, state: np.ndarray) -> int:
        raise NotImplementedError("SimpleSymbiosis is propagation-only")


# ---------------------------------------------------------------------------
# Collision norms from Barricelli's 1962 paper
# ---------------------------------------------------------------------------

class Norm0:
    """Norm 0 — Annihilation on collision of different genes.

    When different genes collide, the result is ``0`` (annihilation).
    If all colliding genes are identical, that value is preserved.

    Barricelli, 1962: "If different numbers collide, the result is 0."
    """

    def propagate(self, index: int, state: np.ndarray) -> tuple[list[int], list[int]]:
        raise NotImplementedError("Norm0 is collision-only")

    def collide(self, inputs: np.ndarray, index: int, state: np.ndarray) -> int:
        if len(inputs) == 0:
            return 0
        first = int(inputs[0])
        for val in inputs[1:]:
            if int(val) != first:
                return 0
        return first


class NormA:
    """Norm A — Signed summation with occupation check.

    From Barricelli's 1962 paper:

    - If the collision occurs under an already-occupied cell, the result is
      ``0``.
    - Otherwise the colliding values are summed.  If all colliding genes
      agree in sign, the sum is returned as-is; otherwise the negated sum
      is returned.

    For two genes *u* and *v* this reduces to ``u+v`` or ``-(u+v)``,
    depending on sign agreement.
    """

    def propagate(self, index: int, state: np.ndarray) -> tuple[list[int], list[int]]:
        raise NotImplementedError("NormA is collision-only")

    def collide(self, inputs: np.ndarray, index: int, state: np.ndarray) -> int:
        if len(inputs) == 0:
            return 0
        if state[index] != 0:
            return 0
        total = int(np.sum(inputs))
        signs = np.sign(inputs)
        if np.all(signs == signs[0]):
            return total
        return -total


class NormB:
    """Norm B — Signed summation minus one.

    Variant of Norm A where 1 is subtracted from the magnitude:

    - Same-sign collision: ``u + v - 1`` (generalised to multi-gene sum).
    - Opposite-sign collision: ``-(u + v - 1)``.
    - Occupied cell: ``0``.

    Described in Barricelli, 1962.
    """

    def propagate(self, index: int, state: np.ndarray) -> tuple[list[int], list[int]]:
        raise NotImplementedError("NormB is collision-only")

    def collide(self, inputs: np.ndarray, index: int, state: np.ndarray) -> int:
        if len(inputs) == 0:
            return 0
        if state[index] != 0:
            return 0
        total = int(np.sum(inputs)) - 1
        signs = np.sign(inputs)
        if np.all(signs == signs[0]):
            return total
        return -total


class NormC:
    """Norm C — Difference of colliding values.

    From Barricelli's 1962 paper.  For two colliding genes the result is
    the absolute difference ``|u - v|``.  For more than two colliders the
    operation is folded sequentially across all inputs.
    """

    def propagate(self, index: int, state: np.ndarray) -> tuple[list[int], list[int]]:
        raise NotImplementedError("NormC is collision-only")

    def collide(self, inputs: np.ndarray, index: int, state: np.ndarray) -> int:
        if len(inputs) == 0:
            return 0
        if len(inputs) == 1:
            return int(inputs[0])
        result = int(inputs[0])
        for val in inputs[1:]:
            result = abs(result - int(val))
        return result


class NormD:
    """Norm D — Neighbor-dependent collision rule.

    The most complex norm from Barricelli's 1962 paper:

    .. math::

        -X_{a,g-1} + 2 \\cdot X_{(a+X_{a,g-1}),g-1}

    where :math:`X_{a,g-1}` is the value at position *a* in the current
    (generation :math:`g-1`) state, and
    :math:`X_{(a+X_{a,g-1}),g-1}` is the value at the position offset by
    that amount.

    This norm makes the collision result depend on the local neighbourhood
    structure, producing more intricate evolutionary dynamics.
    """

    def propagate(self, index: int, state: np.ndarray) -> tuple[list[int], list[int]]:
        raise NotImplementedError("NormD is collision-only")

    def collide(self, inputs: np.ndarray, index: int, state: np.ndarray) -> int:
        if len(inputs) == 0:
            return 0
        x_a = int(state[index])
        target_idx = index + x_a
        if 0 <= target_idx < len(state):
            x_offset = int(state[target_idx])
            return -x_a + 2 * x_offset
        return 0


# ---------------------------------------------------------------------------
# Custom norms from the original notebook implementation
# ---------------------------------------------------------------------------

class SimpleCollision:
    """Simple collision rule from the original notebook.

    Computes the sum of colliding inputs minus ``(n - 1) * state[index]``.
    This penalises collisions in proportion to the pre-existing occupancy.
    """

    def propagate(self, index: int, state: np.ndarray) -> tuple[list[int], list[int]]:
        raise NotImplementedError("SimpleCollision is collision-only")

    def collide(self, inputs: np.ndarray, index: int, state: np.ndarray) -> int:
        if len(inputs) == 0:
            return 0
        return int(np.sum(inputs) - (len(inputs) - 1) * state[index])


class NoMutation:
    """No-mutation collision rule.

    If all colliding values are identical, that value is preserved.
    Otherwise the result is ``0``.
    """

    def propagate(self, index: int, state: np.ndarray) -> tuple[list[int], list[int]]:
        raise NotImplementedError("NoMutation is collision-only")

    def collide(self, inputs: np.ndarray, index: int, state: np.ndarray) -> int:
        if len(inputs) == 0:
            return 0
        first = int(inputs[0])
        for val in inputs[1:]:
            if int(val) != first:
                return 0
        return first


class RandomMutation:
    """Random mutation on collision.

    If all colliding values are identical, that value is preserved.
    Otherwise a random value in the inclusive range ``[-4, 4]`` is
    returned.

    Parameters
    ----------
    rng :
        Random number generator to use.  Defaults to
        ``numpy.random.default_rng()``.
    """

    def __init__(self, rng: Optional[np.random.Generator] = None) -> None:
        self.rng = rng or np.random.default_rng()

    def propagate(self, index: int, state: np.ndarray) -> tuple[list[int], list[int]]:
        raise NotImplementedError("RandomMutation is collision-only")

    def collide(self, inputs: np.ndarray, index: int, state: np.ndarray) -> int:
        if len(inputs) == 0:
            return 0
        if len(inputs) == 1:
            return int(inputs[0])
        first = int(inputs[0])
        for val in inputs[1:]:
            if int(val) != first:
                return int(self.rng.integers(-4, 5))
        return first


class SimpleMutation:
    """Neighbour-scanning mutation rule from the original notebook.

    When a collision of different values occurs, this norm scans left and
    right from *index* to find the nearest non-zero neighbours.  If the
    neighbours have opposite signs, the result is ``-(dl + dr)``; if they
    have the same sign, ``dl + dr``, where *dl* and *dr* are the distances
    to the left and right neighbours.  If no neighbour is found in either
    direction, the result is ``0``.
    """

    def propagate(self, index: int, state: np.ndarray) -> tuple[list[int], list[int]]:
        raise NotImplementedError("SimpleMutation is collision-only")

    def collide(self, inputs: np.ndarray, index: int, state: np.ndarray) -> int:
        if len(inputs) == 0:
            return 0
        if len(inputs) == 1:
            return int(inputs[0])

        first = int(inputs[0])
        mutate = False
        for val in inputs[1:]:
            if int(val) != first:
                mutate = True
                break

        if not mutate:
            return first

        # Scan left for nearest non-zero neighbour
        no_neighbor = False
        i = index
        dl = 0
        while not no_neighbor and state[i] == 0:
            i -= 1
            dl += 1
            if i < 0:
                no_neighbor = True

        # Scan right for nearest non-zero neighbour
        j = index
        dr = 0
        while not no_neighbor and state[j] == 0:
            j += 1
            dr += 1
            if j >= len(state):
                no_neighbor = True

        if no_neighbor:
            return 0

        if int(state[i]) * int(state[j]) < 0:
            return -dr - dl
        return dr + dl


class SplitMutation:
    """Hybrid mutation rule from the original notebook.

    Uses :class:`RandomMutation` in the central region of the world
    (between 3/8 and 5/8 of the array length) and :class:`SimpleMutation`
    elsewhere.
    """

    def __init__(self, rng: Optional[np.random.Generator] = None) -> None:
        self._random = RandomMutation(rng=rng)
        self._simple = SimpleMutation()

    def propagate(self, index: int, state: np.ndarray) -> tuple[list[int], list[int]]:
        raise NotImplementedError("SplitMutation is collision-only")

    def collide(self, inputs: np.ndarray, index: int, state: np.ndarray) -> int:
        lower = 3 * len(state) // 8
        upper = 5 * len(state) // 8
        if lower < index < upper:
            return self._random.collide(inputs, index, state)
        return self._simple.collide(inputs, index, state)


# ---------------------------------------------------------------------------
# Global default registry with all norms pre-registered
# ---------------------------------------------------------------------------

DEFAULT_REGISTRY = NormRegistry()
DEFAULT_REGISTRY.register("self_replicating", SelfReplicatingNumbers())
DEFAULT_REGISTRY.register("simple_symbiosis", SimpleSymbiosis())
DEFAULT_REGISTRY.register("norm_0", Norm0())
DEFAULT_REGISTRY.register("norm_a", NormA())
DEFAULT_REGISTRY.register("norm_b", NormB())
DEFAULT_REGISTRY.register("norm_c", NormC())
DEFAULT_REGISTRY.register("norm_d", NormD())
DEFAULT_REGISTRY.register("simple_collision", SimpleCollision())
DEFAULT_REGISTRY.register("no_mutation", NoMutation())
DEFAULT_REGISTRY.register("random_mutation", RandomMutation())
DEFAULT_REGISTRY.register("simple_mutation", SimpleMutation())
DEFAULT_REGISTRY.register("split_mutation", SplitMutation())
