"""Tests for barricelli.core.norms norm implementations."""

import numpy as np
import pytest

from barricelli.core.norms import (
    DEFAULT_REGISTRY,
    NormRegistry,
    SelfReplicatingNumbers,
    SimpleSymbiosis,
    Norm0,
    NormA,
    NormB,
    NormC,
    NormD,
    SimpleCollision,
    NoMutation,
    RandomMutation,
    SimpleMutation,
    SplitMutation,
)


class TestNormRegistry:
    def test_register_and_get(self):
        registry = NormRegistry()
        norm = Norm0()
        registry.register("test_norm", norm)
        assert registry.get("test_norm") is norm

    def test_get_raises_keyerror_with_message(self):
        registry = NormRegistry()
        with pytest.raises(KeyError, match="Unknown norm"):
            registry.get("missing")

    def test_list_sorted(self):
        registry = NormRegistry()
        registry.register("b", Norm0())
        registry.register("a", NormA())
        assert registry.list() == ["a", "b"]

    def test_contains(self):
        registry = NormRegistry()
        registry.register("x", Norm0())
        assert "x" in registry
        assert "y" not in registry

    def test_default_registry_has_all_norms(self):
        expected = [
            "self_replicating",
            "simple_symbiosis",
            "norm_0",
            "norm_a",
            "norm_b",
            "norm_c",
            "norm_d",
            "simple_collision",
            "no_mutation",
            "random_mutation",
            "simple_mutation",
            "split_mutation",
        ]
        for name in expected:
            assert name in DEFAULT_REGISTRY
        assert set(DEFAULT_REGISTRY.list()) == set(expected)


class TestSelfReplicatingNumbers:
    def test_propagate_positive(self):
        norm = SelfReplicatingNumbers()
        state = np.zeros(16, dtype=int)
        state[5] = 3
        indices, values = norm.propagate(5, state)
        assert indices == [5, 8]
        assert values == [3, 3]

    def test_propagate_negative(self):
        norm = SelfReplicatingNumbers()
        state = np.zeros(16, dtype=int)
        state[5] = -2
        indices, values = norm.propagate(5, state)
        assert indices == [5, 3]
        assert values == [-2, -2]

    def test_propagate_zero(self):
        norm = SelfReplicatingNumbers()
        state = np.zeros(16, dtype=int)
        indices, values = norm.propagate(5, state)
        assert indices == [5, 5]
        assert values == [0, 0]

    def test_propagate_out_of_bounds_not_filtered(self):
        # SelfReplicatingNumbers does not filter bounds; Barricelli does
        norm = SelfReplicatingNumbers()
        state = np.zeros(16, dtype=int)
        state[15] = 5
        indices, values = norm.propagate(15, state)
        assert indices == [15, 20]
        assert values == [5, 5]

    def test_collide_raises(self):
        norm = SelfReplicatingNumbers()
        with pytest.raises(NotImplementedError):
            norm.collide(np.array([]), 0, np.zeros(16))


class TestSimpleSymbiosis:
    def test_propagate_no_symbiosis(self):
        norm = SimpleSymbiosis()
        state = np.zeros(16, dtype=int)
        state[5] = 3
        indices, values = norm.propagate(5, state)
        assert indices == [8]
        assert values == [3]

    def test_propagate_with_symbiosis(self):
        norm = SimpleSymbiosis()
        state = np.zeros(16, dtype=int)
        state[5] = 3
        state[8] = 2
        indices, values = norm.propagate(5, state)
        assert indices == [8, 7]
        assert values == [3, 3]

    def test_propagate_out_of_bounds(self):
        norm = SimpleSymbiosis()
        state = np.zeros(16, dtype=int)
        state[15] = 3
        indices, values = norm.propagate(15, state)
        assert indices == []
        assert values == []

    def test_propagate_secondary_out_of_bounds(self):
        norm = SimpleSymbiosis()
        state = np.zeros(16, dtype=int)
        state[5] = 3
        state[8] = 10  # secondary would be 5 + 10 = 15, which is in bounds
        # Let me make it out of bounds
        state[5] = 3
        state[8] = 10  # 5 + 10 = 15, in bounds for size 16
        # Use a smaller array or different values
        state = np.zeros(10, dtype=int)
        state[5] = 3
        state[8] = 5  # 5 + 5 = 10, out of bounds for size 10
        indices, values = norm.propagate(5, state)
        assert indices == [8]
        assert values == [3]

    def test_collide_raises(self):
        norm = SimpleSymbiosis()
        with pytest.raises(NotImplementedError):
            norm.collide(np.array([]), 0, np.zeros(16))


class TestNorm0:
    def test_empty_inputs(self):
        norm = Norm0()
        assert norm.collide(np.array([]), 0, np.zeros(16)) == 0

    def test_single_input(self):
        norm = Norm0()
        assert norm.collide(np.array([5]), 0, np.zeros(16)) == 5

    def test_all_same(self):
        norm = Norm0()
        assert norm.collide(np.array([3, 3, 3]), 0, np.zeros(16)) == 3

    def test_all_different(self):
        norm = Norm0()
        assert norm.collide(np.array([3, 4]), 0, np.zeros(16)) == 0

    def test_propagate_raises(self):
        norm = Norm0()
        with pytest.raises(NotImplementedError):
            norm.propagate(0, np.zeros(16))


class TestNormA:
    def test_empty_inputs(self):
        norm = NormA()
        assert norm.collide(np.array([]), 0, np.zeros(16)) == 0

    def test_occupied_cell_returns_zero(self):
        norm = NormA()
        state = np.zeros(16, dtype=int)
        state[5] = 7
        assert norm.collide(np.array([1, 2]), 5, state) == 0

    def test_same_sign(self):
        norm = NormA()
        state = np.zeros(16, dtype=int)
        assert norm.collide(np.array([2, 3]), 0, state) == 5

    def test_opposite_sign(self):
        norm = NormA()
        state = np.zeros(16, dtype=int)
        # total = -1, signs differ, return -(-1) = 1
        assert norm.collide(np.array([2, -3]), 0, state) == 1

    def test_single_input(self):
        norm = NormA()
        state = np.zeros(16, dtype=int)
        assert norm.collide(np.array([5]), 0, state) == 5

    def test_all_negative_same_sign(self):
        norm = NormA()
        state = np.zeros(16, dtype=int)
        assert norm.collide(np.array([-2, -3]), 0, state) == -5


class TestNormB:
    def test_empty_inputs(self):
        norm = NormB()
        assert norm.collide(np.array([]), 0, np.zeros(16)) == 0

    def test_occupied_cell_returns_zero(self):
        norm = NormB()
        state = np.zeros(16, dtype=int)
        state[5] = 7
        assert norm.collide(np.array([1, 2]), 5, state) == 0

    def test_same_sign(self):
        norm = NormB()
        state = np.zeros(16, dtype=int)
        # 2 + 3 - 1 = 4
        assert norm.collide(np.array([2, 3]), 0, state) == 4

    def test_opposite_sign(self):
        norm = NormB()
        state = np.zeros(16, dtype=int)
        # 2 + (-3) - 1 = -2, opposite signs so return -(-2) = 2
        assert norm.collide(np.array([2, -3]), 0, state) == 2

    def test_single_input(self):
        norm = NormB()
        state = np.zeros(16, dtype=int)
        # 5 - 1 = 4, single input is same sign trivially
        assert norm.collide(np.array([5]), 0, state) == 4


class TestNormC:
    def test_empty_inputs(self):
        norm = NormC()
        assert norm.collide(np.array([]), 0, np.zeros(16)) == 0

    def test_single_input(self):
        norm = NormC()
        assert norm.collide(np.array([5]), 0, np.zeros(16)) == 5

    def test_two_inputs(self):
        norm = NormC()
        assert norm.collide(np.array([7, 3]), 0, np.zeros(16)) == 4

    def test_three_inputs(self):
        norm = NormC()
        # abs(abs(7 - 3) - 5) = abs(4 - 5) = 1
        assert norm.collide(np.array([7, 3, 5]), 0, np.zeros(16)) == 1

    def test_all_same(self):
        norm = NormC()
        assert norm.collide(np.array([5, 5, 5]), 0, np.zeros(16)) == 5


class TestNormD:
    def test_empty_inputs(self):
        norm = NormD()
        assert norm.collide(np.array([]), 0, np.zeros(16)) == 0

    def test_basic(self):
        norm = NormD()
        state = np.zeros(16, dtype=int)
        state[5] = 2
        state[7] = 3  # 5 + 2 = 7
        # -2 + 2 * 3 = 4
        assert norm.collide(np.array([1]), 5, state) == 4

    def test_out_of_bounds(self):
        norm = NormD()
        state = np.zeros(16, dtype=int)
        state[14] = 5  # 14 + 5 = 19, out of bounds
        assert norm.collide(np.array([1]), 14, state) == 0

    def test_zero_value(self):
        norm = NormD()
        state = np.zeros(16, dtype=int)
        # state[5] = 0, so target_idx = 5 + 0 = 5, state[5] = 0
        assert norm.collide(np.array([1]), 5, state) == -0 + 2 * 0


class TestSimpleCollision:
    def test_empty(self):
        norm = SimpleCollision()
        assert norm.collide(np.array([]), 0, np.zeros(16)) == 0

    def test_basic(self):
        norm = SimpleCollision()
        state = np.zeros(16, dtype=int)
        state[5] = 3
        # sum([1, 2]) - (2 - 1) * 3 = 3 - 3 = 0
        assert norm.collide(np.array([1, 2]), 5, state) == 0

    def test_single(self):
        norm = SimpleCollision()
        state = np.zeros(16, dtype=int)
        state[5] = 3
        # sum([5]) - (1 - 1) * 3 = 5
        assert norm.collide(np.array([5]), 5, state) == 5

    def test_all_same(self):
        norm = SimpleCollision()
        state = np.zeros(16, dtype=int)
        # sum([2, 2, 2]) - (3 - 1) * 0 = 6
        assert norm.collide(np.array([2, 2, 2]), 0, state) == 6


class TestNoMutation:
    def test_empty(self):
        norm = NoMutation()
        assert norm.collide(np.array([]), 0, np.zeros(16)) == 0

    def test_all_same(self):
        norm = NoMutation()
        assert norm.collide(np.array([5, 5, 5]), 0, np.zeros(16)) == 5

    def test_all_different(self):
        norm = NoMutation()
        assert norm.collide(np.array([5, 6]), 0, np.zeros(16)) == 0

    def test_single(self):
        norm = NoMutation()
        assert norm.collide(np.array([7]), 0, np.zeros(16)) == 7


class TestRandomMutation:
    def test_empty(self):
        norm = RandomMutation()
        assert norm.collide(np.array([]), 0, np.zeros(16)) == 0

    def test_single(self):
        norm = RandomMutation()
        assert norm.collide(np.array([5]), 0, np.zeros(16)) == 5

    def test_all_same(self):
        norm = RandomMutation()
        assert norm.collide(np.array([5, 5, 5]), 0, np.zeros(16)) == 5

    def test_mutation_deterministic_with_injected_rng(self):
        rng = np.random.default_rng(42)
        norm = RandomMutation(rng=rng)
        result = norm.collide(np.array([1, 2]), 0, np.zeros(16))
        assert -4 <= result <= 4

        rng2 = np.random.default_rng(42)
        norm2 = RandomMutation(rng=rng2)
        result2 = norm2.collide(np.array([1, 2]), 0, np.zeros(16))
        assert result == result2

    def test_mutation_range(self):
        rng = np.random.default_rng(123)
        norm = RandomMutation(rng=rng)
        results = [norm.collide(np.array([1, 2]), 0, np.zeros(16)) for _ in range(100)]
        assert all(-4 <= r <= 4 for r in results)

    def test_different_values_trigger_mutation(self):
        rng = np.random.default_rng(0)
        norm = RandomMutation(rng=rng)
        # Different values should trigger random mutation
        result = norm.collide(np.array([1, 2, 3]), 0, np.zeros(16))
        assert result != 1


class TestSimpleMutation:
    def test_empty(self):
        norm = SimpleMutation()
        assert norm.collide(np.array([]), 0, np.zeros(16)) == 0

    def test_single(self):
        norm = SimpleMutation()
        assert norm.collide(np.array([5]), 0, np.zeros(16)) == 5

    def test_all_same_no_mutation(self):
        norm = SimpleMutation()
        assert norm.collide(np.array([5, 5]), 0, np.zeros(16)) == 5

    def test_mutation_opposite_signs(self):
        norm = SimpleMutation()
        state = np.zeros(16, dtype=int)
        state[3] = -1
        state[7] = 1
        # collision at index 5
        # dl = 2 (5->3), dr = 2 (5->7)
        # opposite signs: -(2+2) = -4
        assert norm.collide(np.array([1, 2]), 5, state) == -4

    def test_mutation_same_signs(self):
        norm = SimpleMutation()
        state = np.zeros(16, dtype=int)
        state[3] = 1
        state[7] = 1
        # same signs: 2+2 = 4
        assert norm.collide(np.array([1, 2]), 5, state) == 4

    def test_mutation_no_neighbor(self):
        norm = SimpleMutation()
        state = np.zeros(16, dtype=int)
        assert norm.collide(np.array([1, 2]), 5, state) == 0

    def test_mutation_neighbor_at_edge(self):
        norm = SimpleMutation()
        state = np.zeros(16, dtype=int)
        state[0] = 1
        state[15] = -1
        # collision at index 5
        # dl = 5 (5->0), dr = 10 (5->15)
        assert norm.collide(np.array([1, 2]), 5, state) == -(5 + 10)


class TestSplitMutation:
    def test_uses_random_in_center(self):
        rng = np.random.default_rng(42)
        norm = SplitMutation(rng=rng)
        state = np.zeros(16, dtype=int)
        # For size 16: lower = 6, upper = 10
        # index 8 is in center region
        result = norm.collide(np.array([1, 2]), 8, state)
        assert -4 <= result <= 4

    def test_uses_simple_outside_center(self):
        norm = SplitMutation()
        state = np.zeros(16, dtype=int)
        state[1] = -1
        state[3] = 1
        # For size 16: lower = 6, upper = 10
        # index 2 is outside center
        result = norm.collide(np.array([1, 2]), 2, state)
        # dl=1, dr=1, opposite signs -> -2
        assert result == -2

    def test_boundary_exactly_lower(self):
        norm = SplitMutation()
        state = np.zeros(16, dtype=int)
        state[4] = 1
        state[7] = -1
        # index 6 is exactly lower boundary (not in center)
        result = norm.collide(np.array([1, 2]), 6, state)
        assert result == -(2 + 1)  # uses SimpleMutation

    def test_boundary_exactly_upper(self):
        norm = SplitMutation()
        state = np.zeros(16, dtype=int)
        state[8] = 1
        state[12] = -1
        # index 10 is exactly upper boundary (not in center)
        result = norm.collide(np.array([1, 2]), 10, state)
        assert result == -(2 + 2)  # uses SimpleMutation

    def test_empty(self):
        norm = SplitMutation()
        assert norm.collide(np.array([]), 0, np.zeros(16)) == 0
