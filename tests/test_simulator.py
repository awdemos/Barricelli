"""Tests for barricelli.core.simulator.Barricelli and Simulator."""

import numpy as np
import pytest
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from barricelli.core.simulator import Barricelli, Simulator
from barricelli.core.norms import (
    DEFAULT_REGISTRY,
    SelfReplicatingNumbers,
    NoMutation,
    SimpleSymbiosis,
    SimpleMutation,
)
from barricelli.config.models import Config


@pytest.fixture
def propagation_rule():
    return SelfReplicatingNumbers().propagate


@pytest.fixture
def collision_rule():
    return NoMutation().collide


class TestBarricelli:
    def test_init_custom_state(self, propagation_rule, collision_rule):
        state = np.arange(16)
        sim = Barricelli(
            world_size=16,
            gene_range=17,
            propagation_rule=propagation_rule,
            collision_rule=collision_rule,
            init_state=state,
        )
        np.testing.assert_array_equal(sim.current_state(), state)
        np.testing.assert_array_equal(sim.init_state, state)

    def test_init_random_state_with_seed(self, propagation_rule, collision_rule):
        np.random.seed(42)
        sim1 = Barricelli(
            world_size=16,
            gene_range=17,
            propagation_rule=propagation_rule,
            collision_rule=collision_rule,
            init_range=(-1, 1),
        )
        state1 = sim1.current_state().copy()

        np.random.seed(42)
        sim2 = Barricelli(
            world_size=16,
            gene_range=17,
            propagation_rule=propagation_rule,
            collision_rule=collision_rule,
            init_range=(-1, 1),
        )
        state2 = sim2.current_state().copy()

        np.testing.assert_array_equal(state1, state2)

    def test_init_gene_range_even_corrected(self, propagation_rule, collision_rule):
        sim = Barricelli(
            world_size=16,
            gene_range=16,
            propagation_rule=propagation_rule,
            collision_rule=collision_rule,
            init_state=np.zeros(16),
        )
        assert sim.gene_range == 17
        assert sim.gene_min == -(16 // 2)  # Barricelli uses input gene_range for min/max
        assert sim.gene_max == 16 // 2

    def test_evolve_advances_time_step(self, propagation_rule, collision_rule):
        sim = Barricelli(
            world_size=16,
            gene_range=17,
            propagation_rule=propagation_rule,
            collision_rule=collision_rule,
            init_state=np.zeros(16),
        )
        assert sim.history.time_step == 0
        sim.evolve(1)
        assert sim.history.time_step == 1
        sim.evolve(3)
        assert sim.history.time_step == 4

    def test_current_state_returns_correct_shape(self, propagation_rule, collision_rule):
        sim = Barricelli(
            world_size=16,
            gene_range=17,
            propagation_rule=propagation_rule,
            collision_rule=collision_rule,
            init_state=np.zeros(16),
        )
        assert sim.current_state().shape == (16,)
        sim.evolve(1)
        assert sim.current_state().shape == (16,)

    def test_history_buffer_grows(self, propagation_rule, collision_rule):
        sim = Barricelli(
            world_size=16,
            gene_range=17,
            propagation_rule=propagation_rule,
            collision_rule=collision_rule,
            init_time_steps=2,
            init_state=np.zeros(16),
        )
        assert sim.history.shape[0] == 2
        sim.evolve(3)
        assert sim.history.shape[0] >= 4
        assert sim.history.time_step == 3

    def test_deterministic_with_same_seed(self, propagation_rule, collision_rule):
        np.random.seed(123)
        sim1 = Barricelli(
            world_size=16,
            gene_range=17,
            propagation_rule=propagation_rule,
            collision_rule=collision_rule,
            init_range=(-1, 1),
        )
        sim1.evolve(5)
        state1 = sim1.current_state().copy()

        np.random.seed(123)
        sim2 = Barricelli(
            world_size=16,
            gene_range=17,
            propagation_rule=propagation_rule,
            collision_rule=collision_rule,
            init_range=(-1, 1),
        )
        sim2.evolve(5)
        state2 = sim2.current_state().copy()

        np.testing.assert_array_equal(state1, state2)

    def test_integration_with_registry(self):
        propagation = DEFAULT_REGISTRY.get("self_replicating").propagate
        collision = DEFAULT_REGISTRY.get("no_mutation").collide
        sim = Barricelli(
            world_size=16,
            gene_range=17,
            propagation_rule=propagation,
            collision_rule=collision,
            init_state=np.zeros(16),
        )
        sim.evolve(2)
        assert sim.history.time_step == 2
        assert sim.current_state().shape == (16,)

    def test_evolve_generator(self, propagation_rule, collision_rule):
        sim = Barricelli(
            world_size=16,
            gene_range=17,
            propagation_rule=propagation_rule,
            collision_rule=collision_rule,
            init_state=np.zeros(16),
        )
        states = list(sim.evolve_generator(3))
        assert len(states) == 3
        assert sim.history.time_step == 3
        for s in states:
            assert s.shape == (16,)

    def test_get_history_array(self, propagation_rule, collision_rule):
        sim = Barricelli(
            world_size=16,
            gene_range=17,
            propagation_rule=propagation_rule,
            collision_rule=collision_rule,
            init_state=np.zeros(16),
        )
        sim.evolve(3)
        hist = sim.get_history_array()
        assert hist.shape == (4, 16)  # initial + 3 steps
        np.testing.assert_array_equal(hist[-1], sim.current_state())


class TestSimulator:
    def test_init_default(self):
        sim = Simulator()
        assert sim.config.world_size == 512
        assert sim.config.propagation_norm == "simple_symbiosis"
        assert sim.config.collision_norm == "simple_mutation"
        assert sim.current_state().shape == (512,)

    def test_init_custom_config(self):
        config = Config(
            world_size=16,
            gene_range=17,
            propagation_norm="self_replicating",
            collision_norm="no_mutation",
            init_state=np.zeros(16),
        )
        sim = Simulator(config=config)
        assert sim.config.world_size == 16
        assert sim.current_state().shape == (16,)

    def test_evolve_advances(self):
        config = Config(
            world_size=16,
            gene_range=17,
            init_state=np.zeros(16),
        )
        sim = Simulator(config=config)
        assert sim.history.time_step == 0
        sim.evolve(3)
        assert sim.history.time_step == 3

    def test_current_state(self):
        config = Config(
            world_size=16,
            gene_range=17,
            init_state=np.zeros(16),
        )
        sim = Simulator(config=config)
        assert sim.current_state().shape == (16,)
        assert np.all(sim.current_state() == 0)

    def test_deterministic_with_same_seed(self):
        config1 = Config(world_size=16, gene_range=17, seed=42)
        sim1 = Simulator(config=config1)
        sim1.evolve(5)

        config2 = Config(world_size=16, gene_range=17, seed=42)
        sim2 = Simulator(config=config2)
        sim2.evolve(5)

        np.testing.assert_array_equal(sim1.current_state(), sim2.current_state())
        np.testing.assert_array_equal(sim1.history.buffer[:6], sim2.history.buffer[:6])

    def test_render_returns_figure(self):
        config = Config(
            world_size=16,
            gene_range=17,
            init_state=np.zeros(16),
        )
        sim = Simulator(config=config)
        sim.evolve(3)
        fig = sim.render()
        assert isinstance(fig, Figure)
        plt.close(fig)

    def test_render_custom_cmap(self):
        config = Config(
            world_size=16,
            gene_range=17,
            init_state=np.zeros(16),
        )
        sim = Simulator(config=config)
        sim.evolve(2)
        fig = sim.render(cmap_name="viridis")
        assert isinstance(fig, Figure)
        plt.close(fig)

    def test_history_property(self):
        config = Config(
            world_size=16,
            gene_range=17,
            init_state=np.zeros(16),
        )
        sim = Simulator(config=config)
        from barricelli.core.history import HistoryBuffer
        assert isinstance(sim.history, HistoryBuffer)
