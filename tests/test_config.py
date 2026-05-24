"""Tests for barricelli.config.models.Config."""

import numpy as np
import pytest

from barricelli.config.models import Config


class TestConfigDefaults:
    def test_default_values(self):
        c = Config()
        assert c.world_size == 512
        assert c.gene_range == 17
        assert c.init_time_steps == 1024
        assert c.init_state is None
        assert c.init_range == (-1, 1)
        assert c.seed is None
        assert c.propagation_norm == "simple_symbiosis"
        assert c.collision_norm == "simple_mutation"


class TestConfigValidation:
    def test_gene_range_odd_unchanged(self):
        c = Config(gene_range=15)
        assert c.gene_range == 15

    def test_gene_range_even_auto_corrected(self):
        c = Config(gene_range=16)
        assert c.gene_range == 17

    def test_init_state_length_validation(self):
        with pytest.raises(ValueError, match="init_state length"):
            Config(world_size=16, init_state=np.zeros(8))

    def test_init_state_valid(self):
        c = Config(world_size=16, init_state=np.zeros(16))
        assert c.init_state is not None
        np.testing.assert_array_equal(c.init_state, np.zeros(16))

    def test_init_range_validation_single(self):
        with pytest.raises(ValueError, match="init_range must have exactly 2 elements"):
            Config(init_range=(1,))

    def test_init_range_validation_three(self):
        with pytest.raises(ValueError, match="init_range must have exactly 2 elements"):
            Config(init_range=(1, 2, 3))

    def test_init_range_valid(self):
        c = Config(init_range=(-5, 5))
        assert c.init_range == (-5, 5)


class TestConfigGeneRange:
    def test_get_gene_min(self):
        c = Config(gene_range=17)
        assert c.get_gene_min() == -(17 // 2)
        assert c.get_gene_min() == -8

    def test_get_gene_max(self):
        c = Config(gene_range=17)
        assert c.get_gene_max() == 17 // 2
        assert c.get_gene_max() == 8

    def test_get_gene_methods_after_auto_correction(self):
        c = Config(gene_range=16)
        assert c.gene_range == 17
        assert c.get_gene_min() == -8
        assert c.get_gene_max() == 8


class TestConfigSeed:
    def test_seed_storage(self):
        c = Config(seed=42)
        assert c.seed == 42

    def test_seed_none(self):
        c = Config(seed=None)
        assert c.seed is None

    def test_seed_sets_global_random_state(self):
        # Config.__post_init__ currently calls np.random.seed(self.seed)
        # This test documents that behavior.
        np.random.seed(0)
        c = Config(seed=42)
        r1 = np.random.randint(0, 1000000)
        np.random.seed(42)
        r2 = np.random.randint(0, 1000000)
        assert r1 == r2
