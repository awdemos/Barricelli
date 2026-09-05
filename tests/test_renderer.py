"""Tests for barricelli.viz.renderer.Renderer."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.figure import Figure

from barricelli.viz.renderer import Renderer


class TestRenderer:
    def test_build_cmap_shape_and_transparent_center(self):
        renderer = Renderer(gene_range=17, gene_min=-8, gene_max=8)
        cmap = renderer._build_cmap("cool")
        assert cmap.shape == (17, 4)
        assert np.all(cmap[8] == 0)

    @pytest.mark.parametrize(
        "gene_range,gene_min,gene_max",
        [
            (15, -7, 7),
            (17, -8, 8),
            (19, -9, 9),
            (21, -10, 10),
        ],
    )
    def test_build_cmap_no_crash_various_gene_ranges(
        self, gene_range, gene_min, gene_max
    ):
        renderer = Renderer(gene_range=gene_range, gene_min=gene_min, gene_max=gene_max)
        cmap = renderer._build_cmap("viridis")
        assert cmap.shape == (gene_range, 4)

    def test_render_returns_figure(self):
        renderer = Renderer(gene_range=17, gene_min=-8, gene_max=8)
        history = np.zeros((5, 16), dtype=int)
        fig = renderer.render(history, cmap_name="cool")
        assert isinstance(fig, Figure)
        plt.close(fig)

    @pytest.mark.parametrize(
        "gene_range,gene_min,gene_max",
        [
            (15, -7, 7),
            (19, -9, 9),
        ],
    )
    def test_render_odd_gene_range_not_17(self, gene_range, gene_min, gene_max):
        renderer = Renderer(gene_range=gene_range, gene_min=gene_min, gene_max=gene_max)
        history = np.zeros((5, 16), dtype=int)
        fig = renderer.render(history, cmap_name="plasma")
        assert isinstance(fig, Figure)
        plt.close(fig)

    def test_history_to_image_maps_positive_max_value(self):
        # Regression: value gene_max should be colored, not left transparent.
        renderer = Renderer(gene_range=17, gene_min=-8, gene_max=8)
        history = np.full((1, 1), 8, dtype=int)
        image = renderer._history_to_image(history, cmap_name="cool")
        assert not np.all(image[0, 0, :3] == 0)
