"""Matplotlib-based renderer for Barricelli simulation history."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure


class Renderer:
    """Renders Barricelli simulation history as a matplotlib Figure.

    Parameters
    ----------
    gene_range : int
        Number of possible genes in the ecosystem.
    gene_min : int
        Minimum gene value.
    gene_max : int
        Maximum gene value.
    figsize : tuple[float, float], optional
        Figure size in inches. Default is (20.48, 20.48).
    """

    def __init__(
        self,
        gene_range: int,
        gene_min: int,
        gene_max: int,
        figsize: tuple[float, float] = (20.48, 20.48),
    ):
        self.gene_range = gene_range
        self.gene_min = gene_min
        self.gene_max = gene_max
        self.figsize = figsize

    def _build_cmap(self, cmap_name: str) -> np.ndarray:
        """Build RGBA colormap array mapping gene values to colors.

        Reproduces the colormap construction from the original notebook:
        - Creates a gene_range x 4 RGBA array
        - Symmetrically assigns colors from the center of the matplotlib colormap
        - Leaves the center index (value 0) as transparent black
        """
        cmap = np.zeros((self.gene_range, 4))
        # Get the matplotlib colormap function
        cm_func = getattr(plt.cm, cmap_name)

        # The original notebook uses a slice from the middle of the colormap.
        # For gene_max=8 this reproduces the exact original slice;
        # for any odd gene_range the slice is extended to have length gene_max
        # so both the negative and positive halves of the cmap can be filled.
        full_range = cm_func(np.linspace(0, 1, self.gene_max * 2))
        start = self.gene_max // 2
        middle_slice = full_range[start : start + self.gene_max]

        cmap[: self.gene_max, :] = middle_slice
        cmap[(self.gene_max + 1) :, :] = middle_slice

        return cmap

    def _history_to_image(self, history: np.ndarray, cmap_name: str) -> np.ndarray:
        """Convert history array to RGBA image array."""
        cmap = self._build_cmap(cmap_name)
        # history_image shape: (time_steps, world_size, 4)
        history_image = np.zeros(history.shape + (4,))

        # Map each gene value to its color. Values range from gene_min to
        # gene_max inclusive; the center index (value 0) is left transparent.
        for i, j in enumerate(range(self.gene_min, self.gene_max + 1)):
            history_image[history == j, :] = cmap[i, :]

        return history_image

    def render(
        self,
        history: np.ndarray,
        cmap_name: str = "cool",
    ) -> Figure:
        """Render the simulation history as a matplotlib Figure.

        Parameters
        ----------
        history : np.ndarray
            2D array of shape (time_steps, world_size) containing gene values.
        cmap_name : str, optional
            Name of the matplotlib colormap to use. Default is 'cool'.

        Returns
        -------
        Figure
            A matplotlib Figure containing the rendered image.
        """
        history_image = self._history_to_image(history, cmap_name)

        fig, ax = plt.subplots(1, 1, figsize=self.figsize)
        ax.imshow(history_image)
        ax.set_aspect(1.0)
        ax.set_axis_off()

        return fig
