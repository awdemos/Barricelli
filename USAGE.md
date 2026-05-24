# Usage Guide

Quick start and API reference for running Barricelli simulations.

## Prerequisites

```bash
pip install numpy matplotlib
```

## Quick Start

```python
from barricelli.core.simulator import Simulator
from barricelli.config.models import Config

config = Config(
    world_size=512,
    gene_range=17,
    seed=42,
    propagation_norm="simple_symbiosis",
    collision_norm="simple_mutation",
)

sim = Simulator(config=config)
sim.evolve(n_time_steps=500)
fig = sim.render(cmap_name="cool")
fig.savefig("output.png", dpi=100, bbox_inches="tight")
```

## Configuration

All simulation parameters are set through `Config`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `world_size` | 512 | Number of cells in the 1-D ecosystem |
| `gene_range` | 17 | Number of possible gene values (auto-corrected to odd) |
| `init_time_steps` | 1024 | Initial history buffer size |
| `init_range` | (-1, 1) | Inclusive range for random initialization |
| `seed` | None | Random seed for reproducibility |
| `propagation_norm` | "simple_symbiosis" | How genes reproduce |
| `collision_norm` | "simple_mutation" | How collisions are resolved |
| `init_state` | None | Optional explicit initial state (numpy array) |

## Available Norms

Propagation norms (how genes spread):
- `self_replicating` — Gene at position i copies to i + value
- `simple_symbiosis` — Chain reaction: landing on occupied cell triggers secondary replication

Collision norms (how conflicts resolve):
- `simple_collision` — Sum minus pre-existing occupancy penalty
- `no_mutation` — All same = preserve; different = 0
- `random_mutation` — All same = preserve; different = random value in [-4, 4]
- `simple_mutation` — Neighbour-scanning: uses nearest non-zero neighbours
- `split_mutation` — Random mutation in center region, simple mutation elsewhere

Historical norms from Barricelli 1962:
- `norm_0` — Annihilation: different genes → 0
- `norm_a` — Signed summation with occupation check
- `norm_b` — Signed summation minus one
- `norm_c` — Absolute difference of colliding values
- `norm_d` — Neighbor-dependent collision rule

List all available norms:

```python
from barricelli.core.norms import DEFAULT_REGISTRY
print(DEFAULT_REGISTRY.list())
```

## Reproducibility

Set `seed` in Config for deterministic runs:

```python
config = Config(world_size=128, seed=12345)
sim = Simulator(config=config)
sim.evolve(200)
```

Same seed + same norms = identical output every time.

## Custom Norms

Implement the `Norm` protocol:

```python
from barricelli.core.norms import NormRegistry
import numpy as np

class MyNorm:
    def propagate(self, index, state):
        value = int(state[index])
        return [index + value], [value]

    def collide(self, inputs, index, state):
        return int(np.sum(inputs)) if len(inputs) > 0 else 0

registry = NormRegistry()
registry.register("my_norm", MyNorm())

# Use with Barricelli class directly
from barricelli.core.simulator import Barricelli
sim = Barricelli(
    world_size=128,
    gene_range=17,
    propagation_rule=MyNorm().propagate,
    collision_rule=MyNorm().collide,
)
```

## Visualization

The `render()` method returns a matplotlib Figure:

```python
fig = sim.render(cmap_name="viridis")
fig.savefig("output.png", dpi=150)
```

Available colormaps: any matplotlib colormap (`cool`, `viridis`, `plasma`, `magma`, etc.)

## Low-Level API

For full control, use `Barricelli` directly instead of `Simulator`:

```python
from barricelli.core.simulator import Barricelli

sim = Barricelli(
    world_size=256,
    gene_range=17,
    propagation_rule=my_propagation_func,
    collision_rule=my_collision_func,
)
sim.evolve(100)
history = sim.get_history_array()  # shape: (time_steps, world_size)
```

## Streaming Evolution

Process generations incrementally without storing all history:

```python
for generation in sim.evolve_generator(n_time_steps=100):
    print(f"Generation shape: {generation.shape}")
```

## Command-Line Example

```bash
python run_simulation.py
```

See `run_simulation.py` for a complete working example with multiple norm combinations.
