# PROJECT KNOWLEDGE BASE

**Generated:** 2026-05-24
**Commit:** 071f774
**Branch:** master

## OVERVIEW

Barricelli's Evolutionary Universe Simulator. Python package implementing Nils Aall Barricelli's 1962 numerical evolution theories as a 1-D cellular automaton with configurable propagation and collision rules (norms). NumPy for simulation, matplotlib for visualization.

## STRUCTURE

```
.
├── barricelli/         # Main package
│   ├── core/           # Simulation engine + norms
│   ├── config/         # Config dataclass
│   └── viz/            # Matplotlib renderer
├── tests/              # pytest suite
├── Barricelli.ipynb    # Legacy notebook (historical)
├── run_simulation.py   # Working example
└── USAGE.md            # API reference
```

## WHERE TO LOOK

| Task | Location | Notes |
|------|----------|-------|
| Run simulation | `run_simulation.py` | Copy/adapt this |
| Configure sim | `barricelli/config/models.py` | `Config` dataclass |
| Custom norms | `barricelli/core/norms.py` | Implement `Norm` protocol |
| Low-level API | `barricelli/core/simulator.py` | `Barricelli` class |
| High-level API | `barricelli/core/simulator.py` | `Simulator` class |
| Visualization | `barricelli/viz/renderer.py` | `Renderer` class |
| Tests | `tests/test_*.py` | 110 tests, pytest |

## CODE MAP

| Symbol | Type | Location | Role |
|--------|------|----------|------|
| `Simulator` | class | `core/simulator.py:241` | High-level API: Config + Barricelli + Renderer |
| `Barricelli` | class | `core/simulator.py:34` | Core engine: evolve, collision table, history |
| `Config` | dataclass | `config/models.py:10` | Simulation parameters + validation |
| `HistoryBuffer` | class | `core/history.py:7` | Resizable 2D numpy array for time-series |
| `Renderer` | class | `viz/renderer.py:10` | Matplotlib figure from history array |
| `Norm` | Protocol | `core/norms.py:22` | Interface: `propagate()` + `collide()` |
| `NormRegistry` | class | `core/norms.py:67` | Name → Norm lookup |
| `DEFAULT_REGISTRY` | instance | `core/norms.py:447` | 12 pre-registered norms |

## CONVENTIONS

- **Type hints**: Full annotations on public APIs; `from __future__ import annotations` in every module
- **Docstrings**: NumPy-style (Parameters/Returns/Raises)
- **Imports**: Absolute within package; lazy imports inside methods to avoid circular deps (e.g. `Simulator.render()` imports `Renderer` locally)
- **Gene range**: Always odd; even inputs auto-corrected to +1 so zero is valid
- **Modulo wrap**: `((raw - gene_min) % gene_range) + gene_min` keeps values in range
- **Random**: `np.random.seed()` in `Config.__post_init__` for reproducibility; some norms accept `rng: np.random.Generator`

## ANTI-PATTERNS (THIS PROJECT)

- **Do NOT** use global `np.random` in norms that need seeding — pass `rng` parameter
- **Do NOT** mutate `history.buffer` directly — use `append()`, `initialize()`
- **Do NOT** assume propagation rules filter bounds — `Barricelli._build_collision_table` does that
- **Do NOT** create even `gene_range` — `Config` auto-corrects but `Barricelli` uses input value for min/max
- **Do NOT** rely on `__init__.py` files — they are all empty; imports go through full paths

## COMMANDS

```bash
# Run tests
pytest

# Run example
python run_simulation.py

# Install deps
pip install numpy matplotlib pytest
```

## NOTES

- `Barricelli.ipynb` is the original monolith (historical reference only)
- `split_mutation` uses hardcoded region boundaries (`3/8` to `5/8` of world size)
- `Renderer._build_cmap` reproduces original notebook colormap slicing logic exactly
- `RandomMutation` hardcodes range `[-4, 4]` regardless of `gene_range`
- `Barricelli.gene_min/gene_max` use the *input* `gene_range`, not the auto-corrected one

## Deployment

No Dagger module or recognized deployment configuration was found.

General redeploy process:

1. Commit and push changes to the default branch.
2. Trigger the relevant CI/CD pipeline or run the documented deploy command.
3. If the project is served via GitHub Pages, the site redeploys automatically after the push.

## CI policy

Never use GitHub Actions in this project. Do not create or commit `.github/workflows/` files, ever. If automation is needed, run it locally.
