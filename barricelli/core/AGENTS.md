# barricelli/core KNOWLEDGE BASE

**Generated:** 2026-05-24

## OVERVIEW

Simulation engine, history buffer, and norm registry.

## WHERE TO LOOK

| Task | File | Symbol |
|------|------|--------|
| Run evolution loop | `simulator.py` | `Barricelli.evolve()` |
| Streaming evolution | `simulator.py` | `Barricelli.evolve_generator()` |
| Collision table | `simulator.py` | `_build_collision_table()` |
| Collision resolution | `simulator.py` | `_resolve_collisions()` |
| Add custom norm | `norms.py` | Implement `Norm` protocol |
| List available norms | `norms.py` | `DEFAULT_REGISTRY.list()` |
| Resize history | `history.py` | `HistoryBuffer.append()` |
| Access history | `history.py` | `HistoryBuffer.buffer` property |

## CONVENTIONS

- **Propagation-only norms**: Raise `NotImplementedError` on `collide()`
- **Collision-only norms**: Raise `NotImplementedError` on `propagate()`
- **Bounds filtering**: `Barricelli` filters out-of-bounds indices; norms do not
- **Zero suppression**: Values of `0` are filtered before entering collision table

## ANTI-PATTERNS

- **Do NOT** call `Barricelli` constructor with string norm names — use `Simulator` for that
- **Do NOT** modify `HistoryBuffer._buffer` shape directly — use `append()` which handles resize
- **Do NOT** forget `int()` casts in norm `collide()` — numpy scalars can leak through
