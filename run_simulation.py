#!/usr/bin/env python3
import sys
sys.path.insert(0, '/var/home/a/code/Barricelli')

from barricelli.core.simulator import Simulator
from barricelli.config.models import Config
import matplotlib
matplotlib.use('Agg')

config = Config(
    world_size=128,
    gene_range=17,
    init_time_steps=256,
    init_range=(-1, 1),
    seed=42,
    propagation_norm="simple_symbiosis",
    collision_norm="simple_mutation",
)

print("Creating simulator...")
sim = Simulator(config=config)

print("Evolving for 200 generations...")
sim.evolve(n_time_steps=200)

print("Rendering...")
fig = sim.render(cmap_name="cool")

output_path = "/var/home/a/code/Barricelli/barricelli_output.png"
fig.savefig(output_path, dpi=100, bbox_inches='tight')
print(f"Saved visualization to {output_path}")

config2 = Config(
    world_size=128,
    gene_range=17,
    init_time_steps=256,
    init_range=(-1, 1),
    seed=42,
    propagation_norm="self_replicating",
    collision_norm="norm_a",
)

print("\nRunning with Norm A...")
sim2 = Simulator(config=config2)
sim2.evolve(n_time_steps=200)
fig2 = sim2.render(cmap_name="viridis")
output_path2 = "/var/home/a/code/Barricelli/barricelli_output_norm_a.png"
fig2.savefig(output_path2, dpi=100, bbox_inches='tight')
print(f"Saved Norm A visualization to {output_path2}")

print("\nDone!")
