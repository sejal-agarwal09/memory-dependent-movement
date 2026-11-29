
import matplotlib.pyplot as plt

from environment import Environment
from movement import Organism, MemoryField


# Create the environment
environment = Environment()

environment.add_source(25, 30, 10, 12)
environment.add_source(75, 70, 15, 18)


# Create the organism and memory system
organism = Organism(10, 10)

memory = MemoryField(
    environment,
    retention=0.95
)


# Run the simulation
for _ in range(200):
    organism.memory_guided_move(
        environment,
        memory,
        memory_strength=0.5
    )


# Extract trajectory
positions = organism.position_history

x_positions = [p[0] for p in positions]
y_positions = [p[1] for p in positions]


# Plot the results
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].imshow(
    environment.concentration,
    extent=[0, 100, 0, 100],
    origin="lower",
    cmap="viridis"
)

axes[0].plot(
    x_positions,
    y_positions,
    color="red",
    linewidth=1
)

axes[0].set_title("Memory-Dependent Movement")
axes[0].set_xlabel("X position")
axes[0].set_ylabel("Y position")


axes[1].imshow(
    memory.memory,
    extent=[0, 100, 0, 100],
    origin="lower",
    cmap="magma"
)

axes[1].set_title("Spatial Memory Field")
axes[1].set_xlabel("X position")
axes[1].set_ylabel("Y position")


plt.tight_layout()
plt.show()
