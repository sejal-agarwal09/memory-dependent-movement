import numpy as np
import matplotlib.pyplot as plt

from environment import Environment
from movement import Organism, MemoryField


def simulate(strength, retention, seed=0, num_steps=200):
    np.random.seed(seed)

    environment = Environment()
    environment.add_source(25, 30, 10, 12)
    environment.add_source(75, 70, 15, 18)

    organism = Organism(10, 10)

    memory = MemoryField(
        environment,
        retention=retention,
        spread=3.0
    )

    for _ in range(num_steps):
        organism.memory_guided_move(
            environment,
            memory,
            memory_strength=strength
        )

    return environment, np.array(organism.position_history)


if __name__ == "__main__":

    conditions = [
        (0.0, 0.9, "No memory"),
        (0.5, 0.9, "Moderate memory"),
        (1.0, 0.99, "Strong, persistent memory")
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    for ax, (strength, retention, label) in zip(axes, conditions):

        environment, positions = simulate(
            strength,
            retention
        )

        ax.contourf(
            environment.X,
            environment.Y,
            environment.concentration,
            levels=20,
            cmap="viridis"
        )

        ax.plot(
            positions[:, 0],
            positions[:, 1],
            linewidth=0.8
        )

        ax.scatter(
            positions[0, 0],
            positions[0, 1],
            marker="o",
            label="Start"
        )

        ax.scatter(
            positions[-1, 0],
            positions[-1, 1],
            marker="x",
            label="End"
        )

        ax.set_title(label)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_xlabel("X position")
        ax.set_ylabel("Y position")
        ax.legend()

    plt.tight_layout()
    plt.savefig(
        "results/figures/trajectory_comparison.png",
        dpi=300
    )
    plt.show()