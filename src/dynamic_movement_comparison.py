
import numpy as np
import matplotlib.pyplot as plt

from environment import Environment
from movement import Organism, MemoryField


def source_one(t):
    return 10 + 8 * np.sin(t / 10)


def source_two(t):
    return 12 + 6 * np.cos(t / 12)


def update_environment(environment, time):
    # Recalculate the entire chemical field at each time step
    environment.concentration.fill(0)

    environment.add_dynamic_source(
        50, 50, source_one, 12, time
    )

    environment.add_dynamic_source(
        75, 25, source_two, 10, time
    )


def simulate(strategy, seed=0, num_steps=200):
    np.random.seed(seed)

    environment = Environment()
    organism = Organism(10, 10)

    memory = MemoryField(
        environment,
        retention=0.9,
        spread=3.0
    )

    concentrations = []

    for time in range(num_steps):
        update_environment(environment, time)

        if strategy == "candidate":
            organism.candidate_guided_move(environment)

        elif strategy == "memory":
            organism.memory_guided_move(
                environment,
                memory,
                memory_strength=0.5
            )

        elif strategy == "random":
            organism.random_walk()

        concentrations.append(
            environment.get_concentration(
                organism.x, organism.y
            )
        )

    positions = np.array(organism.position_history)

    visited = set()
    for x, y in positions:
        ix = min(int(x / 100 * 20), 19)
        iy = min(int(y / 100 * 20), 19)
        visited.add((ix, iy))

    return {
        "positions": positions,
        "coverage": len(visited) / 400,
        "average_concentration": np.mean(concentrations)
    }



if __name__ == "__main__":

    strategies = ["candidate", "memory", "random"]
    num_runs = 30

    all_results = {}

    print("\nDYNAMIC ENVIRONMENT COMPARISON")
    print("-" * 60)

    for strategy in strategies:

        coverage_values = []
        concentration_values = []

        for seed in range(num_runs):

            result = simulate(
                strategy,
                seed=seed
            )

            coverage_values.append(result["coverage"])
            concentration_values.append(
                result["average_concentration"]
            )

        mean_coverage = np.mean(coverage_values)
        std_coverage = np.std(coverage_values, ddof=1)

        mean_concentration = np.mean(concentration_values)
        std_concentration = np.std(
            concentration_values, ddof=1
        )

        all_results[strategy] = [
            mean_coverage,
            std_coverage,
            mean_concentration,
            std_concentration
        ]

        print(f"\nStrategy: {strategy}")
        print(
            f"Coverage: {mean_coverage:.4f} "
            f"+/- {std_coverage:.4f}"
        )
        print(
            f"Concentration: {mean_concentration:.4f} "
            f"+/- {std_concentration:.4f}"
        )

    import csv

    with open(
        "results/dynamic_movement_comparison.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "strategy",
            "mean_coverage",
            "std_coverage",
            "mean_concentration",
            "std_concentration"
        ])

        for strategy, values in all_results.items():
            writer.writerow([strategy] + values)
    
    # Plot spatial coverage comparison
    strategies = list(all_results.keys())
    mean_coverage = [all_results[s][0] for s in strategies]
    std_coverage = [all_results[s][1] for s in strategies]

    plt.figure(figsize=(8, 5))

    plt.bar(
        strategies,
        mean_coverage,
        yerr=std_coverage,
        capsize=5
    )

    plt.xlabel("Movement Strategy")
    plt.ylabel("Spatial Coverage")
    plt.title("Movement Strategy Comparison in a Dynamic Environment")

    plt.tight_layout()
    plt.savefig("results/figures/dynamic_coverage_comparison.png", dpi=300)
    plt.show()
