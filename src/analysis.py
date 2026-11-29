
import numpy as np
import matplotlib.pyplot as plt
import csv

from environment import Environment
from movement import Organism, MemoryField


def run_experiment(
    strategy,
    seed,
    memory_strength=0.5,
    retention=0.9,
    num_steps=200
):
    np.random.seed(seed)

    environment = Environment()

    environment.add_source(25, 30, 10, 12)
    environment.add_source(75, 70, 15, 18)

    organism = Organism(10, 10)

    memory = None

    if strategy == "memory":
        memory = MemoryField(
            environment,
            retention=retention,
            spread=3.0
        )

    for _ in range(num_steps):

        if strategy == "random":
            organism.random_walk()
        elif strategy == "gradient":
            organism.gradient_guided_move(environment)
        elif strategy == "candidate":
            organism.candidate_guided_move(environment)
        elif strategy == "memory":
            organism.memory_guided_move(
                environment, memory, memory_strength=memory_strength
            )

    positions = np.array(
        organism.position_history
    )

    # Calculate spatial coverage
    visited_cells = set()

    for x, y in positions:
        ix = min(int(x / 100 * 20), 19)
        iy = min(int(y / 100 * 20), 19)

        visited_cells.add((ix, iy))

    coverage = len(visited_cells) / 400

    # Calculate average chemical concentration
    concentrations = [
        environment.get_concentration(x, y)
        for x, y in positions
    ]

    average_concentration = np.mean(
        concentrations
    )

    return {
        "coverage": coverage,
        "average_concentration": average_concentration
    }


if __name__ == "__main__":

    strategies = [
        "random",
        "gradient",
        "candidate",
        "memory"
    ]

    num_runs = 30

    results = {}

    for strategy in strategies:

        coverage_values = []
        concentration_values = []

        for seed in range(num_runs):

            result = run_experiment(
                strategy=strategy,
                seed=seed,
                memory_strength=0.5,
                retention=0.9
            )

            coverage_values.append(
                result["coverage"]
            )

            concentration_values.append(
                result["average_concentration"]
            )

        results[strategy] = {
            "coverage": coverage_values,
            "concentration": concentration_values
        }

    # Print summary statistics
    print("\nEXPERIMENTAL RESULTS")
    print("-" * 65)

    for strategy in strategies:

        coverage = results[strategy]["coverage"]
        concentration = results[strategy]["concentration"]

        print(f"\nStrategy: {strategy}")

        print(
            f"Coverage: {np.mean(coverage):.4f} "
            f"+/- {np.std(coverage, ddof=1):.4f}"
        )

        print(
            f"Average concentration: "
            f"{np.mean(concentration):.4f} "
            f"+/- {np.std(concentration, ddof=1):.4f}"
        )

    # Save results
    with open(
        "results/strategy_comparison.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "strategy",
            "run",
            "coverage",
            "average_concentration"
        ])

        for strategy in strategies:

            for i in range(num_runs):

                writer.writerow([
                    strategy,
                    i,
                    results[strategy]["coverage"][i],
                    results[strategy]["concentration"][i]
                ])

    # Visualize coverage
    plt.figure(figsize=(8, 5))

    means = [
        np.mean(results[s]["coverage"])
        for s in strategies
    ]

    errors = [
        np.std(results[s]["coverage"], ddof=1)
        for s in strategies
    ]

    plt.bar(
        strategies,
        means,
        yerr=errors,
        capsize=5
    )

    plt.ylabel("Spatial coverage")
    plt.title("Comparison of Movement Strategies")
    plt.tight_layout()
    plt.savefig(
        "results/figures/coverage_comparison.png",
        dpi=300
    )

    plt.show()

    # Visualize concentration
    plt.figure(figsize=(8, 5))

    means = [
        np.mean(results[s]["concentration"])
        for s in strategies
    ]

    errors = [
        np.std(results[s]["concentration"], ddof=1)
        for s in strategies
    ]

    plt.bar(
        strategies,
        means,
        yerr=errors,
        capsize=5
    )

    plt.ylabel("Average chemical concentration")
    plt.title("Chemical Concentration by Movement Strategy")
    plt.tight_layout()
    plt.savefig(
        "results/figures/concentration_comparison.png",
        dpi=300
    )

    plt.show()
