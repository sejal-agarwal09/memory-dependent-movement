
import numpy as np
import matplotlib.pyplot as plt
import csv

from environment import Environment
from movement import Organism, MemoryField


def source_one(t, rate):
    return 10 + 8 * np.sin(t / rate)


def source_two(t, rate):
    return 12 + 6 * np.cos(t / (rate * 1.2))


def update_environment(environment, time, rate):
    environment.concentration.fill(0)

    environment.add_dynamic_source(
        50, 50,
        lambda t: source_one(t, rate),
        12,
        time
    )

    environment.add_dynamic_source(
        75, 25,
        lambda t: source_two(t, rate),
        10,
        time
    )


def simulate(
    strategy,
    rate,
    retention=0.9,
    memory_strength=0.5,
    seed=0,
    num_steps=200
):
    np.random.seed(seed)

    environment = Environment()
    organism = Organism(10, 10)

    memory = MemoryField(
        environment,
        retention=retention,
        spread=3.0
    )

    concentrations = []

    for time in range(num_steps):
        update_environment(environment, time, rate)

        if strategy == "candidate":
            organism.candidate_guided_move(environment)

        elif strategy == "memory":
            organism.memory_guided_move(
                environment,
                memory,
                memory_strength=memory_strength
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
    strength_values = [0.25, 0.50, 0.75, 1.00]

    rate = 10
    retention = 0.90
    num_runs = 30

    all_results = {}

    print("\nMEMORY STRENGTH COMPARISON")
    print("-" * 60)

    with open(
        "results/memory_strength_comparison.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "memory_strength",
            "strategy",
            "mean_coverage",
            "std_coverage",
            "mean_concentration",
            "std_concentration"
        ])

        for strength in strength_values:

            print(f"\nMemory strength: {strength}")
            all_results[strength] = {}

            for strategy in strategies:

                coverage_values = []
                concentration_values = []

                for seed in range(num_runs):

                    result = simulate(
                        strategy,
                        rate=rate,
                        retention=retention,
                        memory_strength=strength,
                        seed=seed
                    )

                    coverage_values.append(result["coverage"])
                    concentration_values.append(
                        result["average_concentration"]
                    )

                mean_coverage = np.mean(coverage_values)
                std_coverage = np.std(
                    coverage_values, ddof=1
                )

                mean_concentration = np.mean(
                    concentration_values
                )
                std_concentration = np.std(
                    concentration_values, ddof=1
                )

                all_results[strength][strategy] = (
                    mean_coverage,
                    std_coverage,
                    mean_concentration,
                    std_concentration
                )

                writer.writerow([
                    strength,
                    strategy,
                    mean_coverage,
                    std_coverage,
                    mean_concentration,
                    std_concentration
                ])

                print(
                    f"{strategy}: "
                    f"Coverage = {mean_coverage:.4f} "
                    f"+/- {std_coverage:.4f} | "
                    f"Concentration = {mean_concentration:.4f} "
                    f"+/- {std_concentration:.4f}"
                )

    # Plot memory-guided spatial coverage
    plt.figure(figsize=(9, 5))

    means = [
        all_results[s]["memory"][0]
        for s in strength_values
    ]

    errors = [
        all_results[s]["memory"][1]
        for s in strength_values
    ]

    plt.errorbar(
        strength_values,
        means,
        yerr=errors,
        marker="o",
        capsize=5
    )

    plt.xlabel("Memory Strength")
    plt.ylabel("Spatial Coverage")
    plt.title("Effect of Memory Strength on Spatial Coverage")
    plt.tight_layout()

    plt.savefig(
        "results/figures/memory_strength_coverage.png",
        dpi=300
    )

    plt.show()

    # Plot average chemical concentration
    plt.figure(figsize=(9, 5))

    means = [
        all_results[s]["memory"][2]
        for s in strength_values
    ]

    errors = [
        all_results[s]["memory"][3]
        for s in strength_values
    ]

    plt.errorbar(
        strength_values,
        means,
        yerr=errors,
        marker="o",
        capsize=5
    )

    plt.xlabel("Memory Strength")
    plt.ylabel("Average Chemical Concentration")
    plt.title("Effect of Memory Strength on Chemical Exposure")
    plt.tight_layout()

    plt.savefig(
        "results/figures/memory_strength_concentration.png",
        dpi=300
    )

    plt.show()
