
import numpy as np
import matplotlib.pyplot as plt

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


def simulate(strategy, rate, seed=0, num_steps=200):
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
        update_environment(environment, time, rate)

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
    rates = [5, 10, 20, 40]
    num_runs = 30

    all_results = {}

    print("\nENVIRONMENT FLUCTUATION RATE COMPARISON")
    print("-" * 60)

    import csv

    with open(
        "results/fluctuation_rate_comparison.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "rate",
            "strategy",
            "mean_coverage",
            "std_coverage",
            "mean_concentration",
            "std_concentration"
        ])

        for rate in rates:

            print(f"\nFluctuation rate: {rate}")
            all_results[rate] = {}

            for strategy in strategies:

                coverage_values = []
                concentration_values = []

                for seed in range(num_runs):

                    result = simulate(
                        strategy,
                        rate=rate,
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

                all_results[rate][strategy] = (
                    mean_coverage,
                    std_coverage,
                    mean_concentration,
                    std_concentration
                )

                writer.writerow([
                    rate,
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

    # Plot coverage across fluctuation rates
    plt.figure(figsize=(9, 5))

    for strategy in strategies:

        means = [
            all_results[rate][strategy][0]
            for rate in rates
        ]

        errors = [
            all_results[rate][strategy][1]
            for rate in rates
        ]

        plt.errorbar(
            rates,
            means,
            yerr=errors,
            marker="o",
            capsize=4,
            label=strategy
        )

    plt.xlabel("Environmental Fluctuation Rate")
    plt.ylabel("Spatial Coverage")
    plt.title("Effect of Environmental Fluctuation on Movement")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        "results/figures/fluctuation_rate_comparison.png",
        dpi=300
    )

    plt.show()