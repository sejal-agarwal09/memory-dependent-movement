
import numpy as np
import matplotlib.pyplot as plt
import csv
from environment import Environment
from movement import Organism, MemoryField


def run_experiment(seed, memory_strength, retention, num_steps=200):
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
            memory_strength=memory_strength
        )

    positions = np.array(organism.position_history)

    visited_cells = set()

    for x, y in positions:
        ix = min(int(x / 100 * 20), 19)
        iy = min(int(y / 100 * 20), 19)
        visited_cells.add((ix, iy))

    coverage = len(visited_cells) / 400

    concentrations = [
        environment.get_concentration(x, y)
        for x, y in positions
    ]
    high_concentration_threshold = 5.0

    outside_hotspots = np.array(concentrations) < high_concentration_threshold

    outside_hotspot_fraction = np.mean(outside_hotspots)

    return {
        "coverage": coverage,
        "average_concentration": np.mean(concentrations),
        "outside_hotspot_fraction": outside_hotspot_fraction
    }


if __name__ == "__main__":

    strengths = [0.0, 0.25, 0.5, 0.75, 1.0]
    retentions = [0.5, 0.75, 0.9, 0.99]
    num_runs = 30

    all_results = []

    print("\nMEMORY PARAMETER SWEEP")
    print("-" * 65)

    for retention in retentions:
        for strength in strengths:

            coverage_values = []
            concentration_values = []
            outside_values = []

            for seed in range(num_runs):

                result = run_experiment(
                    seed=seed,
                    memory_strength=strength,
                    retention=retention
                )

                coverage_values.append(result["coverage"])
                concentration_values.append(
                    result["average_concentration"]
                )
                outside_values.append(
                    result["outside_hotspot_fraction"]
                )

            mean_coverage = np.mean(coverage_values)
            std_coverage = np.std(coverage_values, ddof=1)

            mean_concentration = np.mean(concentration_values)
            std_concentration = np.std(
                concentration_values, ddof=1
            )
            mean_outside = np.mean(outside_values)
            std_outside = np.std(outside_values, ddof=1)

            print(
                f"Strength: {strength:.2f} | "
                f"Retention: {retention:.2f} | "
                f"Coverage: {mean_coverage:.4f} "
                f"+/- {std_coverage:.4f} | "
                f"Concentration: {mean_concentration:.4f} "
                f"+/- {std_concentration:.4f} | "
                f"Outside hotspots: {mean_outside:.4f} "
                f"+/- {std_outside:.4f}"
            )

            all_results.append([
                strength,
                retention,
                mean_coverage,
                std_coverage,
                mean_concentration,
                std_concentration,
                mean_outside,
                std_outside
            ])

    with open(
        "results/parameter_sweep.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "memory_strength",
            "retention",
            "mean_coverage",
            "std_coverage",
            "mean_concentration",
            "std_concentration",
            "mean_outside_hotspot_fraction",
            "std_outside_hotspot_fraction"
        ])
        writer.writerows(all_results)

    # Plot coverage across parameter combinations
    plt.figure(figsize=(9, 6))

    for retention in retentions:
        subset = [
            row for row in all_results
            if row[1] == retention
        ]

        plt.plot(
            [row[0] for row in subset],
            [row[2] for row in subset],
            marker="o",
            label=f"Retention = {retention}"
        )

    plt.xlabel("Memory strength")
    plt.ylabel("Mean spatial coverage")
    plt.title("Effect of Memory Parameters on Spatial Coverage")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        "results/figures/parameter_sweep_coverage.png",
        dpi=300
    )
    plt.show()

    # Plot average concentration across parameter combinations
    plt.figure(figsize=(9, 6))

    for retention in retentions:
        subset = [
            row for row in all_results
            if row[1] == retention
        ]

        plt.plot(
            [row[0] for row in subset],
            [row[4] for row in subset],
            marker="o",
            label=f"Retention = {retention}"
        )

    plt.xlabel("Memory strength")
    plt.ylabel("Mean chemical concentration")
    plt.title("Effect of Memory Parameters on Chemical Concentration")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        "results/figures/parameter_sweep_concentration.png",
        dpi=300
    )
    plt.show()
