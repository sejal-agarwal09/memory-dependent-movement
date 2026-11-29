import numpy as np
import matplotlib.pyplot as plt

from environment import Environment


def changing_strength(time):
    return 10 + 8 * np.sin(time / 10)


times = [0, 15, 30, 45]

fig, axes = plt.subplots(1, 4, figsize=(16, 4))

for ax, time in zip(axes, times):
    environment = Environment()

    environment.add_dynamic_source(
        x0=50,
        y0=50,
        strength_function=changing_strength,
        spread=12,
        time=time
    )
    environment.add_dynamic_source(
        x0=75,
        y0=25,
        strength_function=lambda t: 12 + 6 * np.cos(t / 12),
        spread=10,
        time=time
    )

    image = ax.imshow(
        environment.concentration,
        extent=[0, 100, 0, 100],
        origin="lower",
        cmap="viridis",
        vmin=0,
        vmax=18
    )

    ax.set_title(f"Time = {time}")
    ax.set_xlabel("X position")
    ax.set_ylabel("Y position")

fig.colorbar(
    image,
    ax=axes,
    label="Chemical concentration",
    shrink=0.8
)
plt.tight_layout()
plt.savefig(
    "results/figures/dynamic_source_test.png",
    dpi=300
)
plt.show()