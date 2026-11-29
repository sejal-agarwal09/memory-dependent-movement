import matplotlib.pyplot as plt

from environment import Environment


environment = Environment()

environment.add_source(
    x0=25,
    y0=30,
    strength=10,
    spread=12
)

environment.add_source(
    x0=75,
    y0=70,
    strength=15,
    spread=18
)

plt.figure(figsize=(8, 6))

plt.imshow(
    environment.concentration,
    extent=[0, 100, 0, 100],
    origin="lower",
    cmap="viridis"
)

plt.colorbar(label="Chemical concentration")
plt.xlabel("X position")
plt.ylabel("Y position")
plt.title("Chemical Concentration Landscape")

plt.show()
