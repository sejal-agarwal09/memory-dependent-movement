import matplotlib.pyplot as plt

from environment import Environment
from movement import Organism


environment = Environment()

environment.add_source(25, 30, 10, 12)
environment.add_source(75, 70, 15, 18)

organism = Organism(10, 10)

for _ in range(100):
    organism.gradient_guided_move(environment)

positions = organism.position_history

x_positions = [position[0] for position in positions]
y_positions = [position[1] for position in positions]

plt.figure(figsize=(8, 6))

plt.imshow(
    environment.concentration,
    extent=[0, 100, 0, 100],
    origin="lower",
    cmap="viridis"
)

plt.plot(x_positions, y_positions, color="red", linewidth=1.5)

plt.scatter(x_positions[0], y_positions[0], color="white", label="Start")
plt.scatter(x_positions[-1], y_positions[-1], color="red", label="End")

plt.xlabel("X position")
plt.ylabel("Y position")
plt.title("Gradient-Guided Movement")

plt.legend()
plt.colorbar(label="Chemical concentration")
plt.show()
