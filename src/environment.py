import numpy as np


class Environment:
    def __init__(self, size=100, resolution=100):
        self.size = size
        self.resolution = resolution

        self.x = np.linspace(0, size, resolution)
        self.y = np.linspace(0, size, resolution)

        self.X, self.Y = np.meshgrid(self.x, self.y)

        self.concentration = np.zeros(
            (resolution, resolution)
        )

    def add_source(self, x0, y0, strength, spread):
        distance_squared = (
            (self.X - x0) ** 2 +
            (self.Y - y0) ** 2
        )

        contribution = strength * np.exp(
            -distance_squared / (2 * spread ** 2)
        )

        self.concentration += contribution
    def add_dynamic_source(
        self,
        x0,
        y0,
        strength_function,
        spread,
        time
    ):
        strength = strength_function(time)

        distance_squared = (
            (self.X - x0) ** 2 +
            (self.Y - y0) ** 2
        )

        contribution = strength * np.exp(
            -distance_squared / (2 * spread ** 2)
        )

        self.concentration += contribution
    def get_concentration(self, x, y):
        ix = np.clip(
            int(x / self.size * (self.resolution - 1)),
            0,
            self.resolution - 1
        )

        iy = np.clip(
            int(y / self.size * (self.resolution - 1)),
            0,
            self.resolution - 1
        )

        return self.concentration[iy, ix]
