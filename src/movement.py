import numpy as np


class MemoryField:
    def __init__(self, environment, retention=0.95):
        self.retention = retention

        self.memory = np.zeros_like(
            environment.concentration
        )

        self.environment = environment

    def get_index(self, x, y):
        resolution = self.environment.resolution
        size = self.environment.size

        ix = int(x / size * (resolution - 1))
        iy = int(y / size * (resolution - 1))

        ix = np.clip(ix, 0, resolution - 1)
        iy = np.clip(iy, 0, resolution - 1)

        return iy, ix

    def update(self, x, y):
        self.memory *= self.retention

        iy, ix = self.get_index(x, y)

        self.memory[iy, ix] = 1.0

    def get_memory(self, x, y):
        iy, ix = self.get_index(x, y)

        return self.memory[iy, ix]


class Organism:
    def __init__(self, x, y, step_size=2):
        self.x = x
        self.y = y
        self.step_size = step_size

        self.position_history = [(x, y)]

    def random_walk(self):
        angle = np.random.uniform(0, 2 * np.pi)

        dx = self.step_size * np.cos(angle)
        dy = self.step_size * np.sin(angle)

        self.x = np.clip(self.x + dx, 0, 100)
        self.y = np.clip(self.y + dy, 0, 100)

        self.position_history.append((self.x, self.y))

        return self.x, self.y

    def gradient_guided_move(self, environment):
        delta = 1

        right = environment.get_concentration(
            self.x + delta, self.y
        )

        left = environment.get_concentration(
            self.x - delta, self.y
        )

        up = environment.get_concentration(
            self.x, self.y + delta
        )

        down = environment.get_concentration(
            self.x, self.y - delta
        )

        gradient_x = right - left
        gradient_y = up - down

        gradient = np.array([gradient_x, gradient_y])

        magnitude = np.linalg.norm(gradient)

        if magnitude == 0:
            return self.random_walk()

        direction = gradient / magnitude

        self.x = np.clip(
            self.x + self.step_size * direction[0],
            0, 100
        )

        self.y = np.clip(
            self.y + self.step_size * direction[1],
            0, 100
        )

        self.position_history.append((self.x, self.y))

     
        return self.x, self.y
    
    
    def memory_guided_move(
        self,
        environment,
        memory,
        memory_strength=0.5
    ):
        # Record the current location
        memory.update(self.x, self.y)

        # Generate possible movement directions
        angles = np.linspace(
            0, 2 * np.pi, 16, endpoint=False
        )

        candidates = []

        for angle in angles:
            new_x = np.clip(
                self.x + self.step_size * np.cos(angle),
                0, 100
            )

            new_y = np.clip(
                self.y + self.step_size * np.sin(angle),
                0, 100
            )

            # Chemical concentration at candidate location
            concentration = environment.get_concentration(
                new_x, new_y
            )

            # Normalize concentration
            max_concentration = np.max(
                environment.concentration
            )

            normalized_concentration = (
                concentration / max_concentration
            )

            # Memory penalty
            memory_value = memory.get_memory(
                new_x, new_y
            )

            # Calculate movement utility
            score = (
                normalized_concentration
                - memory_strength * memory_value
            )

            # Small random component to break ties
            score += np.random.normal(0, 0.005)

            candidates.append(
                (score, new_x, new_y)
            )

        # Select the highest-scoring movement
        _, self.x, self.y = max(
            candidates,
            key=lambda candidate: candidate[0]
        )

        self.position_history.append(
            (self.x, self.y)
        )

        return self.x, self.y

