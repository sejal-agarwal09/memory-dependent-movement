import numpy as np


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
