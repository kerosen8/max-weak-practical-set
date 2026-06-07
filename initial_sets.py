import numpy as np

from abc import ABC, abstractmethod


class InitialSet(ABC):
    @abstractmethod
    def support_function(self, theta) -> np.ndarray:
        pass


class CircleSet(InitialSet):
    def __init__(self, c1: float, c2: float, r: float):
        self.c1 = c1
        self.c2 = c2
        self.r = r

    def __call__(self, theta: np.ndarray):
        x1 = self.c1 + self.r * np.cos(theta)
        x2 = self.c2 + self.r * np.sin(theta)

        return x1, x2

    def support_function(self, theta) -> np.ndarray:
        return (
            self.c1 * np.cos(theta)
            + self.c2 * np.sin(theta)
            + self.r
        )


class BoxSet(InitialSet):
    def __init__(self, c1: float, c2: float, a: float, b: float):
        self.c1 = c1
        self.c2 = c2
        self.a = a
        self.b = b

    def support_function(self, theta) -> np.ndarray:
        return (
            self.c1 * np.cos(theta)
            + self.c2 * np.sin(theta)
            + self.a * np.abs(np.cos(theta))
            + self.b * np.abs(np.sin(theta))
        )


class PointSet(InitialSet):
    def __init__(self, x1: float, x2: float):
        self.x1 = x1
        self.x2 = x2

    def support_function(self, theta) -> np.ndarray:
        return (
            self.x1 * np.cos(theta)
            + self.x2 * np.sin(theta)
        )


class SupportFunctionSet(InitialSet):
    def __init__(self, theta: np.ndarray, h: np.ndarray):
        self.theta = theta
        self.h = h

    def support_function(self, theta) -> np.ndarray:
        theta = np.asarray(theta) % (2 * np.pi)

        theta_ext = np.append(self.theta, 2 * np.pi)
        h_ext = np.append(self.h, self.h[0])

        return np.interp(theta, theta_ext, h_ext)