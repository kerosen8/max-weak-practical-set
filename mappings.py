import numpy as np

from typing import Callable
from abc import ABC, abstractmethod


class SetValuedMap(ABC):
    name = None

    @abstractmethod
    def __call__(self, t: float, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pass

    @abstractmethod
    def support_function(self, t: float, theta: np.ndarray) -> np.ndarray:
        pass

    def __add__(self, other: "SetValuedMap") -> "SetValuedMap":
        return MinkowskiSumMap(self, other)


class MinkowskiSumMap(SetValuedMap):
    def __init__(self, left: SetValuedMap, right: SetValuedMap, name=None):
        self.left = left
        self.right = right
        self.name = name or f"({getattr(left, 'name', 'F')} + {getattr(right, 'name', 'G')})"

    def __call__(self, t: float, theta: np.ndarray):
        h = self.support_function(t, theta)

        d_theta = theta[1] - theta[0]

        h_prime = (np.roll(h, -1) - np.roll(h, 1)) / (2 * d_theta)

        cos_t = np.cos(theta)
        sin_t = np.sin(theta)

        x1 = h * cos_t - h_prime * sin_t
        x2 = h * sin_t + h_prime * cos_t

        time = np.full_like(theta, t, dtype=float)

        time = np.append(time, time[0])
        x1 = np.append(x1, x1[0])
        x2 = np.append(x2, x2[0])

        return time, x1, x2

    def support_function(self, t: float, theta: np.ndarray) -> np.ndarray:
        return (
            self.left.support_function(t, theta)
            + self.right.support_function(t, theta)
        )


class CircleMap(SetValuedMap):
    def __init__(
        self,
        c1: Callable[[float], float],
        c2: Callable[[float], float],
        r: Callable[[float], float],
        name="F"
    ):
        self.c1 = c1
        self.c2 = c2
        self.r = r
        self.name = name

    def __call__(self, t: float, theta: np.ndarray):
        time = np.full_like(theta, t, dtype=float)

        x1 = self.c1(t) + self.r(t) * np.cos(theta)
        x2 = self.c2(t) + self.r(t) * np.sin(theta)

        return time, x1, x2

    def support_function(self, t: float, theta: np.ndarray):
        return (
            self.c1(t) * np.cos(theta)
            + self.c2(t) * np.sin(theta)
            + self.r(t)
        )


class BoxMap(SetValuedMap):
    def __init__(
        self,
        c1: Callable[[float], float],
        c2: Callable[[float], float],
        a: Callable[[float], float],
        b: Callable[[float], float],
        name="F"
    ):
        self.c1 = c1
        self.c2 = c2
        self.a = a
        self.b = b
        self.name = name

    def __call__(self, t: float, theta: np.ndarray):
        c1 = self.c1(t)
        c2 = self.c2(t)
        a = self.a(t)
        b = self.b(t)

        x1 = np.array([c1 - a, c1 + a, c1 + a, c1 - a, c1 - a])

        x2 = np.array([c2 - b, c2 - b, c2 + b, c2 + b, c2 - b])

        time = np.full_like(x1, t, dtype=float)

        return time, x1, x2

    def support_function(self, t: float, theta: np.ndarray):
        return (
            self.c1(t) * np.cos(theta)
            + self.c2(t) * np.sin(theta)
            + self.a(t) * np.abs(np.cos(theta))
            + self.b(t) * np.abs(np.sin(theta))
        )
