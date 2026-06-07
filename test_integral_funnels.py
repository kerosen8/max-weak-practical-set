import numpy as np

from differential_inclusion import DifferentialInclusion
from mappings import CircleMap, BoxMap
from initial_sets import CircleSet, BoxSet


def example_2_1():
    def A(t: float) -> np.ndarray:
        return np.array([
            [0.0, 0.0],
            [0.0, 0.0],
        ])

    F = CircleMap(
        c1=lambda t: 0.0,
        c2=lambda t: 0.0,
        r=lambda t: 0.35,
        name="F(t)"
    )

    X_0 = CircleSet(
        c1=0.0,
        c2=0.0,
        r=0.25
    )

    di = DifferentialInclusion(
        A=A,
        F=F,
        X_0=X_0,
        t0=0.0,
        t1=1.0,
        dt=0.01,
        n_directions=200,
    )

    times, supports = di.solve_differential_inclusion()

    di.plot_3d(
        times=times,
        supports=supports
    )


def example_2_2():
    def A(t: float) -> np.ndarray:
        return np.array([
            [1.2 * np.sin(2.0 * np.pi * t), -1.5],
            [1.5, -0.9 * np.cos(2.0 * np.pi * t)],
        ])

    F = BoxMap(
        c1=lambda t: 0.25 * np.cos(2.0 * np.pi * t),
        c2=lambda t: 0.25 * np.sin(2.0 * np.pi * t),
        a=lambda t: 0.06,
        b=lambda t: 0.06,
        name="F(t)"
    )

    X_0 = BoxSet(
        c1=0.0,
        c2=0.0,
        a=0.25,
        b=0.25
    )

    di = DifferentialInclusion(
        A=A,
        F=F,
        X_0=X_0,
        t0=0.0,
        t1=1.2,
        dt=0.005,
        n_directions=240,
    )

    times, supports = di.solve_differential_inclusion()

    di.plot_3d(
        times=times,
        supports=supports
    )


def example_2_3():
    def A(t: float) -> np.ndarray:
        return np.array([
            [0.65, -0.30],
            [0.15, -0.20],
        ])

    F = CircleMap(
        c1=lambda t: 0.0,
        c2=lambda t: 0.0,
        r=lambda t: 0.12,
        name="F(t)"
    )

    X_0 = CircleSet(
        c1=0.0,
        c2=0.0,
        r=0.35
    )

    di = DifferentialInclusion(
        A=A,
        F=F,
        X_0=X_0,
        t0=0.0,
        t1=1.0,
        dt=0.01,
        n_directions=200,
    )

    times, supports = di.solve_differential_inclusion()

    di.plot_3d(
        times=times,
        supports=supports
    )


if __name__ == "__main__":
    example_2_1()
    example_2_2()
    example_2_3()
