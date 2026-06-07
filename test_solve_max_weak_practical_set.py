import numpy as np

from mappings import CircleMap, BoxMap
from initial_sets import CircleSet, SupportFunctionSet, PointSet
from differential_inclusion import DifferentialInclusion


def test_1():
    T = 6.0
    N = 240
    dt = T / N
    n_directions = 180

    def A(t: float) -> np.ndarray:
        return np.array([
            [0.0, 0.0],
            [0.0, 0.0],
        ])

    F = CircleMap(
        c1=lambda t: 1.35 * np.cos(2.0 * np.pi * t / T),
        c2=lambda t: 1.35 * np.sin(4.0 * np.pi * t / T),
        r=lambda t: 0.18,
        name="F(t)"
    )

    phase_constraints = CircleMap(
        c1=lambda t: 0.0,
        c2=lambda t: 0.0,
        r=lambda t: 2.0,
        name="Ф(t)"
    )

    di = DifferentialInclusion(
        A=A,
        F=F,
        X_0=CircleSet(c1=0.0, c2=0.0, r=0.0),
        t0=0.0,
        t1=T,
        dt=dt,
        n_directions=n_directions,
    )

    times, y_supports = di.solve_maximal_weak_practical_set(
        phase_constraints=phase_constraints
    )

    di.plot_3d(
        times=times,
        supports=y_supports,
        phase_constraints=phase_constraints,
    )

    I_star_support = y_supports[0]

    I_star_points = di._boundary_from_support(
        theta=di.theta,
        h=I_star_support,
    )

    center = np.array([0.0, 0.0])

    distances = np.linalg.norm(I_star_points - center, axis=1)
    extreme_point = I_star_points[np.argmax(distances)]

    outside_point = center + 1.08 * (extreme_point - center)

    di.X_0 = PointSet(
        x1=extreme_point[0],
        x2=extreme_point[1],
    )

    extreme_times, extreme_supports = di.solve_differential_inclusion()

    di.plot_3d(
        times=extreme_times,
        supports=extreme_supports,
        phase_constraints=phase_constraints,
    )

    di.X_0 = PointSet(
        x1=outside_point[0],
        x2=outside_point[1],
    )

    outside_times, outside_supports = di.solve_differential_inclusion()

    di.plot_3d(
        times=outside_times,
        supports=outside_supports,
        phase_constraints=phase_constraints,
    )

    I_star_set = SupportFunctionSet(
        theta=di.theta,
        h=I_star_support
    )

    di.X_0 = I_star_set

    forward_times, forward_supports = di.solve_differential_inclusion()

    di.plot_3d(
        times=forward_times,
        supports=forward_supports,
        phase_constraints=phase_constraints,
    )


def test_2():
    T = 6.0
    N = 300
    dt = T / N
    n_directions = 240

    def A(t: float) -> np.ndarray:
        return np.array([
            [0.0, 0.0],
            [0.0, 0.0],
        ])

    F_circle = CircleMap(
        c1=lambda t: 1.85 * np.cos(2.0 * np.pi * t / T),
        c2=lambda t: 0.10 * np.sin(4.0 * np.pi * t / T),
        r=lambda t: 0.012,
        name="F_1(t)"
    )

    F_box = BoxMap(
        c1=lambda t: 0.20 * np.cos(4.0 * np.pi * t / T),
        c2=lambda t: 0.05 * np.sin(2.0 * np.pi * t / T),
        a=lambda t: 0.018,
        b=lambda t: 0.010,
        name="F_2(t)"
    )

    F = F_circle + F_box

    phase_constraints = CircleMap(
        c1=lambda t: 0.0,
        c2=lambda t: 0.0,
        r=lambda t: 2.0,
        name="Ф(t)"
    )

    di = DifferentialInclusion(
        A=A,
        F=F,
        X_0=CircleSet(c1=0.0, c2=0.0, r=0.0),
        t0=0.0,
        t1=T,
        dt=dt,
        n_directions=n_directions,
    )

    times, y_supports = di.solve_maximal_weak_practical_set(
        phase_constraints=phase_constraints
    )

    di.plot_3d(
        times=times,
        supports=y_supports,
        phase_constraints=phase_constraints,
    )

    I_star_support = y_supports[0]

    I_star_points = di._boundary_from_support(
        theta=di.theta,
        h=I_star_support,
    )

    center = np.array([0.0, 0.0])

    distances = np.linalg.norm(I_star_points - center, axis=1)
    extreme_point = I_star_points[np.argmax(distances)]

    outside_point = center + 1.08 * (extreme_point - center)

    di.X_0 = PointSet(
        x1=extreme_point[0],
        x2=extreme_point[1],
    )

    extreme_times, extreme_supports = di.solve_differential_inclusion()

    di.plot_3d(
        times=extreme_times,
        supports=extreme_supports,
        phase_constraints=phase_constraints,
    )

    di.X_0 = PointSet(
        x1=outside_point[0],
        x2=outside_point[1],
    )

    outside_times, outside_supports = di.solve_differential_inclusion()

    di.plot_3d(
        times=outside_times,
        supports=outside_supports,
        phase_constraints=phase_constraints,
    )

    I_star_set = SupportFunctionSet(
        theta=di.theta,
        h=I_star_support
    )

    di.X_0 = I_star_set

    forward_times, forward_supports = di.solve_differential_inclusion()

    di.plot_3d(
        times=forward_times,
        supports=forward_supports,
        phase_constraints=phase_constraints,
    )


if __name__ == "__main__":
    test_1()
    test_2()