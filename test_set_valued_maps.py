import numpy as np

from matplotlib import pyplot as plt

from mappings import SetValuedMap, CircleMap, BoxMap
from initial_sets import CircleSet, BoxSet


def plot_3d(set_map: SetValuedMap, t_0: float, t_N: float, dt: float):
    theta = np.linspace(
        0,
        2 * np.pi,
        200,
        endpoint=False
    )

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")

    current_t = t_0

    while current_t <= t_N + 1e-9:
        _, x1, x2 = set_map(t=current_t, theta=theta)

        x1 = np.asarray(x1)
        x2 = np.asarray(x2)

        if not np.allclose([x1[0], x2[0]], [x1[-1], x2[-1]]):
            x1 = np.append(x1, x1[0])
            x2 = np.append(x2, x2[0])

        time = np.full_like(x1, current_t, dtype=float)

        ax.plot(
            time,
            x1,
            x2,
            color="blue",
            alpha=0.35,
            linewidth=0.8
        )

        current_t += dt

    ax.set_xlabel("t")
    ax.set_ylabel("x_1")
    ax.set_zlabel("x_2")

    ax.set_title(f"Множиннозначне відображення {set_map.name}")

    plt.tight_layout()
    plt.show()


def example_2_1():
    dt = 0.025
    t_0 = 0
    t_N = np.pi * 3

    F = CircleMap(
        c1=lambda t: np.cos(t),
        c2=lambda t: np.sin(t),
        r=lambda t: 1.0,
        name="F(t)"
    )
    plot_3d(set_map=F, t_0=t_0, t_N=t_N, dt=dt)


def example_2_2():
    dt = 0.025
    t_0 = 0
    t_N = np.pi * 3

    F = BoxMap(
        c1=lambda t: t,
        c2=lambda t: 0,
        a=lambda t: (1 + (t / 6)),
        b=lambda t: (1 + (t / 10))
    )
    plot_3d(set_map=F, t_0=t_0, t_N=t_N, dt=dt)


def example_2_3():
    dt = 0.025
    t_0 = 0
    t_N = np.pi * 3

    F = BoxMap(
        c1=lambda t: t / 5,
        c2=lambda t: t / 8,
        a=lambda t: 1.5,
        b=lambda t: 1.0
    )
    G = CircleMap(
        c1=lambda t: 2 * np.cos(t),
        c2=lambda t: np.sin(2 * t),
        r=lambda t: (1 + (1 / 2) * np.sin(t))
    )
    H = F + G
    plot_3d(set_map=H, t_0=t_0, t_N=t_N, dt=dt)


if __name__ == "__main__":
    example_2_1()
    example_2_2()
    example_2_3()
