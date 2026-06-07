import numpy as np
import matplotlib.pyplot as plt

from scipy.optimize import linprog
from typing import Callable

from mappings import SetValuedMap
from initial_sets import InitialSet


class DifferentialInclusion:
    def __init__(
        self,
        A: Callable[[float], np.ndarray],
        F: SetValuedMap,
        X_0: InitialSet,
        t0: float = 0.0,
        t1: float = 1.0,
        dt: float = 0.01,
        n_directions: int = 100,
    ):
        self.A = A
        self.F = F
        self.X_0 = X_0
        self.t0 = t0
        self.t1 = t1
        self.dt = dt

        self.theta = np.linspace(
            0,
            2 * np.pi,
            n_directions,
            endpoint=False
        )

        self.directions = np.column_stack([
            np.cos(self.theta),
            np.sin(self.theta),
        ])

    def _intersect_supports_by_linprog(
        self,
        h1: np.ndarray,
        h2: np.ndarray,
        tolerance: float = 1e-9,
    ) -> np.ndarray:
        if h1.shape != h2.shape:
            raise ValueError(f"h1 and h2 must have the same shape, got {h1.shape} and {h2.shape}")

        directions = self.directions

        A_ub = np.vstack([
            directions,
            directions,
        ])

        b_ub = np.concatenate([
            h1,
            h2,
        ])

        h_intersection = np.zeros_like(h1, dtype=float)

        for i, psi in enumerate(directions):
            result = linprog(
                c=-psi,  # max <x, psi> == min -<x, psi>
                A_ub=A_ub,
                b_ub=b_ub + tolerance,
                bounds=[(None, None), (None, None)],
                method="highs",
            )

            if not result.success:
                raise ValueError(
                    f"Empty or infeasible intersection while computing support "
                    f"in direction index {i}: {result.message}"
                )

            h_intersection[i] = -result.fun

        return h_intersection

    def _support_in_new_directions(self, A_t: np.ndarray, t: float, h: np.ndarray) -> np.ndarray:
        """
        пересчитывает значения опорной функции когда мы используем
        свойство опорной функции c(AX, psi) = C(X,A^T * psi)
        с помощью интерполяции и положительной однородности
        """
        result = np.zeros_like(h)

        theta_ext = np.append(self.theta, 2 * np.pi)
        h_ext = np.append(h, h[0])

        for i, theta_i in enumerate(self.theta):
            psi = np.array([
                np.cos(theta_i),
                np.sin(theta_i)
            ])

            q = A_t.T @ psi

            q_norm = np.linalg.norm(q)

            if q_norm < 1e-12:
                result[i] = 0.0
                continue

            q_angle = np.arctan2(q[1], q[0])
            q_angle = q_angle % (2 * np.pi)

            h_at_q_angle = np.interp(q_angle, theta_ext, h_ext)

            result[i] = q_norm * h_at_q_angle

        return result

    def plot_3d(
        self,
        times,
        supports,
        phase_constraints: SetValuedMap | None = None,
    ):
        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection="3d")

        for k in range(0, len(times)):
            t = times[k]
            h = supports[k]

            if phase_constraints is not None:
                h_phase = phase_constraints.support_function(t, self.theta)

                phase_points = self._boundary_from_support(
                    self.theta,
                    h_phase,
                )

                phase_x1 = phase_points[:, 0]
                phase_x2 = phase_points[:, 1]

                phase_x1 = np.append(phase_x1, phase_x1[0])
                phase_x2 = np.append(phase_x2, phase_x2[0])
                phase_tt = np.full_like(phase_x1, t, dtype=float)

                ax.plot(
                    phase_tt,
                    phase_x1,
                    phase_x2,
                    color="red",
                    alpha=0.35,
                    linewidth=0.8,
                    label=phase_constraints.name if k == 0 else None,
                )

            points = self._boundary_from_support(self.theta, h)

            x1 = points[:, 0]
            x2 = points[:, 1]

            x1 = np.append(x1, x1[0])
            x2 = np.append(x2, x2[0])
            tt = np.full_like(x1, t, dtype=float)

            ax.plot(
                tt,
                x1,
                x2,
                color="blue",
                linewidth=1.0,
                label="G(t)" if k == 0 else None,
            )

        ax.set_xlabel("t")
        ax.set_ylabel("x1")
        ax.set_zlabel("x2")
        ax.legend()

        plt.show()

    @staticmethod
    def _boundary_from_support(theta: np.ndarray, h: np.ndarray) -> np.ndarray:
        theta = np.asarray(theta)
        h = np.asarray(h)

        if theta.shape != h.shape:
            raise ValueError(
                f"theta and h must have the same shape, got {theta.shape} and {h.shape}"
            )

        dtheta = theta[1] - theta[0]

        h_prime = (np.roll(h, -1) - np.roll(h, 1)) / (2 * dtheta)

        x1 = h * np.cos(theta) - h_prime * np.sin(theta)
        x2 = h * np.sin(theta) + h_prime * np.cos(theta)

        return np.column_stack([x1, x2])

    def solve_differential_inclusion(self, plot_every: int | None = None):
        t = self.t0
        h = self.X_0.support_function(self.theta)

        times = [t]
        supports = [h.copy()]

        while t < self.t1:
            h_A = self._support_in_new_directions(self.A(t), t, h)
            h_F = self.F.support_function(t, self.theta)

            h_next = h + self.dt * (h_A + h_F)

            t += self.dt
            h = h_next

            times.append(t)
            supports.append(h.copy())

        return times, supports

    def solve_maximal_weak_practical_set(
        self,
        phase_constraints: SetValuedMap,
        tolerance: float = 1e-9
    ) -> tuple[np.ndarray, list]:
        times = []
        t = self.t0

        while t <= self.t1 + 1e-12:
            times.append(t)
            t += self.dt

        times = np.array(times)

        y_supports = [np.ndarray(shape=1) for _ in times]
        y_supports[-1] = phase_constraints.support_function(
            times[-1],
            self.theta
        )

        for k in range(len(times) - 2, -1, -1):
            t_k = times[k]
            B_k = np.eye(2) + self.dt * self.A(t_k)
            B_inv = np.linalg.inv(B_k)
            h_next = y_supports[k + 1]
            h_backward_y = self._support_in_new_directions(
                A_t=B_inv,
                t=t_k,
                h=h_next,
            )

            h_F = self.F.support_function(t_k, self.theta)

            h_backward_u = self._support_in_new_directions(
                A_t=-self.dt * B_inv,
                t=t_k,
                h=h_F,
            )

            h_backward = h_backward_y + h_backward_u

            h_phase = phase_constraints.support_function(t_k, self.theta)

            y_supports[k] = self._intersect_supports_by_linprog(h1=h_backward, h2=h_phase, tolerance=tolerance)

        return times, y_supports
