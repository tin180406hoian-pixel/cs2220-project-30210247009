from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class InterpolationResult:
    scheme: str
    node_type: str
    degree: int
    nodes_z: np.ndarray
    values_v: np.ndarray
    eval_z: np.ndarray
    interpolated_v: np.ndarray
    max_error: float
    rms_error: float


class InterpolatorSuite:
    """Lagrange and Newton divided-difference interpolation on [a, b]."""

    def __init__(self, depth_min: float = 0.0, depth_max: float = 3000.0) -> None:
        self.a = float(depth_min)
        self.b = float(depth_max)
        if self.b <= self.a:
            raise ValueError("depth_max must be strictly greater than depth_min.")

    def uniform_nodes(self, degree: int) -> np.ndarray:
        """Generate degree + 1 evenly spaced nodes on [a, b]."""
        if degree < 1:
            raise ValueError("Polynomial degree must be >= 1.")
        return np.linspace(self.a, self.b, degree + 1)

    def chebyshev_nodes(self, degree: int) -> np.ndarray:
        """Generate degree + 1 Chebyshev nodes mapped onto [a, b] (sorted ascending)."""
        if degree < 1:
            raise ValueError("Polynomial degree must be >= 1.")
        n_pts = degree + 1
        k = np.arange(n_pts, dtype=float)
        # Chebyshev-Gauss-Lobatto or standard Gauss nodes mapped to [a, b]
        x_cheb = np.cos((2.0 * k + 1.0) * np.pi / (2.0 * n_pts))
        z_nodes = 0.5 * (self.a + self.b) + 0.5 * (self.b - self.a) * x_cheb
        return np.sort(z_nodes)

    @staticmethod
    def lagrange_eval(
        nodes_x: np.ndarray, values_y: np.ndarray, eval_x: np.ndarray | float
    ) -> np.ndarray:
        """Evaluate Lagrange interpolating polynomial at eval_x."""
        x_nodes = np.asarray(nodes_x, dtype=float)
        y_nodes = np.asarray(values_y, dtype=float)
        x_eval = np.asarray(eval_x, dtype=float)
        scalar_input = x_eval.ndim == 0
        x_1d = np.atleast_1d(x_eval)

        n = x_nodes.shape[0]
        total = np.zeros_like(x_1d, dtype=float)
        for j in range(n):
            basis = np.ones_like(x_1d, dtype=float)
            denom = 1.0
            for m in range(n):
                if m != j:
                    basis *= (x_1d - x_nodes[m])
                    denom *= (x_nodes[j] - x_nodes[m])
            total += y_nodes[j] * (basis / denom)

        return total[0] if scalar_input else total

    @staticmethod
    def divided_differences(nodes_x: np.ndarray, values_y: np.ndarray) -> np.ndarray:
        """Compute Newton divided-difference table top row f[x_0, ..., x_k]."""
        x_nodes = np.asarray(nodes_x, dtype=float)
        n = x_nodes.shape[0]
        table = np.asarray(values_y, dtype=float).copy()
        for j in range(1, n):
            for i in range(n - 1, j - 1, -1):
                denom = x_nodes[i] - x_nodes[i - j]
                if abs(denom) < 1e-18:
                    raise ValueError("Duplicate interpolation nodes detected.")
                table[i] = (table[i] - table[i - 1]) / denom
        return table

    def newton_eval(
        self, nodes_x: np.ndarray, values_y: np.ndarray, eval_x: np.ndarray | float
    ) -> np.ndarray:
        """Evaluate Newton form via Horner's nested scheme at eval_x."""
        x_nodes = np.asarray(nodes_x, dtype=float)
        coeffs = self.divided_differences(x_nodes, values_y)
        x_eval = np.asarray(eval_x, dtype=float)
        scalar_input = x_eval.ndim == 0
        x_1d = np.atleast_1d(x_eval)

        n = coeffs.shape[0]
        poly = np.full_like(x_1d, coeffs[-1], dtype=float)
        for k in range(n - 2, -1, -1):
            poly = poly * (x_1d - x_nodes[k]) + coeffs[k]

        return poly[0] if scalar_input else poly

    def compare_degrees(
        self,
        profile_fn,
        degrees: tuple[int, ...] = (5, 9, 13),
        num_eval_points: int = 1001,
    ) -> tuple[list[InterpolationResult], pd.DataFrame]:
        """Evaluate Lagrange & Newton across degrees on Uniform vs. Chebyshev grids."""
        z_eval = np.linspace(self.a, self.b, num_eval_points)
        v_true = np.asarray(profile_fn(z_eval), dtype=float)

        results: list[InterpolationResult] = []
        rows: list[dict[str, object]] = []

        for deg in degrees:
            node_sets = [
                ("Uniform", self.uniform_nodes(deg)),
                ("Chebyshev", self.chebyshev_nodes(deg)),
            ]
            err_by_type: dict[str, tuple[float, float]] = {}

            for node_label, z_nodes in node_sets:
                v_nodes = np.asarray(profile_fn(z_nodes), dtype=float)
                for scheme_label, eval_fn in [
                    ("Lagrange", self.lagrange_eval),
                    ("Newton", self.newton_eval),
                ]:
                    v_hat = eval_fn(z_nodes, v_nodes, z_eval)
                    diff = v_true - v_hat
                    max_err = float(np.max(np.abs(diff)))
                    rms_err = float(np.sqrt(np.mean(diff ** 2)))
                    results.append(
                        InterpolationResult(
                            scheme=scheme_label,
                            node_type=node_label,
                            degree=int(deg),
                            nodes_z=z_nodes,
                            values_v=v_nodes,
                            eval_z=z_eval,
                            interpolated_v=v_hat,
                            max_error=max_err,
                            rms_error=rms_err,
                        )
                    )
                    if scheme_label == "Newton":
                        err_by_type[node_label] = (max_err, rms_err)
                    rows.append(
                        {
                            "degree": int(deg),
                            "node_type": node_label,
                            "scheme": scheme_label,
                            "max_error_mps": max_err,
                            "rms_error_mps": rms_err,
                        }
                    )

            unif_max, unif_rms = err_by_type["Uniform"]
            cheb_max, cheb_rms = err_by_type["Chebyshev"]
            max_red = unif_max / cheb_max if cheb_max > 0.0 else float("inf")
            rms_red = unif_rms / cheb_rms if cheb_rms > 0.0 else float("inf")
            for r in rows[-4:]:
                r["cheb_max_reduction_x"] = max_red
                r["cheb_rms_reduction_x"] = rms_red

        return results, pd.DataFrame(rows)
