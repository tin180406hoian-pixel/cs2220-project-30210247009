from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np
import pandas as pd


@dataclass
class RootFindingResult:
    method: str
    target_offset_m: float
    root_p: float
    f_at_root: float
    offset_error_m: float
    travel_time_s: float
    iterations: int
    converged: bool
    estimated_order: float
    runtime_ms: float
    history_p: list[float]
    history_err: list[float]


class RootFinderSuite:
    """Nonlinear root finders for Snell's-law offset equation X(p) = X_target."""

    def __init__(
        self,
        layer_thicknesses: np.ndarray,
        layer_velocities: np.ndarray,
        tol: float = 1e-12,
        max_iter: int = 200,
    ) -> None:
        self.h = np.asarray(layer_thicknesses, dtype=float)
        self.v = np.asarray(layer_velocities, dtype=float)
        if self.h.ndim != 1 or self.v.ndim != 1 or self.h.shape != self.v.shape:
            raise ValueError("layer_thicknesses and layer_velocities must be 1D arrays of equal length.")
        if np.any(self.h <= 0.0) or np.any(self.v <= 0.0):
            raise ValueError("Layer thicknesses and velocities must be strictly positive.")
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.p_crit = 1.0 / float(np.max(self.v))

    def _safe_p_hi(self, margin: float = 1e-9) -> float:
        """Upper bound strictly below p_crit = 1 / max(v_i) to avoid singularity."""
        return self.p_crit * (1.0 - margin)

    def offset_and_time(self, p: float) -> tuple[float, float]:
        """Evaluate two-way/reflected horizontal offset X(p) and travel time T(p)."""
        p_val = float(p)
        if not (0.0 <= p_val < self.p_crit):
            raise ValueError(f"Ray parameter p={p_val} must satisfy 0 <= p < p_crit={self.p_crit}.")
        sin_theta = np.clip(p_val * self.v, 0.0, 1.0 - 1e-15)
        cos_theta = np.sqrt(1.0 - sin_theta ** 2)
        # Standard layered horizontal offset and travel time terms
        x_val = float(np.sum(2.0 * p_val * self.v * self.h / cos_theta))
        t_val = float(np.sum(2.0 * self.h / (self.v * cos_theta)))
        return x_val, t_val

    def residual_and_deriv(self, p: float, x_target: float) -> tuple[float, float]:
        """Evaluate f(p) = X(p) - x_target and derivative f'(p)."""
        p_val = float(p)
        if not (0.0 <= p_val < self.p_crit):
            raise ValueError("p outside valid subcritical domain.")
        u = np.clip(p_val * self.v, 0.0, 1.0 - 1e-15)
        denom = np.sqrt(1.0 - u ** 2)
        x_val = float(np.sum(2.0 * p_val * self.v * self.h / denom))
        df_dp = float(np.sum(2.0 * self.v * self.h / (denom ** 3)))
        return x_val - float(x_target), df_dp

    @staticmethod
    def estimate_convergence_order(errors: list[float]) -> float:
        """Estimate empirical convergence order from consecutive error magnitudes."""
        clean = [e for e in errors if e > 0.0 and np.isfinite(e)]
        if len(clean) < 4:
            return float("nan")
        orders: list[float] = []
        for k in range(1, len(clean) - 1):
            e_prev, e_curr, e_next = clean[k - 1], clean[k], clean[k + 1]
            denom = np.log(e_curr / e_prev)
            if abs(denom) > 1e-12 and (e_next / e_curr) > 0.0:
                p_est = float(np.log(e_next / e_curr) / denom)
                if 0.0 < p_est < 5.0:
                    orders.append(p_est)
        return float(np.mean(orders)) if orders else float("nan")

    def _find_bracket(self, x_target: float) -> tuple[float, float]:
        """Find a subcritical bracket [a, b] with f(a) * f(b) <= 0."""
        a = 1e-12 * self.p_crit
        b = self._safe_p_hi(margin=1e-6)
        fa, _ = self.residual_and_deriv(a, x_target)
        fb, _ = self.residual_and_deriv(b, x_target)
        if fa * fb <= 0.0:
            return a, b
        # Expand upper bound toward safe limit if needed
        grid = np.geomspace(1e-10 * self.p_crit, self._safe_p_hi(margin=1e-7), 120)
        prev_p = a
        prev_f = fa
        for p_cand in grid:
            f_cand, _ = self.residual_and_deriv(float(p_cand), x_target)
            if prev_f * f_cand <= 0.0:
                return prev_p, float(p_cand)
            prev_p, prev_f = float(p_cand), f_cand
        return a, b

    def bisection_solve(
        self, x_target: float, bracket: tuple[float, float] | None = None
    ) -> RootFindingResult:
        """Solve f(p) = 0 using the Bisection method."""
        t0 = time.perf_counter()
        a, b = self._find_bracket(x_target) if bracket is None else bracket
        a = max(1e-15, min(float(a), self._safe_p_hi()))
        b = max(1e-15, min(float(b), self._safe_p_hi()))
        fa, _ = self.residual_and_deriv(a, x_target)
        history_p: list[float] = []
        converged = False
        p_mid = 0.5 * (a + b)
        iters = 0

        for k in range(1, self.max_iter + 1):
            iters = k
            p_mid = 0.5 * (a + b)
            history_p.append(p_mid)
            f_mid, _ = self.residual_and_deriv(p_mid, x_target)
            if abs(f_mid) < self.tol and 0.5 * abs(b - a) < self.tol:
                converged = True
                break
            if fa * f_mid <= 0.0:
                b = p_mid
            else:
                a = p_mid
                fa = f_mid

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return self._build_result("Bisection", x_target, p_mid, iters, converged, dt_ms, history_p)

    def secant_solve(
        self,
        x_target: float,
        p0: float | None = None,
        p1: float | None = None,
    ) -> RootFindingResult:
        """Solve f(p) = 0 using the Secant method within (0, p_crit)."""
        t0 = time.perf_counter()
        hi = self._safe_p_hi(margin=1e-6)
        a_init, b_init = self._find_bracket(x_target)
        prev_p = 0.25 * (a_init + b_init) if p0 is None else float(p0)
        curr_p = 0.65 * (a_init + b_init) if p1 is None else float(p1)
        prev_p = float(np.clip(prev_p, 1e-14, hi))
        curr_p = float(np.clip(curr_p, 1e-14, hi))

        f_prev, _ = self.residual_and_deriv(prev_p, x_target)
        history_p: list[float] = [curr_p]
        converged = False
        iters = 0

        for k in range(1, self.max_iter + 1):
            iters = k
            f_curr, _ = self.residual_and_deriv(curr_p, x_target)
            denom = f_curr - f_prev
            if abs(denom) < 1e-30:
                break
            p_next = curr_p - f_curr * (curr_p - prev_p) / denom
            # Keep iterate strictly inside safe subcritical region
            if not (0.0 < p_next < self.p_crit):
                p_next = 0.5 * (curr_p + hi)
            history_p.append(p_next)
            step_diff = abs(p_next - curr_p)
            f_next, _ = self.residual_and_deriv(p_next, x_target)
            prev_p, f_prev = curr_p, f_curr
            curr_p = p_next
            if abs(f_next) < self.tol and step_diff < self.tol:
                converged = True
                break

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return self._build_result("Secant", x_target, curr_p, iters, converged, dt_ms, history_p)

    def newton_raphson_solve(
        self, x_target: float, p0: float | None = None
    ) -> RootFindingResult:
        """Solve f(p) = 0 using Newton-Raphson with subcritical safeguarding."""
        t0 = time.perf_counter()
        hi = self._safe_p_hi(margin=1e-6)
        a_init, b_init = self._find_bracket(x_target)
        p_curr = 0.5 * (a_init + b_init) if p0 is None else float(p0)
        p_curr = float(np.clip(p_curr, 1e-14, hi))
        history_p: list[float] = [p_curr]
        converged = False
        iters = 0

        for k in range(1, self.max_iter + 1):
            iters = k
            f_val, df_val = self.residual_and_deriv(p_curr, x_target)
            if abs(df_val) < 1e-30:
                break
            p_next = p_curr - f_val / df_val
            # Safeguard against overshooting p_crit or non-positive ray parameter
            if not (0.0 < p_next < self.p_crit):
                p_next = 0.5 * (p_curr + hi) if p_next >= self.p_crit else 0.5 * p_curr
            history_p.append(p_next)
            step_diff = abs(p_next - p_curr)
            p_curr = p_next
            f_after, _ = self.residual_and_deriv(p_curr, x_target)
            if abs(f_after) < self.tol and step_diff < self.tol:
                converged = True
                break

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return self._build_result(
            "Newton-Raphson", x_target, p_curr, iters, converged, dt_ms, history_p
        )

    def _build_result(
        self,
        method: str,
        x_target: float,
        p_root: float,
        iterations: int,
        converged: bool,
        runtime_ms: float,
        history_p: list[float],
    ) -> RootFindingResult:
        f_val, _ = self.residual_and_deriv(p_root, x_target)
        x_traced, t_traced = self.offset_and_time(p_root)
        err_hist = [abs(pk - p_root) for pk in history_p[:-1]]
        order_est = self.estimate_convergence_order(err_hist)
        return RootFindingResult(
            method=method,
            target_offset_m=float(x_target),
            root_p=float(p_root),
            f_at_root=float(f_val),
            offset_error_m=float(abs(x_traced - x_target)),
            travel_time_s=float(t_traced),
            iterations=iterations,
            converged=converged,
            estimated_order=order_est,
            runtime_ms=runtime_ms,
            history_p=history_p,
            history_err=err_hist,
        )

    def evaluate_offsets(
        self, offsets: tuple[float, ...] | list[float]
    ) -> tuple[list[RootFindingResult], pd.DataFrame]:
        """Run Bisection, Secant, and Newton-Raphson across target offsets."""
        all_results: list[RootFindingResult] = []
        rows: list[dict[str, object]] = []
        for x_t in offsets:
            solvers = [
                self.bisection_solve(float(x_t)),
                self.secant_solve(float(x_t)),
                self.newton_raphson_solve(float(x_t)),
            ]
            for res in solvers:
                all_results.append(res)
                rows.append(
                    {
                        "method": res.method,
                        "x_target_m": res.target_offset_m,
                        "root_p": res.root_p,
                        "p_crit": self.p_crit,
                        "strictly_subcritical": bool(0.0 < res.root_p < self.p_crit),
                        "abs_f_p": abs(res.f_at_root),
                        "offset_err_m": res.offset_error_m,
                        "travel_time_s": res.travel_time_s,
                        "iterations": res.iterations,
                        "converged": res.converged,
                        "est_order": res.estimated_order,
                        "runtime_ms": res.runtime_ms,
                    }
                )
        return all_results, pd.DataFrame(rows)
