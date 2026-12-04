from __future__ import annotations

from dataclasses import dataclass
import time
import numpy as np
import pandas as pd


@dataclass
class LinearSolverResult:
    method: str
    x: np.ndarray
    iterations: int
    converged: bool
    residual_norm: float
    diff_vs_numpy: float
    runtime_ms: float
    cond_a: float


class LinearSolverSuite:
    """Direct and iterative linear solvers for A @ x = b and Tikhonov inversion."""

    def __init__(
        self,
        tol: float = 1e-12,
        max_iter: int = 5000,
        omega: float = 1.15,
    ) -> None:
        self.tol = tol
        self.max_iter = max_iter
        self.omega = omega

    @staticmethod
    def condition_number(A: np.ndarray) -> float:
        """Compute 2-norm condition number cond_2(A) via singular values."""
        return float(np.linalg.cond(A, p=2))

    @staticmethod
    def residual_norm(A: np.ndarray, x: np.ndarray, b: np.ndarray) -> float:
        """Compute Euclidean residual norm ||A @ x - b||_2."""
        return float(np.linalg.norm(A @ x - b, ord=2))

    def gaussian_elimination_pivoting(
        self, A: np.ndarray, b: np.ndarray
    ) -> np.ndarray:
        """Solve A @ x = b using Gaussian elimination with partial pivoting."""
        M = np.asarray(A, dtype=float).copy()
        rhs = np.asarray(b, dtype=float).copy()
        n = M.shape[0]
        if M.shape[1] != n or rhs.shape[0] != n:
            raise ValueError("Matrix A must be square and compatible with vector b.")

        for k in range(n - 1):
            pivot_row = k + int(np.argmax(np.abs(M[k:, k])))
            if abs(M[pivot_row, k]) < 1e-15:
                raise np.linalg.LinAlgError("Matrix is singular or nearly singular.")
            if pivot_row != k:
                M[[k, pivot_row]] = M[[pivot_row, k]]
                rhs[[k, pivot_row]] = rhs[[pivot_row, k]]

            factors = M[k + 1 :, k] / M[k, k]
            M[k + 1 :, k:] -= factors[:, None] * M[k, k:][None, :]
            rhs[k + 1 :] -= factors * rhs[k]

        if abs(M[n - 1, n - 1]) < 1e-15:
            raise np.linalg.LinAlgError("Zero pivot encountered during back substitution.")

        x = np.zeros(n, dtype=float)
        for i in range(n - 1, -1, -1):
            x[i] = (rhs[i] - np.dot(M[i, i + 1 :], x[i + 1 :])) / M[i, i]
        return x

    def lu_factorize(self, A: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute P @ A = L @ U using Doolittle LU with partial pivoting."""
        U = np.asarray(A, dtype=float).copy()
        n = U.shape[0]
        if U.shape[1] != n:
            raise ValueError("Matrix A must be square for LU factorization.")

        L = np.eye(n, dtype=float)
        P = np.eye(n, dtype=float)

        for k in range(n - 1):
            pivot_row = k + int(np.argmax(np.abs(U[k:, k])))
            if abs(U[pivot_row, k]) < 1e-15:
                raise np.linalg.LinAlgError("Singular matrix encountered in LU.")
            if pivot_row != k:
                U[[k, pivot_row]] = U[[pivot_row, k]]
                P[[k, pivot_row]] = P[[pivot_row, k]]
                if k > 0:
                    L[[k, pivot_row], :k] = L[[pivot_row, k], :k]

            for i in range(k + 1, n):
                L[i, k] = U[i, k] / U[k, k]
                U[i, k:] -= L[i, k] * U[k, k:]

        if abs(U[n - 1, n - 1]) < 1e-15:
            raise np.linalg.LinAlgError("Zero diagonal entry in U.")
        return P, L, U

    def lu_solve(self, A: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Solve A @ x = b via P @ A = L @ U."""
        P, L, U = self.lu_factorize(A)
        rhs = P @ np.asarray(b, dtype=float)
        n = rhs.shape[0]

        y = np.zeros(n, dtype=float)
        for i in range(n):
            y[i] = rhs[i] - np.dot(L[i, :i], y[:i])

        x = np.zeros(n, dtype=float)
        for i in range(n - 1, -1, -1):
            x[i] = (y[i] - np.dot(U[i, i + 1 :], x[i + 1 :])) / U[i, i]
        return x

    def jacobi_solve(
        self, A: np.ndarray, b: np.ndarray, x0: np.ndarray | None = None
    ) -> tuple[np.ndarray, int, bool]:
        """Solve A @ x = b using Jacobi iteration."""
        A_mat = np.asarray(A, dtype=float)
        b_vec = np.asarray(b, dtype=float)
        n = b_vec.shape[0]
        x = np.zeros(n, dtype=float) if x0 is None else np.asarray(x0, dtype=float).copy()
        diag = np.diag(A_mat)
        if np.any(np.abs(diag) < 1e-15):
            raise np.linalg.LinAlgError("Zero diagonal element prevents Jacobi iteration.")

        off_diag = A_mat - np.diag(diag)
        for k in range(1, self.max_iter + 1):
            x_next = (b_vec - off_diag @ x) / diag
            step_diff = float(np.linalg.norm(x_next - x, ord=2))
            res = self.residual_norm(A_mat, x_next, b_vec)
            x = x_next
            if not np.all(np.isfinite(x)):
                return x, k, False
            if step_diff < self.tol and res < self.tol:
                return x, k, True
        return x, self.max_iter, False

    def gauss_seidel_solve(
        self, A: np.ndarray, b: np.ndarray, x0: np.ndarray | None = None
    ) -> tuple[np.ndarray, int, bool]:
        """Solve A @ x = b using Gauss-Seidel iteration."""
        A_mat = np.asarray(A, dtype=float)
        b_vec = np.asarray(b, dtype=float)
        n = b_vec.shape[0]
        x = np.zeros(n, dtype=float) if x0 is None else np.asarray(x0, dtype=float).copy()
        if np.any(np.abs(np.diag(A_mat)) < 1e-15):
            raise np.linalg.LinAlgError("Zero diagonal element prevents Gauss-Seidel.")

        for k in range(1, self.max_iter + 1):
            x_prev = x.copy()
            for i in range(n):
                s1 = np.dot(A_mat[i, :i], x[:i])
                s2 = np.dot(A_mat[i, i + 1 :], x_prev[i + 1 :])
                x[i] = (b_vec[i] - s1 - s2) / A_mat[i, i]
            step_diff = float(np.linalg.norm(x - x_prev, ord=2))
            res = self.residual_norm(A_mat, x, b_vec)
            if not np.all(np.isfinite(x)):
                return x, k, False
            if step_diff < self.tol and res < self.tol:
                return x, k, True
        return x, self.max_iter, False

    def sor_solve(
        self,
        A: np.ndarray,
        b: np.ndarray,
        omega: float | None = None,
        x0: np.ndarray | None = None,
    ) -> tuple[np.ndarray, int, bool]:
        """Solve A @ x = b using Successive Over-Relaxation (SOR)."""
        A_mat = np.asarray(A, dtype=float)
        b_vec = np.asarray(b, dtype=float)
        w = self.omega if omega is None else float(omega)
        n = b_vec.shape[0]
        x = np.zeros(n, dtype=float) if x0 is None else np.asarray(x0, dtype=float).copy()
        if np.any(np.abs(np.diag(A_mat)) < 1e-15):
            raise np.linalg.LinAlgError("Zero diagonal element prevents SOR.")

        for k in range(1, self.max_iter + 1):
            x_prev = x.copy()
            for i in range(n):
                s1 = np.dot(A_mat[i, :i], x[:i])
                s2 = np.dot(A_mat[i, i + 1 :], x_prev[i + 1 :])
                x_gs = (b_vec[i] - s1 - s2) / A_mat[i, i]
                x[i] = (1.0 - w) * x_prev[i] + w * x_gs
            step_diff = float(np.linalg.norm(x - x_prev, ord=2))
            res = self.residual_norm(A_mat, x, b_vec)
            if not np.all(np.isfinite(x)):
                return x, k, False
            if step_diff < self.tol and res < self.tol:
                return x, k, True
        return x, self.max_iter, False

    def evaluate_all_solvers(
        self, A: np.ndarray, b: np.ndarray, omega: float | None = None
    ) -> list[LinearSolverResult]:
        """Benchmark all implemented solvers against numpy.linalg.solve."""
        A_mat = np.asarray(A, dtype=float)
        b_vec = np.asarray(b, dtype=float)
        x_ref = np.linalg.solve(A_mat, b_vec)
        cond_a = self.condition_number(A_mat)
        results: list[LinearSolverResult] = []

        direct_specs = [
            ("Gaussian Elim. (Pivoting)", self.gaussian_elimination_pivoting),
            ("LU Factorization", self.lu_solve),
        ]
        for name, fn in direct_specs:
            t0 = time.perf_counter()
            x_sol = fn(A_mat, b_vec)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            results.append(
                LinearSolverResult(
                    method=name,
                    x=x_sol,
                    iterations=0,
                    converged=True,
                    residual_norm=self.residual_norm(A_mat, x_sol, b_vec),
                    diff_vs_numpy=float(np.max(np.abs(x_sol - x_ref))),
                    runtime_ms=dt_ms,
                    cond_a=cond_a,
                )
            )

        iter_specs = [
            ("Jacobi Iteration", lambda: self.jacobi_solve(A_mat, b_vec)),
            ("Gauss-Seidel", lambda: self.gauss_seidel_solve(A_mat, b_vec)),
            ("SOR", lambda: self.sor_solve(A_mat, b_vec, omega=omega)),
        ]
        for name, runner in iter_specs:
            t0 = time.perf_counter()
            x_sol, iters, conv = runner()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            diff_np = (
                float(np.max(np.abs(x_sol - x_ref)))
                if np.all(np.isfinite(x_sol))
                else float("nan")
            )
            res_val = (
                self.residual_norm(A_mat, x_sol, b_vec)
                if np.all(np.isfinite(x_sol))
                else float("nan")
            )
            results.append(
                LinearSolverResult(
                    method=name,
                    x=x_sol,
                    iterations=iters,
                    converged=conv,
                    residual_norm=res_val,
                    diff_vs_numpy=diff_np,
                    runtime_ms=dt_ms,
                    cond_a=cond_a,
                )
            )
        return results

    def results_to_dataframe(
        self,
        results: list[LinearSolverResult],
        grid_label: str,
        lam: float,
    ) -> pd.DataFrame:
        """Convert solver benchmark results to a Pandas DataFrame."""
        rows = []
        for r in results:
            rows.append(
                {
                    "solver": r.method,
                    "grid": grid_label,
                    "lambda": lam,
                    "iterations": "Direct" if r.iterations == 0 else r.iterations,
                    "converged": r.converged,
                    "residual_l2": r.residual_norm,
                    "max_diff_vs_numpy": r.diff_vs_numpy,
                    "runtime_ms": r.runtime_ms,
                    "cond_2_A": r.cond_a,
                }
            )
        return pd.DataFrame(rows)
