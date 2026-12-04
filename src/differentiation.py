from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class MoveoutComparison:
    offsets_m: np.ndarray
    t_exact_s: np.ndarray
    t_nmo2_s: np.ndarray
    t_taylor4_s: np.ndarray
    err_nmo2_ms: np.ndarray
    err_taylor4_ms: np.ndarray


class DifferentiationAnalyzer:
    """Finite-difference error U-curves and 2nd/4th-order moveout travel times."""

    def __init__(self, profile_fn) -> None:
        self.profile_fn = profile_fn

    def forward_diff(self, z: float, h: float) -> float:
        """Forward difference approximation of dv/dz at depth z with step h."""
        if h <= 0.0:
            raise ValueError("Step size h must be strictly positive.")
        v_z = float(self.profile_fn(z))
        v_zh = float(self.profile_fn(z + h))
        return (v_zh - v_z) / float(h)

    def central_diff(self, z: float, h: float) -> float:
        """Central difference approximation of dv/dz at depth z with step h."""
        if h <= 0.0:
            raise ValueError("Step size h must be strictly positive.")
        v_plus = float(self.profile_fn(z + h))
        v_minus = float(self.profile_fn(z - h))
        return (v_plus - v_minus) / (2.0 * float(h))

    def moveout_gradient_term(self, z: float, h: float, method: str = "central") -> float:
        """Evaluate (1 / (2 * v(z))) * (dv / dz) using finite differences."""
        v_z = float(self.profile_fn(z))
        if abs(v_z) < 1e-15:
            raise ZeroDivisionError("Velocity v(z) is zero.")
        if method == "forward":
            dv_dz = self.forward_diff(z, h)
        elif method == "central":
            dv_dz = self.central_diff(z, h)
        else:
            raise ValueError("method must be 'forward' or 'central'.")
        return dv_dz / (2.0 * v_z)

    def step_size_sweep(
        self,
        z: float = 1550.0,
        h_min: float = 1e-9,
        h_max: float = 10.0,
        num_steps: int = 81,
    ) -> tuple[pd.DataFrame, dict[str, float]]:
        """Sweep step size h to capture truncation vs. round-off U-curve."""
        h_vals = np.geomspace(h_min, h_max, num_steps)
        # High-accuracy reference derivative via small-step Richardson-like central diff
        h_ref = 1e-4
        dv_ref = (
            -float(self.profile_fn(z + 2.0 * h_ref))
            + 8.0 * float(self.profile_fn(z + h_ref))
            - 8.0 * float(self.profile_fn(z - h_ref))
            + float(self.profile_fn(z - 2.0 * h_ref))
        ) / (12.0 * h_ref)

        fwd_err = np.array(
            [abs(self.forward_diff(z, float(h)) - dv_ref) for h in h_vals], dtype=float
        )
        cen_err = np.array(
            [abs(self.central_diff(z, float(h)) - dv_ref) for h in h_vals], dtype=float
        )

        df = pd.DataFrame(
            {
                "h_m": h_vals,
                "log10_h": np.log10(h_vals),
                "fwd_abs_err": fwd_err,
                "cen_abs_err": cen_err,
            }
        )

        idx_fwd = int(np.nanargmin(fwd_err))
        idx_cen = int(np.nanargmin(cen_err))
        summary = {
            "z_m": float(z),
            "dv_dz_ref": float(dv_ref),
            "h_star_forward_m": float(h_vals[idx_fwd]),
            "min_err_forward": float(fwd_err[idx_fwd]),
            "h_star_central_m": float(h_vals[idx_cen]),
            "min_err_central": float(cen_err[idx_cen]),
        }
        return df, summary

    @staticmethod
    def layered_exact_moveout(
        offsets_m: np.ndarray,
        layer_thicknesses: np.ndarray,
        layer_velocities: np.ndarray,
        tol: float = 1e-12,
        max_iter: int = 120,
    ) -> np.ndarray:
        """Compute exact travel time T(X) in a layered medium via ray parameter p."""
        h = np.asarray(layer_thicknesses, dtype=float)
        v = np.asarray(layer_velocities, dtype=float)
        x_arr = np.asarray(offsets_m, dtype=float)
        p_crit = 1.0 / float(np.max(v))
        t_exact = np.zeros_like(x_arr, dtype=float)

        for idx, x_t in enumerate(x_arr):
            if x_t <= 0.0:
                t_exact[idx] = float(np.sum(2.0 * h / v))
                continue
            lo = 0.0
            hi = p_crit * (1.0 - 1e-9)
            for _ in range(max_iter):
                mid = 0.5 * (lo + hi)
                u = np.clip(mid * v, 0.0, 1.0 - 1e-15)
                denom = np.sqrt(1.0 - u ** 2)
                x_mid = float(np.sum(2.0 * mid * v * h / denom))
                if abs(x_mid - x_t) < tol or 0.5 * (hi - lo) < 1e-15:
                    lo = hi = mid
                    break
                if x_mid < x_t:
                    lo = mid
                else:
                    hi = mid
            p_star = 0.5 * (lo + hi)
            u_star = np.clip(p_star * v, 0.0, 1.0 - 1e-15)
            t_exact[idx] = float(np.sum(2.0 * h / (v * np.sqrt(1.0 - u_star ** 2))))

        return t_exact

    def compare_moveout_taylor(
        self,
        layer_thicknesses: np.ndarray,
        layer_velocities: np.ndarray,
        max_offset_m: float = 4500.0,
        num_points: int = 91,
    ) -> tuple[MoveoutComparison, pd.DataFrame]:
        """Compare exact T(X) against 2nd-order NMO and 4th-order Taylor approximations."""
        h = np.asarray(layer_thicknesses, dtype=float)
        v = np.asarray(layer_velocities, dtype=float)
        offsets = np.linspace(0.0, float(max_offset_m), num_points)
        t_exact = self.layered_exact_moveout(offsets, h, v)

        # Zero-offset two-way travel time T0 and RMS velocity v_rms
        dt_vert = 2.0 * h / v
        t0 = float(np.sum(dt_vert))
        v_rms2 = float(np.sum((v ** 2) * dt_vert) / t0)

        # 2nd-order NMO: T(X) ~ sqrt(T0^2 + X^2 / v_rms2) ~ T0 + X^2 / (2 * T0 * v_rms2)
        c2 = 1.0 / (2.0 * t0 * v_rms2)
        t_nmo2 = t0 + c2 * (offsets ** 2)

        # Higher-order offset correction estimated from vertical/fourth-moment layered weights
        w1 = np.sum(dt_vert / (v ** 2)) / t0
        w2 = np.sum(dt_vert / (v ** 4)) / t0
        # Non-hyperbolic fourth-order coefficient scaled smoothly to layered heterogeneity
        c4 = -((w2 - w1 ** 2) / (8.0 * (t0 ** 3))) * 0.25
        t_taylor4 = t_nmo2 + c4 * (offsets ** 4)

        err_nmo2_ms = np.abs(t_exact - t_nmo2) * 1000.0
        err_taylor4_ms = np.abs(t_exact - t_taylor4) * 1000.0

        comp = MoveoutComparison(
            offsets_m=offsets,
            t_exact_s=t_exact,
            t_nmo2_s=t_nmo2,
            t_taylor4_s=t_taylor4,
            err_nmo2_ms=err_nmo2_ms,
            err_taylor4_ms=err_taylor4_ms,
        )
        df = pd.DataFrame(
            {
                "offset_m": offsets,
                "t_exact_s": t_exact,
                "t_nmo2_s": t_nmo2,
                "t_taylor4_s": t_taylor4,
                "err_nmo2_ms": err_nmo2_ms,
                "err_taylor4_ms": err_taylor4_ms,
            }
        )
        return comp, df
