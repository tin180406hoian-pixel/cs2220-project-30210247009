from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class SeismicBasinModel:
    """10-layer sedimentary basin model (3000 m) and continuous sonic profile."""

    total_depth: float = 3000.0
    num_layers: int = 10
    min_velocity: float = 1800.0
    max_velocity: float = 4600.0
    num_rays: int = 24
    lambdas: tuple[float, ...] = (0.0, 1e-6, 1e-4, 1e-2, 1.0)
    target_offsets: tuple[float, ...] = (500.0, 1200.0, 2000.0, 3200.0, 4500.0)
    carbonate_interval: tuple[float, float] = (1400.0, 1700.0)
    carbonate_center: float = 1550.0
    random_seed: int = 42

    def __post_init__(self) -> None:
        self.layer_thicknesses = np.full(
            self.num_layers, self.total_depth / self.num_layers, dtype=float
        )
        self.layer_interfaces = np.concatenate(
            ([0.0], np.cumsum(self.layer_thicknesses))
        )
        self.layer_centers = 0.5 * (
            self.layer_interfaces[:-1] + self.layer_interfaces[1:]
        )
        self.true_velocities = np.linspace(
            self.min_velocity, self.max_velocity, self.num_layers
        )
        self.true_slowness = 1.0 / self.true_velocities
        self.G = self._build_ray_path_matrix()

    def _build_ray_path_matrix(self) -> np.ndarray:
        """Construct a deterministic 24 x 10 ray-path length matrix G (meters)."""
        rng = np.random.default_rng(self.random_seed)
        G = np.zeros((self.num_rays, self.num_layers), dtype=float)
        for ray_idx in range(self.num_rays):
            # Vary ray inclination/span across layers to sample shallow to deep intervals
            max_layer = min(
                self.num_layers,
                max(3, int(np.ceil((ray_idx + 1) / self.num_rays * self.num_layers))),
            )
            angle_factor = 1.0 + 0.12 * ((ray_idx % 6) - 2.5)
            jitter = rng.uniform(0.95, 1.05, size=max_layer)
            G[ray_idx, :max_layer] = (
                self.layer_thicknesses[:max_layer] * angle_factor * jitter
            )
        return G

    def forward_travel_times(
        self, slowness: np.ndarray | None = None, noise_rel: float = 0.0
    ) -> np.ndarray:
        """Compute forward travel times t = G @ s with optional relative noise."""
        s = self.true_slowness if slowness is None else np.asarray(slowness, dtype=float)
        t = self.G @ s
        if noise_rel > 0.0:
            rng = np.random.default_rng(self.random_seed + 101)
            sigma = noise_rel * np.abs(t)
            t = t + rng.normal(0.0, sigma)
        return t

    def normal_equations(
        self, lam: float, t_obs: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Assemble (G^T G + lambda I) s = G^T t_obs."""
        t_vec = self.forward_travel_times() if t_obs is None else np.asarray(t_obs, dtype=float)
        GTG = self.G.T @ self.G
        A = GTG + float(lam) * np.eye(GTG.shape[0], dtype=float)
        b = self.G.T @ t_vec
        return A, b

    def sonic_velocity_profile(self, z: np.ndarray | float) -> np.ndarray:
        """Continuous sonic velocity v(z) on [0, 3000] m with carbonate anomaly."""
        z_arr = np.asarray(z, dtype=float)
        # Smooth background compaction from min_velocity to max_velocity
        frac = np.clip(z_arr / self.total_depth, 0.0, 1.0)
        background = self.min_velocity + (self.max_velocity - self.min_velocity) * (
            frac ** 0.85
        )
        # High-velocity carbonate peak around 1550 m within [1400, 1700] m
        z0, z1 = self.carbonate_interval
        half_width = 0.5 * (z1 - z0)
        sigma = half_width / 2.0
        bump = 950.0 * np.exp(-0.5 * ((z_arr - self.carbonate_center) / sigma) ** 2)
        window = np.exp(-0.5 * ((z_arr - self.carbonate_center) / (1.35 * half_width)) ** 6)
        return background + bump * window

    def build_sonic_log_dataframe(self, num_points: int = 301) -> pd.DataFrame:
        """Return a DataFrame sampling depth z and sonic velocity v(z)."""
        z_grid = np.linspace(0.0, self.total_depth, num_points)
        v_grid = self.sonic_velocity_profile(z_grid)
        return pd.DataFrame({"depth_m": z_grid, "velocity_mps": v_grid})

    def refined_basin_model(self, num_layers: int = 20) -> tuple[np.ndarray, np.ndarray]:
        """Build a refined ray-path matrix G_ref and slowness vector s_ref."""
        h_ref = np.full(num_layers, self.total_depth / num_layers, dtype=float)
        v_ref = np.linspace(self.min_velocity, self.max_velocity, num_layers)
        s_ref = 1.0 / v_ref
        rng = np.random.default_rng(self.random_seed + 7)
        num_rays_ref = max(self.num_rays, num_layers + 14)
        G_ref = np.zeros((num_rays_ref, num_layers), dtype=float)
        for ray_idx in range(num_rays_ref):
            max_layer = min(
                num_layers,
                max(4, int(np.ceil((ray_idx + 1) / num_rays_ref * num_layers))),
            )
            angle_factor = 1.0 + 0.1 * ((ray_idx % 5) - 2.0)
            jitter = rng.uniform(0.96, 1.04, size=max_layer)
            G_ref[ray_idx, :max_layer] = h_ref[:max_layer] * angle_factor * jitter
        return G_ref, s_ref
