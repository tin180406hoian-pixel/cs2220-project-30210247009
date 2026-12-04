# CS 2220 (PRJ-14): Seismic Wave Velocity Profile Inversion, Ray-Tracing Travel Time & Moveout Error Analysis

**Student:** Nguyễn Tăng Trọng Tín (ID: `30210247009`)  
**Course:** CS 2220 — Numerical Methods in Computing (`TROY-CS 2220 A`)  
**Repository:** `https://github.com/tin180406hoian-pixel/cs2220-project-30210247009`

## Overview
This repository contains the numerical computing implementation and experimental results for **Project PRJ-14** on a 10-layer sedimentary basin (`Z = 3000 m`, layer velocities `1800–4600 m/s`) and a sonic velocity log (`[0, 3000] m`) featuring a high-velocity carbonate zone around `1550 m` (`1400–1700 m`).

The workflow covers four numerical components:
1. **Linear Inversion & Regularization:** Solving `(G^T G + \lambda I) s = G^T t_obs` across `\lambda in {0, 1e-6, 1e-4, 1e-2, 1e0}` using Gaussian elimination with partial pivoting, LU factorization, Jacobi, Gauss-Seidel, and SOR.
2. **Ray-Parameter Root Finding:** Solving `f(p) = 0` for target offsets `500, 1200, 2000, 3200, 4500 m` under `0 < p < 1 / max(v_i)` using Bisection, Secant, and Newton-Raphson.
3. **Polynomial Interpolation:** Comparing Lagrange and Newton divided-difference interpolation on uniform vs. Chebyshev nodes (`n = 5, 9, 13`) and analyzing Runge oscillations.
4. **Numerical Differentiation & Moveout Error:** Sweeping step size `h` (`1e-9` to `1e1 m`) to observe the floating-point U-curve for `dv/dz`, and comparing 2nd-order NMO vs. 4th-order Taylor moveout up to `X = 4500 m`.

## Repository Structure
- `src/model.py`: Basin model, slowness matrix `G`, sonic velocity profile, and benchmark helpers.
- `src/linear_solvers.py`: Direct and iterative linear solvers.
- `src/root_finders.py`: Nonlinear ray-parameter root finders and travel-time evaluation.
- `src/interpolation.py`: Lagrange and Newton interpolation on uniform and Chebyshev grids.
- `src/differentiation.py`: Finite-difference `h`-sweep and NMO vs. 4th-order Taylor moveout analysis.
- `notebooks/main_analysis.ipynb`: Reproducible experiment notebook generating all CSVs, figures, and dashboard outputs.
- `data/*.csv`: Exported numerical result tables.
- `figures/*.png`, `figures/interactive_dashboard.html`: Static Matplotlib figures and interactive Bokeh dashboard.
- `report/14_30210247009_Nguyen_Tang_Trong_Tin_Final_Report.docx`: Final project report.

## Setup & Run
```bash
pip install -r requirements.txt
jupyter notebook notebooks/main_analysis.ipynb
