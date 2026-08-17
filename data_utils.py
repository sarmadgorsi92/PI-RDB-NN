import os
import torch
import numpy as np
from scipy.stats import qmc
from matplotlib.path import Path


def get_airfoil_points(N_b=8000):
    theta = np.linspace(0, np.pi, N_b // 2)
    x = 0.5 * (1 - np.cos(theta))
    sqrt_x = np.sqrt(x)
    poly = -0.1015 * x ** 4 + 0.2843 * x ** 3 - 0.3576 * x ** 2 - 0.1221 * x + 0.2969 * sqrt_x
    y_upper = 0.6 * poly
    y_lower = -0.6 * poly
    x_airfoil = np.concatenate([x, x[::-1]])
    y_airfoil = np.concatenate([y_upper, y_lower[::-1]])
    return x_airfoil, y_airfoil


def _normalize_time(t_values, t_min, t_max):
    dt = max(float(t_max) - float(t_min), 1e-12)
    return (t_values - float(t_min)) / dt


def _sample_domain_points_outside_airfoil(N, lb, ub, airfoil_path):
    sampler = qmc.LatinHypercube(d=2)
    points = qmc.scale(sampler.random(N), lb, ub)
    inside = airfoil_path.contains_points(points)
    return points[~inside]


def generate_training_data(
    L,
    N_f,
    N_b,
    N_fs,
    lb,
    ub,
    t_min,
    t_max,
    N_ic=None,
    normalize_time=True,
):
    # MODIFIED: time-conditioned training data for unsteady flow (x, y, t)
    if N_ic is None:
        N_ic = N_fs

    x_airfoil, y_airfoil = get_airfoil_points(N_b=N_b)
    airfoil_xy = np.stack((x_airfoil, y_airfoil), axis=1)
    airfoil_path = Path(airfoil_xy)

    # Airfoil wall points (x_b) across random times
    t_b = np.random.uniform(t_min, t_max, size=(airfoil_xy.shape[0], 1))
    x_b_np = np.concatenate([airfoil_xy, t_b], axis=1)

    # Interior collocation points in space-time
    x_f_xy = _sample_domain_points_outside_airfoil(N_f, lb, ub, airfoil_path)
    t_f = np.random.uniform(t_min, t_max, size=(x_f_xy.shape[0], 1))
    x_f_np = np.concatenate([x_f_xy, t_f], axis=1)

    # Initial-condition points at t = 0
    x_ic_xy = _sample_domain_points_outside_airfoil(N_ic, lb, ub, airfoil_path)
    t_ic = np.zeros((x_ic_xy.shape[0], 1), dtype=np.float64)
    x_ic_np = np.concatenate([x_ic_xy, t_ic], axis=1)

    # Far-field boundaries sampled in time
    y_inlet = np.linspace(lb[1], ub[1], N_fs)
    x_inlet = lb[0] * np.ones_like(y_inlet)
    t_inlet = np.random.uniform(t_min, t_max, size=N_fs)
    x_inlet_np = np.vstack([x_inlet, y_inlet, t_inlet]).T

    y_outlet = np.linspace(lb[1], ub[1], N_fs)
    x_outlet = ub[0] * np.ones_like(y_outlet)
    t_outlet = np.random.uniform(t_min, t_max, size=N_fs)
    x_outlet_np = np.vstack([x_outlet, y_outlet, t_outlet]).T

    x_top = np.linspace(lb[0], ub[0], N_fs)
    y_top = ub[1] * np.ones_like(x_top)
    t_top = np.random.uniform(t_min, t_max, size=N_fs)
    x_top_np = np.vstack([x_top, y_top, t_top]).T

    x_bottom = np.linspace(lb[0], ub[0], N_fs)
    y_bottom = lb[1] * np.ones_like(x_bottom)
    t_bottom = np.random.uniform(t_min, t_max, size=N_fs)
    x_bottom_np = np.vstack([x_bottom, y_bottom, t_bottom]).T

    # Normalize x, y by L; optionally normalize t to [0, 1]
    for arr in [x_f_np, x_b_np, x_inlet_np, x_outlet_np, x_top_np, x_bottom_np, x_ic_np]:
        arr[:, 0] /= L
        arr[:, 1] /= L
        if normalize_time:
            arr[:, 2] = _normalize_time(arr[:, 2], t_min, t_max)

    x_f = torch.tensor(x_f_np, dtype=torch.float32, requires_grad=True)
    x_b = torch.tensor(x_b_np, dtype=torch.float32)
    x_inlet = torch.tensor(x_inlet_np, dtype=torch.float32)
    x_outlet = torch.tensor(x_outlet_np, dtype=torch.float32)
    x_top = torch.tensor(x_top_np, dtype=torch.float32)
    x_bottom = torch.tensor(x_bottom_np, dtype=torch.float32)
    x_ic = torch.tensor(x_ic_np, dtype=torch.float32)

    airfoil_points = x_b.clone()
    return x_f, x_b, x_inlet, x_outlet, x_top, x_bottom, x_ic, airfoil_points


def load_unsteady_data(
    filename,
    L=1.0,
    U_inf=171.5,
    rho=1.225,
    t_min=0.0,
    t_max=1.0,
    normalize_time=True,
    time_override=None,
):
    if not os.path.exists(filename):
        raise FileNotFoundError(filename)

    data = np.loadtxt(filename, skiprows=1)
    if data.ndim == 1:
        data = data[None, :]

    # MODIFIED: support both unsteady [id x y t p u v] and legacy steady [id x y p u v]
    if data.shape[1] >= 7:
        x_data = data[:, 1] / L
        y_data = data[:, 2] / L
        t_data = data[:, 3]
        p_data = data[:, 4] / (rho * U_inf ** 2)
        u_data = data[:, 5] / U_inf
        v_data = data[:, 6] / U_inf
    elif data.shape[1] >= 6:
        x_data = data[:, 1] / L
        y_data = data[:, 2] / L
        t_data = np.zeros_like(x_data)
        p_data = data[:, 3] / (rho * U_inf ** 2)
        u_data = data[:, 4] / U_inf
        v_data = data[:, 5] / U_inf
    else:
        raise ValueError(f"Unsupported data format in {filename}; expected at least 6 columns")

    if time_override is not None:
        t_data = np.full_like(t_data, float(time_override))

    if normalize_time:
        t_data = _normalize_time(t_data, t_min, t_max)

    coords = torch.tensor(np.stack((x_data, y_data, t_data), axis=1), dtype=torch.float32)
    values = torch.tensor(np.stack((u_data, v_data, p_data), axis=1), dtype=torch.float32)
    return coords, values


def load_steady_data(filename, L=1.0, U_inf=171.5, rho=1.225, aoa_deg=0):
    # Backward-compatible alias for legacy scripts.
    _ = aoa_deg
    return load_unsteady_data(
        filename,
        L=L,
        U_inf=U_inf,
        rho=rho,
        t_min=0.0,
        t_max=1.0,
        normalize_time=False,
        time_override=0.0,
    )
