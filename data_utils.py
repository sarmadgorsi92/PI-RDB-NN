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

def generate_training_data(L, N_f, N_b, N_fs, lb, ub, aoa_deg):
    # aoa_deg: scalar value (degrees)
    aoa_val = float(aoa_deg)

    x_airfoil, y_airfoil = get_airfoil_points(N_b=N_b)
    x_b_np = np.stack((x_airfoil, y_airfoil), axis=1)
    aoa_b = np.full((x_b_np.shape[0], 1), aoa_val)
    x_b_np = np.concatenate([x_b_np, aoa_b], axis=1)
    x_b = torch.tensor(x_b_np, dtype=torch.float32)

    airfoil_path = Path(np.stack((x_airfoil, y_airfoil), axis=1))
    sampler = qmc.LatinHypercube(d=2)
    x_f = qmc.scale(sampler.random(N_f), lb, ub)
    inside = airfoil_path.contains_points(x_f)
    x_f = x_f[~inside]
    N_f = x_f.shape[0]
    aoa_f = np.full((N_f, 1), aoa_val)
    x_f = np.concatenate([x_f, aoa_f], axis=1)
    x_f = torch.tensor(x_f, dtype=torch.float32, requires_grad=True)
    x_f_norm = x_f.clone()
    x_f_norm[:, 0] /= L
    x_f_norm[:, 1] /= L
    x_f = x_f_norm

    # Inlet
    y_inlet = np.linspace(lb[1], ub[1], N_fs)
    x_inlet = lb[0] * np.ones_like(y_inlet)
    aoa_inlet = np.full_like(x_inlet, aoa_val)
    x_inlet = torch.tensor(np.vstack([x_inlet, y_inlet, aoa_inlet]).T, dtype=torch.float32)
    x_inlet_norm = x_inlet.clone()
    x_inlet_norm[:, 0] /= L
    x_inlet_norm[:, 1] /= L
    x_inlet = x_inlet_norm

    # Outlet
    y_outlet = np.linspace(lb[1], ub[1], N_fs)
    x_outlet = ub[0] * np.ones_like(y_outlet)
    aoa_outlet = np.full_like(x_outlet, aoa_val)
    x_outlet = torch.tensor(np.vstack([x_outlet, y_outlet, aoa_outlet]).T, dtype=torch.float32)
    x_outlet_norm = x_outlet.clone()
    x_outlet_norm[:, 0] /= L
    x_outlet_norm[:, 1] /= L
    x_outlet = x_outlet_norm

    # Top
    x_top = np.linspace(lb[0], ub[0], N_fs)
    y_top = ub[1] * np.ones_like(x_top)
    aoa_top = np.full_like(x_top, aoa_val)
    x_top = torch.tensor(np.vstack([x_top, y_top, aoa_top]).T, dtype=torch.float32)
    x_top_norm = x_top.clone()
    x_top_norm[:, 0] /= L
    x_top_norm[:, 1] /= L
    x_top = x_top_norm

    # Bottom
    x_bottom = np.linspace(lb[0], ub[0], N_fs)
    y_bottom = lb[1] * np.ones_like(x_bottom)
    aoa_bottom = np.full_like(x_bottom, aoa_val)
    x_bottom = torch.tensor(np.vstack([x_bottom, y_bottom, aoa_bottom]).T, dtype=torch.float32)
    x_bottom_norm = x_bottom.clone()
    x_bottom_norm[:, 0] /= L
    x_bottom_norm[:, 1] /= L
    x_bottom = x_bottom_norm

    return x_f, x_b, x_inlet, x_outlet, x_top, x_bottom, x_b

def load_steady_data(filename, L=1.0, U_inf=171.5, rho=1.225, aoa_deg=0):
    data = np.loadtxt(filename, skiprows=1)
    x_data = data[:, 1] / L
    y_data = data[:, 2] / L
    p_data = data[:, 3] / (rho * U_inf ** 2)
    u_data = data[:, 4] / U_inf
    v_data = data[:, 5] / U_inf
    aoa_col = np.full_like(x_data, float(aoa_deg))
    coords = torch.tensor(np.stack((x_data, y_data, aoa_col), axis=1), dtype=torch.float32)
    values = torch.tensor(np.stack((u_data, v_data, p_data), axis=1), dtype=torch.float32)
    return coords, values