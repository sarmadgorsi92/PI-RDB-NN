import numpy as np
import torch


def _to_device(tensor, model):
    return tensor.to(next(model.parameters()).device)


def _normalize_time(time_value, t_min, t_max):
    return (float(time_value) - float(t_min)) / max(float(t_max) - float(t_min), 1e-12)


def write_results_to_file(
    model,
    lb,
    ub,
    chord,
    U_inf,
    rho,
    output_file='Results_t0.000.dat',
    time_value=0.0,
    nx=251,
    ny=201,
    t_min=0.0,
    t_max=1.0,
):
    # MODIFIED: writes flow field for a chosen time slice t
    x = np.linspace(lb[0], ub[0], nx)
    y = np.linspace(lb[1], ub[1], ny)
    X, Y = np.meshgrid(x, y)

    t_norm = _normalize_time(time_value, t_min, t_max)
    pts = np.stack(
        [
            (X.reshape(-1) / chord),
            (Y.reshape(-1) / chord),
            np.full(X.size, t_norm),
        ],
        axis=1,
    )

    pts_torch = _to_device(torch.tensor(pts, dtype=torch.float32), model)
    with torch.no_grad():
        pred = model(pts_torch)

    u = pred[:, 0].cpu().numpy() * U_inf
    v = pred[:, 1].cpu().numpy() * U_inf
    p = pred[:, 2].cpu().numpy() * (rho * U_inf ** 2)

    with open(output_file, 'w') as f:
        f.write('VARIABLES = "x", "y", "t", "u", "v", "p"\n')
        f.write(f'ZONE I={nx}, J={ny}, F=POINT\n')
        for i in range(pts.shape[0]):
            x_i = pts[i, 0] * chord
            y_i = pts[i, 1] * chord
            f.write(f"{x_i:.15e} {y_i:.15e} {time_value:.8e} {u[i]:.8e} {v[i]:.8e} {p[i]:.8e}\n")



def write_cp_tecplot(
    model,
    airfoil_points_t,
    rho,
    U_inf,
    p_inf,
    chord=1.0,
    output_file='Cp_t0.000.dat',
    time_value=0.0,
):
    # MODIFIED: Cp output at a selected time slice
    surface = _to_device(airfoil_points_t, model)

    with torch.no_grad():
        outputs = model(surface)

    p_star = outputs[:, 2].cpu().numpy()
    p = p_star * (rho * U_inf ** 2)
    q_inf = 0.5 * rho * U_inf ** 2
    cp = (p - p_inf) / q_inf

    x_airfoil = airfoil_points_t[:, 0].cpu().numpy() * chord
    y_airfoil = airfoil_points_t[:, 1].cpu().numpy() * chord

    with open(output_file, 'w') as f:
        f.write('TITLE="Cp distribution"\n')
        f.write('VARIABLES="X","Y","t","Cp"\n')
        f.write(f'ZONE I={airfoil_points_t.shape[0]}, F=POINT\n')
        for xi, yi, cpi in zip(x_airfoil, y_airfoil, cp):
            f.write(f'{xi:.6f}\t{yi:.6f}\t{time_value:.8e}\t{cpi:.6f}\n')



def CDCL(
    model,
    airfoil_points_t,
    rho,
    U_inf,
    p_inf,
    aoa_rad=0.0,
    chord=1.0,
    time_value=0.0,
):
    # MODIFIED: aerodynamic coefficients evaluated on a chosen time slice
    surface = _to_device(airfoil_points_t, model)

    with torch.no_grad():
        pred = model(surface)

    p_star = pred[:, 2].cpu().numpy()
    p = p_star * rho * U_inf ** 2

    x_airfoil = airfoil_points_t[:, 0].cpu().numpy() * chord
    y_airfoil = airfoil_points_t[:, 1].cpu().numpy() * chord

    dx = np.gradient(x_airfoil)
    dy = np.gradient(y_airfoil)
    dl = np.sqrt(dx ** 2 + dy ** 2) + 1e-12
    nx = dy / dl
    ny = -dx / dl

    fx = -p * nx * dl
    fy = -p * ny * dl

    drag = np.sum(fx * np.cos(aoa_rad) + fy * np.sin(aoa_rad))
    lift = np.sum(-fx * np.sin(aoa_rad) + fy * np.cos(aoa_rad))

    q_inf = 0.5 * rho * U_inf ** 2
    Cd = drag / (q_inf * chord)
    Cl = lift / (q_inf * chord)

    print(f"t={time_value:.6f} -> Predicted Cd: {Cd:.6f}  Cl: {Cl:.6f}")
    return Cd, Cl
