import torch
import numpy as np
from model import PINN
from data_utils import get_airfoil_points  # Assumes this function provides airfoil points

def load_trained_model(model_path, input_dim=3, output_dim=3, device='cpu'):
    # ✅ UPDATED: Match your training architecture exactly
    layers = [input_dim, 80, 80, 80, 80,80, 80,80,80,output_dim]
    model = PINN(layers, activation='tanh').to(device)
    state_dict = torch.load(model_path, map_location=device)
    from collections import OrderedDict
    new_state_dict = OrderedDict()
    for k, v in state_dict. items():
        name = k. replace("module.", "") if k. startswith("module.") else k
        new_state_dict[name] = v
    model. load_state_dict(new_state_dict)
    model. eval()
    return model

def read_structured_mesh(filename):
    """
    Read a 2D structured mesh from a file with nx, ny on the first line, followed by x, y, z data.
    Args:
        filename: Path to the mesh file
    Returns:
        x_flat, y_flat, z_flat: Flattened coordinate arrays
        X, Y: 2D arrays of x, y coordinates
        u, v, p: None (field variables not included)
        nx, ny: Grid dimensions
    """
    with open(filename, 'r') as f:
        lines = f.readlines()

    # Read nx, ny from the first line
    nx, ny = map(int, lines[0].split())
    total_points = nx * ny

    # Parse data lines
    data = [line.strip().split() for line in lines[1:] if line.strip()]
    if len(data) != total_points:
        raise ValueError(f"Expected {total_points} data points, found {len(data)}")

    # Convert to numpy arrays
    data_array = np.array([[float(val) for val in line] for line in data])
    x = data_array[:, 0]
    y = data_array[:, 1]
    z = data_array[:, 2]

    # Reshape into 2D arrays (assuming column-major order in file: inner loop over ny, outer over nx)
    X = x. reshape(nx, ny).T
    Y = y.reshape(nx, ny).T

    # Flatten for model input
    x_flat = x
    y_flat = y
    z_flat = z

    # No field variables in this format
    u, v, p = None, None, None

    return x_flat, y_flat, z_flat, X, Y, u, v, p, nx, ny

def write_tecplot_structured(filename, X, Y, u, v, p, nx, ny):
    """
    Write structured mesh data to Tecplot format.
    Args:
        X, Y: 2D arrays of x, y coordinates
        u, v, p: 2D arrays of field variables
        nx, ny: grid dimensions
    """
    with open(filename, 'w', newline='\n') as f:
        f.write('VARIABLES = "x", "y", "z", "u", "v", "p"\n')
        f.write(f'ZONE I={nx}, J={ny}, F=POINT\n')
        for j in range(ny):
            for i in range(nx):
                f.write(f"{X[j, i]:.15e} {Y[j, i]:.15e} 0.0 {u[j, i]:.8e} {v[j, i]:.8e} {p[j, i]:.8e}\n")

def plot_cp_on_airfoil_surface(model, airfoil_points_xy, aoa, rho, U_inf, p_inf, chord=1, output_file=None):
    """
    Predict Cp on airfoil surface for a given AOA and write to Tecplot-style XY file.
    airfoil_points_xy: (N,2) np. ndarray or torch.tensor, normalized by chord
    """
    if isinstance(airfoil_points_xy, np.ndarray):
        airfoil_points_xy = torch.tensor(airfoil_points_xy, dtype=torch. float32)
    device = next(model.parameters()).device
    airfoil_points_xy = airfoil_points_xy. to(device)
    N = airfoil_points_xy. shape[0]
    aoa_col = torch.full((N, 1), float(aoa), dtype=airfoil_points_xy.dtype, device=device)
    inputs = torch.cat([airfoil_points_xy, aoa_col], dim=1)
    with torch.no_grad():
        outputs = model(inputs)
    p_star = outputs[:, 2].cpu().numpy()
    p = p_star * (rho * U_inf**2)
    q_inf = 0.5 * rho * U_inf ** 2
    Cp = (p - p_inf) / q_inf
    x_airfoil = airfoil_points_xy[:, 0].cpu(). numpy() * chord
    y_airfoil = airfoil_points_xy[:, 1]. cpu().numpy() * chord

    if output_file is None:
        output_file = f'naca0012_cp_aoa{aoa:.2f}.dat'

    with open(output_file, 'w') as f:
        f.write('TITLE="Cp distribution"\n')
        f.write('VARIABLES="X","Y","Cp"\n')
        f.write(f'ZONE I={N}, F=POINT\n')
        for xi, yi, cpi in zip(x_airfoil, y_airfoil, Cp):
            f.write(f'{xi:.6f}\t{yi:.6f}\t{cpi:.6f}\n')
    print(f'Cp distribution saved to {output_file}')

def compute_cd_cl(model, airfoil_points_xy, aoa, rho, U_inf, p_inf, chord=1.0):
    """
    Compute drag and lift coefficients (Cd, Cl) over the airfoil surface.
    airfoil_points_xy: (N,2) torch tensor or np.ndarray of normalized airfoil points
    """
    if isinstance(airfoil_points_xy, np.ndarray):
        airfoil_points_xy = torch.tensor(airfoil_points_xy, dtype=torch.float32)
    N = airfoil_points_xy.shape[0]
    device = next(model.parameters()).device
    aoa_rad = np.radians(aoa)
    airfoil_points_xy = airfoil_points_xy.to(device)
    aoa_col = torch. full((N, 1), float(aoa), dtype=airfoil_points_xy.dtype, device=device)
    surface_pts = torch.cat([airfoil_points_xy, aoa_col], dim=1)
    with torch.no_grad():
        pred = model(surface_pts)
    p_star = pred[:, 2].cpu(). numpy()
    p = p_star * rho * U_inf ** 2

    # Get physical airfoil points
    x_airfoil = airfoil_points_xy[:, 0]. cpu().numpy() * chord
    y_airfoil = airfoil_points_xy[:, 1].cpu().numpy() * chord

    # Compute panel lengths and normals
    dx = np. gradient(x_airfoil)
    dy = np.gradient(y_airfoil)
    dl = np.sqrt(dx ** 2 + dy ** 2)
    nx = dy / (dl + 1e-12)
    ny = -dx / (dl + 1e-12)

    fx = -p * nx * dl
    fy = -p * ny * dl

    # Rotate forces into drag/lift directions
    drag = np.sum(fx * np.cos(aoa_rad) + fy * np.sin(aoa_rad))
    lift = np.sum(-fx * np.sin(aoa_rad) + fy * np.cos(aoa_rad))

    q_inf = 0.5 * rho * U_inf ** 2
    Cd = drag / (q_inf * chord)
    Cl = lift / (q_inf * chord)
    return Cd, Cl

if __name__ == "__main__":
    # User options
    # ✅ UPDATED: Use new model filename
    model_path = "FINAL-PINNS-MODEL.pth"
    mesh_file = "STR-MESH.dat"  # Path to structured mesh file
    aoa = 9
    chord = 1.0
    U_inf = 171.5
    # ✅ UPDATED: Use training values
    rho = 0.000544567
    p_inf = 45.8
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Read structured mesh
    x_flat, y_flat, z_flat, X, Y, u, v, p, nx, ny = read_structured_mesh(mesh_file)

    # Load model
    model = load_trained_model(model_path, input_dim=3, output_dim=3, device=device)

    # Predict field since no u, v, p are provided in the mesh file
    pts = np.stack([x_flat / chord, y_flat / chord, np.full_like(x_flat, aoa)], axis=1)
    pts_torch = torch.tensor(pts, dtype=torch.float32, device=device)
    with torch.no_grad():
        pred = model(pts_torch)
    u_flat = pred[:, 0].cpu().numpy() * U_inf
    v_flat = pred[:, 1].cpu().numpy() * U_inf
    p_flat = pred[:, 2].cpu().numpy() * rho * U_inf ** 2
    # Reshape for structured output (adjust for column-major input order)
    u = u_flat.reshape(nx, ny).T
    v = v_flat.reshape(nx, ny).T
    p = p_flat.reshape(nx, ny). T

    # Write structured Tecplot file
    output_file = f'PINNS-PREDICT{aoa}.dat'
    write_tecplot_structured(output_file, X, Y, u, v, p, nx, ny)
    print(f"Tecplot structured file written: {output_file}")

    # --- Cp on airfoil surface using code-generated points ---
    x_airfoil, y_airfoil = get_airfoil_points(N_b=5000)  # or your preferred N_b
    airfoil_points_xy = np. stack([x_airfoil, y_airfoil], axis=1)
    plot_cp_on_airfoil_surface(
        model,
        airfoil_points_xy,
        aoa=aoa,
        rho=rho,
        U_inf=U_inf,
        p_inf=p_inf,
        chord=chord,
        output_file=f'CP-AOA{aoa:.2f}.dat'
    )

    # --- Cd and Cl on airfoil surface ---
    Cd, Cl = compute_cd_cl(
        model,
        airfoil_points_xy,
        aoa=aoa,
        rho=rho,
        U_inf=U_inf,
        p_inf=p_inf,
        chord=chord
    )
    print(f"Predicted Cd: {Cd:.6f}  Cl: {Cl:.6f}")