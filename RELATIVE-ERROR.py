# analyze_errors.py
import torch
import numpy as np
from model import PINN  # Changed from MultiScalePINN to match your training script
from data_utils import load_steady_data

# ✅ FIX: Detect device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


def compute_all_metrics(model_path, aoa_list=[0,3,6,9]):
    # ✅ FIX: Changed to PINN to match your training script (layers = [3, 10, 10, 3])
    model = PINN([3, 80,80,80,80,80,80,80,80, 3], 'tanh')

    # ✅ FIX: Load model with map_location to handle CPU/GPU mismatch
    state_dict = torch.load(model_path, map_location=device)

    # ✅ FIX: Handle DataParallel models (remove "module." prefix if present)
    from collections import OrderedDict
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k.replace("module.", "") if k.startswith("module.") else k
        new_state_dict[name] = v

    model.load_state_dict(new_state_dict)
    model = model.to(device)
    model.eval()

    results = []
    for aoa in aoa_list:
        print(f"\nProcessing AOA={aoa}°...")

        try:
            # Load CFD reference data
            data_coords, data_values = load_steady_data(
                f'ICEM-N12-AOA{int(aoa)}', L=1.0, U_inf=171.5,
                rho=0.000544567, aoa_deg=aoa
            )

            # ✅ FIX: Move data to the same device as model
            data_coords = data_coords.to(device)
            data_values = data_values.to(device)

            with torch.no_grad():
                pred = model(data_coords)

            # L2 relative errors
            u_l2 = torch.norm(pred[:, 0] - data_values[:, 0]) / torch.norm(data_values[:, 0])
            v_l2 = torch.norm(pred[:, 1] - data_values[:, 1]) / torch.norm(data_values[:, 1])
            p_l2 = torch.norm(pred[:, 2] - data_values[:, 2]) / torch.norm(data_values[:, 2])

            # L-infinity errors
            u_linf = torch.max(torch.abs(pred[:, 0] - data_values[:, 0]))
            v_linf = torch.max(torch.abs(pred[:, 1] - data_values[:, 1]))
            p_linf = torch.max(torch.abs(pred[:, 2] - data_values[:, 2]))

            # Compute divergence
            data_coords_grad = data_coords.clone().detach().requires_grad_(True)
            pred_grad = model(data_coords_grad)
            u_x = torch.autograd.grad(pred_grad[:, 0].sum(), data_coords_grad, create_graph=True)[0][:, 0]
            v_y = torch.autograd.grad(pred_grad[:, 1].sum(), data_coords_grad, create_graph=True)[0][:, 1]
            div = torch.mean(torch.abs(u_x + v_y))

            results.append({
                'AOA': aoa,
                'u_L2': u_l2.item(),
                'v_L2': v_l2.item(),
                'p_L2': p_l2.item(),
                'u_Linf': u_linf.item(),
                'v_Linf': v_linf.item(),
                'p_Linf': p_linf.item(),
                'divergence': div.item()
            })

            print(f"  ✓ AOA={aoa}° completed")
            print(f"    L2 errors: u={u_l2.item():.4f}, v={v_l2.item():.4f}, p={p_l2.item():.4f}")
            print(f"    Divergence: {div.item():.2e}")

        except FileNotFoundError:
            print(f"  ✗ Data file not found: ICEM-N12-AOA{int(aoa)}")
            continue
        except Exception as e:
            print(f"  ✗ Error processing AOA={aoa}°: {e}")
            continue

    return results


# Run analysis
print("=" * 70)
print("RELATIVE ERROR ANALYSIS")
print("=" * 70)

metrics = compute_all_metrics('FINAL-PINNS-MODEL.pth', aoa_list=[0,3,6,9])

if len(metrics) == 0:
    print("\n❌ No results obtained. Check that:")
    print("   1. Model file exists: FINAL-PINNS-MODEL.pth")
    print("   2. Data files exist: ICEM-N12-AOA0, ICEM-N12-AOA2, ICEM-N12-AOA4")
    exit(1)

# Print LaTeX table
print("\n" + "=" * 70)
print("LaTeX TABLE FOR MANUSCRIPT (copy-paste):")
print("=" * 70 + "\n")

print("\\begin{table}[h]")
print("\\centering")
print("\\caption{Relative Error Metrics for PI-RDB-NN Predictions}")
print("\\label{tab:error_metrics}")
print("\\begin{tabular}{c|ccc|ccc|c}")
print("\\hline")
print("AOA & $\\|u\\|_{L^2}$ & $\\|v\\|_{L^2}$ & $\\|p\\|_{L^2}$ & "
      "$\\|u\\|_{L^\\infty}$ & $\\|v\\|_{L^\\infty}$ & $\\|p\\|_{L^\\infty}$ & $|\\nabla\\cdot u|$ \\\\")
print("\\hline")
for m in metrics:
    print(f"{m['AOA']}° & {m['u_L2']:.4f} & {m['v_L2']:.4f} & {m['p_L2']:.4f} & "
          f"{m['u_Linf']:.4f} & {m['v_Linf']:.4f} & {m['p_Linf']:.4f} & {m['divergence']:.2e} \\\\")
print("\\hline")
print("\\end{tabular}")
print("\\end{table}")

# ✅ NEW: Print human-readable summary
print("\n" + "=" * 70)
print("SUMMARY STATISTICS:")
print("=" * 70)

if len(metrics) > 0:
    avg_u_l2 = np.mean([m['u_L2'] for m in metrics])
    avg_v_l2 = np.mean([m['v_L2'] for m in metrics])
    avg_p_l2 = np.mean([m['p_L2'] for m in metrics])
    avg_div = np.mean([m['divergence'] for m in metrics])

    print(f"\nAverage L2 Relative Errors:")
    print(f"  u-velocity: {avg_u_l2:.4f} ({avg_u_l2 * 100:.2f}%)")
    print(f"  v-velocity: {avg_v_l2:.4f} ({avg_v_l2 * 100:.2f}%)")
    print(f"  pressure:   {avg_p_l2:.4f} ({avg_p_l2 * 100:.2f}%)")
    print(f"\nAverage Divergence: {avg_div:.2e}")

    max_u_l2 = max([m['u_L2'] for m in metrics])
    max_v_l2 = max([m['v_L2'] for m in metrics])
    max_p_l2 = max([m['p_L2'] for m in metrics])

    print(f"\nMaximum L2 Relative Errors:")
    print(f"  u-velocity: {max_u_l2:.4f} ({max_u_l2 * 100:.2f}%)")
    print(f"  v-velocity: {max_v_l2:.4f} ({max_v_l2 * 100:.2f}%)")
    print(f"  pressure:   {max_p_l2:.4f} ({max_p_l2 * 100:.2f}%)")

print("\n" + "=" * 70 + "\n")