import os
import argparse
import multiprocessing

import torch
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

from model import PINN
from losses import physics_loss, boundary_loss, initial_condition_loss
from data_utils import generate_training_data, load_unsteady_data
from viz_utils import write_results_to_file, CDCL, write_cp_tecplot

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "4,5,6,7,8,9"

torch.manual_seed(1234)
np.random.seed(1234)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    num_gpus = torch.cuda.device_count()
    print(f"Found {num_gpus} GPU(s) available.")
    if num_gpus > 1:
        print("Multiple GPUs detected. Enabling DataParallel for multi-GPU training.")
    else:
        print("Single GPU detected.")
else:
    print("No GPU available. Using CPU.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Time-dependent PINN for unsteady incompressible viscous flow around a NACA0012 airfoil'
    )
    parser.add_argument('--num_threads', type=int, default=0,
                        help='Number of CPU threads to use (0 to use all available)')
    # MODIFIED: AoA range replaced by time range options
    parser.add_argument('--t_min', type=float, default=0.0, help='Start time of training domain')
    parser.add_argument('--t_max', type=float, default=1.0, help='End time of training domain')
    parser.add_argument('--num_time_slices', type=int, default=3,
                        help='Number of time slices for optional supervised data loading')
    parser.add_argument('--data_pattern', type=str, default='ICEM-N12-T{idx}.dat',
                        help='Optional unsteady data filename pattern (supports {idx} and {t})')
    parser.add_argument('--eval_times', type=str, default='0.0,0.5,1.0',
                        help='Comma-separated physical times for output writing')
    args = parser.parse_args()

    torch.set_num_threads(multiprocessing.cpu_count() if args.num_threads == 0 else args.num_threads)
    print(f"Using {torch.get_num_threads()} CPU threads for PyTorch operations.")

    # Problem/domain/network parameters
    N_f = 80000
    N_b = 5000
    N_fs = 2000
    N_ic = 5000
    lb = np.array([-5.0, -5.0])
    ub = np.array([6.6, 5.0])
    chord = 1.0
    L = chord
    layers = [3, 80, 80, 80, 80, 80, 80, 80, 80, 3]  # inputs are (x,y,t)
    activation = 'tanh'
    rho = 0.000544567
    nu = 0.0343
    U_inf = 171.5
    p_inf = 45.8
    Re = (U_inf * chord) / nu
    print(f"Reynolds Number: {Re}")

    num_epochs = 150000
    initial_lr = 1e-4
    min_lr = 1e-5
    patience = 500

    # MODIFIED: single space-time data generation (x, y, t) + IC points (t=0)
    x_f, x_b, x_inlet, x_outlet, x_top, x_bottom, x_ic, airfoil_points = generate_training_data(
        chord,
        N_f,
        N_b,
        N_fs,
        lb,
        ub,
        args.t_min,
        args.t_max,
        N_ic=N_ic,
        normalize_time=True,
    )

    # Optional supervised data snapshots; physics-only mode remains supported
    all_data_coords, all_data_values = [], []
    times_with_data, times_without_data = [], []
    t_samples = np.linspace(args.t_min, args.t_max, max(args.num_time_slices, 1))

    print(f"\n{'=' * 60}")
    print("DATA LOADING STATUS")
    print(f"{'=' * 60}")
    for idx, t_phys in enumerate(t_samples):
        filename = args.data_pattern.format(idx=idx, t=f"{t_phys:.6f}")
        try:
            data_coords, data_values = load_unsteady_data(
                filename,
                L=chord,
                U_inf=U_inf,
                rho=rho,
                t_min=args.t_min,
                t_max=args.t_max,
                normalize_time=True,
                time_override=t_phys,
            )
            all_data_coords.append(data_coords)
            all_data_values.append(data_values)
            times_with_data.append(float(t_phys))
            print(f"  ✓ Data file found: {filename} - Using DATA+PHYSICS at t={t_phys:.4f}")
        except FileNotFoundError:
            times_without_data.append(float(t_phys))
            print(f"  ✗ Data file not found: {filename} - Using PHYSICS-ONLY at t={t_phys:.4f}")
        except Exception as e:
            times_without_data.append(float(t_phys))
            print(f"  ✗ Error loading {filename}: {e} - Using PHYSICS-ONLY at t={t_phys:.4f}")

    print(f"{'=' * 60}")
    print("TRAINING MODE SUMMARY:")
    print(f"  Times with data (DATA+PHYSICS): {times_with_data}")
    print(f"  Times without data (PHYSICS-ONLY): {times_without_data}")
    print(f"{'=' * 60}\n")

    x_f = x_f.to(device)
    x_b = x_b.to(device)
    x_inlet = x_inlet.to(device)
    x_outlet = x_outlet.to(device)
    x_top = x_top.to(device)
    x_bottom = x_bottom.to(device)
    x_ic = x_ic.to(device)
    airfoil_points = airfoil_points.to(device)

    if len(all_data_coords) > 0:
        data_coords = torch.cat(all_data_coords, dim=0).to(device)
        data_values = torch.cat(all_data_values, dim=0).to(device)
        has_data = True
        print(f"Data points loaded: {data_coords.shape[0]}")
    else:
        data_coords = None
        data_values = None
        has_data = False
        print("No data files found - Training in PHYSICS-ONLY mode")

    model = PINN(layers, activation=activation).to(device)
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("\nModel Parameters:")
    print(f"  Total: {total_params:,}")
    print(f"  Trainable: {trainable_params:,}\n")

    optimizer = optim.AdamW(model.parameters(), lr=initial_lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=patience, min_lr=min_lr
    )

    losses = {'total': [], 'pde': [], 'bc': [], 'ic': [], 'data': [], 'divergence': []}

    w_pde, w_bc, w_ic = 5.0, 25.0, 10.0
    w_data = 50.0 if has_data else 0.0
    if has_data:
        print(f"Training weights: PDE={w_pde}, BC={w_bc}, IC={w_ic}, DATA={w_data}")
    else:
        print(f"Training weights: PDE={w_pde}, BC={w_bc}, IC={w_ic}, DATA={w_data} (no data available)")

    residuals_file = open('training_residuals.txt', 'w')

    print("Starting Training: AdamW Optimization with Physics-Aware RDB")
    for epoch in range(num_epochs):
        optimizer.zero_grad()

        loss_pde = physics_loss(model, x_f, Re)
        loss_bc = boundary_loss(model, x_b, x_inlet, x_outlet, x_top, x_bottom, U_inf, p_inf, rho)
        loss_ic = initial_condition_loss(model, x_ic, u0=1.0, v0=0.0, p0=p_inf / (rho * U_inf ** 2), enforce_pressure=False)

        if has_data:
            pred_data = model(data_coords)
            loss_data = torch.mean((pred_data - data_values) ** 2)
            total_loss = w_pde * loss_pde + w_bc * loss_bc + w_ic * loss_ic + w_data * loss_data
        else:
            loss_data = torch.tensor(0.0, device=device)
            total_loss = w_pde * loss_pde + w_bc * loss_bc + w_ic * loss_ic

        total_loss.backward()
        optimizer.step()
        scheduler.step(total_loss.item())

        losses['total'].append(total_loss.item())
        losses['pde'].append(loss_pde.item())
        losses['bc'].append(loss_bc.item())
        losses['ic'].append(loss_ic.item())
        losses['data'].append(loss_data.item())

        if (epoch + 1) % 20000 == 0:
            save_path = f'FINAL-PINNS-MODEL-EPOCH{epoch + 1}.pth'
            torch.save(model.state_dict(), save_path)
            print(f"Model checkpoint saved to {save_path}")

        if epoch % 500 == 0:
            with torch.no_grad():
                x_f_sample = x_f[:1000].clone().detach()
            x_f_check = x_f_sample.requires_grad_(True)
            outputs = model(x_f_check)
            u_star = outputs[:, 0:1]
            v_star = outputs[:, 1:2]
            from torch.autograd import grad

            u_grads = grad(u_star.sum(), x_f_check, create_graph=True)[0]
            v_grads = grad(v_star.sum(), x_f_check, create_graph=True)[0]
            u_x = u_grads[:, 0:1]
            v_y = v_grads[:, 1:2]
            with torch.no_grad():
                divergence = torch.mean(torch.abs(u_x + v_y)).item()
                losses['divergence'].append(divergence)

            if has_data:
                residuals_file.write(
                    f"Epoch {epoch}, Total Loss: {total_loss.item():.6f}, PDE Loss: {loss_pde.item():.6f}, "
                    f"BC Loss: {loss_bc.item():.6f}, IC Loss: {loss_ic.item():.6f}, Data Loss: {loss_data.item():.6f}, "
                    f"Divergence |Del·u|: {divergence:.8f}\n"
                )
            else:
                residuals_file.write(
                    f"Epoch {epoch}, Total Loss: {total_loss.item():.6f}, PDE Loss: {loss_pde.item():.6f}, "
                    f"BC Loss: {loss_bc.item():.6f}, IC Loss: {loss_ic.item():.6f}, "
                    f"Divergence |Del·u|: {divergence:.8f}\n"
                )
            residuals_file.flush()

            if has_data:
                print(
                    f"Epoch {epoch}, Total Loss: {total_loss.item():.6f}, PDE Loss: {loss_pde.item():.6f}, "
                    f"BC Loss: {loss_bc.item():.6f}, IC Loss: {loss_ic.item():.6f}, Data Loss: {loss_data.item():.6f}, "
                    f"Divergence |Del·u|: {divergence:.8f}"
                )
            else:
                print(
                    f"Epoch {epoch}, Total Loss: {total_loss.item():.6f}, PDE Loss: {loss_pde.item():.6f}, "
                    f"BC Loss: {loss_bc.item():.6f}, IC Loss: {loss_ic.item():.6f}, "
                    f"Divergence |Del·u|: {divergence:.8f}"
                )

    residuals_file.close()
    print("✅ Residuals saved to training_residuals.txt\n")

    torch.save(model.state_dict(), 'FINAL-PINNS-MODEL.pth')
    print("Final model saved to FINAL-PINNS-MODEL.pth")

    plt.figure(figsize=(14, 10))

    plt.subplot(2, 2, 1)
    plt.semilogy(losses['total'], label='Total Loss')
    plt.semilogy(losses['pde'], label='PDE Loss')
    plt.semilogy(losses['bc'], label='BC Loss')
    plt.semilogy(losses['ic'], label='IC Loss')
    if has_data:
        plt.semilogy(losses['data'], label='Data Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (log scale)')
    mode_str = "DATA+PHYSICS" if has_data else "PHYSICS-ONLY"
    plt.title(f'Training Loss History ({mode_str})')
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 2, 2)
    if len(losses['divergence']) > 0:
        epochs_div = np.arange(0, len(losses['divergence']) * 500, 500)
        min_len = min(len(epochs_div), len(losses['divergence']))
        plt.semilogy(epochs_div[:min_len], losses['divergence'][:min_len], 'r-', linewidth=2, label='|Del·u|')
        plt.axhline(y=1e-6, color='g', linestyle='--', label='Target (1e-6)')
        plt.xlabel('Epoch')
        plt.ylabel('Divergence')
        plt.title('Incompressibility Constraint')
        plt.legend()
        plt.grid(True)

    plt.subplot(2, 2, 3)
    plt.semilogy(losses['pde'], 'b-', label='PDE Loss')
    plt.xlabel('Epoch')
    plt.ylabel('PDE Loss')
    plt.title('Physics Loss Evolution')
    plt.legend()
    plt.grid(True)

    plt.subplot(2, 2, 4)
    if has_data:
        plt.semilogy(losses['data'], 'g-', label='Data Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Data Loss')
        plt.title('Data Fitting Loss')
        plt.legend()
        plt.grid(True)
    else:
        plt.text(0.5, 0.5, 'PHYSICS-ONLY MODE\nNo Data Available',
                 ha='center', va='center', fontsize=14, transform=plt.gca().transAxes)
        plt.axis('off')

    plt.tight_layout()
    plt.savefig('loss_history_enhanced.png', dpi=600)
    plt.close()

    # MODIFIED: evaluate and save flow fields by time slices instead of AoA slices
    eval_times = [float(v.strip()) for v in args.eval_times.split(',') if v.strip()]
    for t_phys in eval_times:
        print(f"Saving results for t={t_phys}")
        t_norm = (t_phys - args.t_min) / max(args.t_max - args.t_min, 1e-12)
        airfoil_points_t = airfoil_points.clone()
        airfoil_points_t[:, 2] = t_norm

        write_results_to_file(
            model,
            lb,
            ub,
            chord,
            U_inf,
            rho,
            output_file=f'Results_t{t_phys:.3f}.dat',
            time_value=t_phys,
            t_min=args.t_min,
            t_max=args.t_max,
        )
        write_cp_tecplot(
            model,
            airfoil_points_t,
            rho,
            U_inf,
            p_inf,
            chord=chord,
            output_file=f'Cp_t{t_phys:.3f}.dat',
            time_value=t_phys,
        )
        CDCL(
            model,
            airfoil_points_t,
            rho,
            U_inf,
            p_inf,
            aoa_rad=0.0,
            chord=chord,
            time_value=t_phys,
        )

    print(f"\n{'=' * 60}")
    print("TRAINING COMPLETE")
    print(f"{'=' * 60}")
    print(f"Training Mode: {'DATA+PHYSICS' if has_data else 'PHYSICS-ONLY'}")
    print(f"Time snapshots with data: {len(times_with_data)}/{len(t_samples)}")
    if len(losses['divergence']) > 0:
        print(f"Final Divergence |Del·u|: {losses['divergence'][-1]:.8f}")
    print("Model saved: FINAL-PINNS-MODEL.pth")
    print("Enhanced loss plot: loss_history_enhanced.png")
    print(f"{'=' * 60}\n")
