import torch
import torch.optim as optim
import numpy as np
import os
import argparse
import matplotlib.pyplot as plt
from model import PINN
from losses import physics_loss, boundary_loss
from data_utils import generate_training_data, load_steady_data
from viz_utils import write_results_to_file, CDCL, write_cp_tecplot
import multiprocessing

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "4,5,6,7,8,9"

torch.manual_seed(1234)
np.random.seed(1234)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cuda":
    num_gpus = torch.cuda.device_count()
    print(f"Found {num_gpus} GPU(s) available.")
    if num_gpus > 1:
        print("Multiple GPUs detected.   Enabling DataParallel for multi-GPU training.")
    else:
        print("Single GPU detected.")
else:
    print("No GPU available.   Using CPU.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='AOA-parameterized PINN for steady laminar flow around a NACA0012 airfoil')
    parser.add_argument('--num_threads', type=int, default=0,
                        help='Number of CPU threads to use (0 to use all available)')
    parser.add_argument('--aoa_min', type=float, default=0, help='Minimum angle of attack (deg)')
    parser.add_argument('--aoa_max', type=float, default=9, help='Maximum angle of attack (deg)')
    parser.add_argument('--aoa_step', type=float, default=1.5, help='AOA step (deg)')
    args = parser.parse_args()
    torch.set_num_threads(multiprocessing.cpu_count() if args.num_threads == 0 else args.num_threads)
    print(f"Using {torch.get_num_threads()} CPU threads for PyTorch operations.")

    # Problem/domain/network parameters
    N_f = 80000
    N_b = 5000
    N_fs = 2000
    lb = np.array([-5.0, -5.0])
    ub = np.array([6.6, 5.0])
    chord = 1.0
    L = chord
    layers = [3, 80, 80,80, 80,80, 80,80, 80, 3]
    activation = 'tanh'
    rho = 0.000544567
    nu = 0.0343
    U_inf = 171.5
    p_inf = 45.8
    Re = (U_inf * chord) / nu
    print(f"Reynolds Number: {Re}")
    # ? NEW: Print model architecture info
    print(f"\n{'=' * 60}")
    print(f"MODEL ARCHITECTURE PINN with Physics-Aware RDB")
    print(f"{'=' * 60}")
    print(f" Attention-Gated RDB: Enabled in all branches")
    print(f" Physics-Aware RDB: u/v/p separation + divergence-free projection")
    print(f" Enhanced Physics Loss: Explicit ?·u=0 enforcement (100x weight)")
    print(f" Energy Conservation: Regularization term added")
    print(f"{'=' * 60}\n")

    num_epochs = 150000
    initial_lr = 1e-4
    min_lr = 1e-5
    patience = 500

    # ============================================================================
    # ? MODIFIED: Build training data with conditional data loading
    # ============================================================================
    aoa_list = np.arange(args.aoa_min, args.aoa_max + 0.1, args.aoa_step)
    all_x_f, all_x_b, all_x_inlet, all_x_outlet, all_x_top, all_x_bottom = [], [], [], [], [], []
    all_data_coords, all_data_values = [], []

    # ? NEW: Track which AOAs have data available
    aoas_with_data = []
    aoas_without_data = []

    print(f"\n{'=' * 60}")
    print(f"DATA LOADING STATUS")
    print(f"{'=' * 60}")

    for aoa in aoa_list:
        print(f"Preparing data for AOA={aoa}")
        x_f, x_b, x_inlet, x_outlet, x_top, x_bottom, airfoil_points = generate_training_data(
            chord, N_f, N_b, N_fs, lb, ub, aoa
        )
        all_x_f.append(x_f)
        all_x_b.append(x_b)
        all_x_inlet.append(x_inlet)
        all_x_outlet.append(x_outlet)
        all_x_top.append(x_top)
        all_x_bottom.append(x_bottom)

        # ? MODIFIED: Try to load data file, skip if not available
        data_filename = f'ICEM-N12-AOA{int(aoa)}'
        try:
            data_coords, data_values = load_steady_data(data_filename, L=chord, U_inf=U_inf, rho=rho, aoa_deg=aoa)
            all_data_coords.append(data_coords)
            all_data_values.append(data_values)
            aoas_with_data.append(aoa)
            print(f"  ✓ Data file found: {data_filename} - Using DATA+PHYSICS mode")
        except FileNotFoundError:
            print(f"  ✗ Data file not found: {data_filename} - Using PHYSICS-ONLY mode")
            aoas_without_data.append(aoa)
        except Exception as e:
            print(f"  ✗ Error loading {data_filename}: {e} - Using PHYSICS-ONLY mode")
            aoas_without_data.append(aoa)

        if aoa == aoa_list[0]:
            airfoil_points_ref = airfoil_points  # Use the first for plotting

    # ? NEW: Print summary of data availability
    print(f"{'=' * 60}")
    print(f"TRAINING MODE SUMMARY:")
    print(f"  AOAs with data (DATA+PHYSICS): {aoas_with_data}")
    print(f"  AOAs without data (PHYSICS-ONLY): {aoas_without_data}")
    print(f"  Total AOAs: {len(aoa_list)}")
    print(f"{'=' * 60}\n")

    # Stack all AOAs
    x_f = torch.cat(all_x_f, dim=0).to(device)
    x_b = torch.cat(all_x_b, dim=0).to(device)
    x_inlet = torch.cat(all_x_inlet, dim=0).to(device)
    x_outlet = torch.cat(all_x_outlet, dim=0).to(device)
    x_top = torch.cat(all_x_top, dim=0).to(device)
    x_bottom = torch.cat(all_x_bottom, dim=0).to(device)

    # ? MODIFIED: Only concatenate data if available
    if len(all_data_coords) > 0:
        data_coords = torch.cat(all_data_coords, dim=0).to(device)
        data_values = torch.cat(all_data_values, dim=0).to(device)
        has_data = True
        print(f"Data points loaded: {data_coords.shape[0]}")
    else:
        data_coords = None
        data_values = None
        has_data = False
        print(f"No data files found - Training in PHYSICS-ONLY mode")

    airfoil_points = airfoil_points_ref.to(device)
    # ============================================================================

    model = PINN(layers, activation=activation).to(device)
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    # ? NEW: Print model parameter count
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel Parameters:")
    print(f"  Total: {total_params:,}")
    print(f"  Trainable: {trainable_params:,}\n")

    optimizer = optim.AdamW(model.parameters(), lr=initial_lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=patience, min_lr=min_lr
    )

    # ? MODIFIED: Track additional metrics
    losses = {'total': [], 'pde': [], 'bc': [], 'data': [], 'divergence': []}

    # ? MODIFIED: Adjust weights based on data availability
    w_pde, w_bc = 5.0, 25.0
    if has_data:
        w_data = 50.0
        print(f"Training weights: PDE={w_pde}, BC={w_bc}, DATA={w_data}")
    else:
        w_data = 0.0
        print(f"Training weights: PDE={w_pde}, BC={w_bc}, DATA={w_data} (no data available)")
        
    residuals_file = open('training_residuals.txt', 'w')

    # ============================================================================
    # ? MODIFIED: Training loop with conditional data loss
    # ============================================================================
    print("Starting Training: AdamW Optimization with Physics-Aware RDB")
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        loss_pde = physics_loss(model, x_f, Re)
        loss_bc = boundary_loss(model, x_b, x_inlet, x_outlet, x_top, x_bottom, U_inf, p_inf, rho)

        # ? MODIFIED: Only compute data loss if data is available
        if has_data:
            pred_data = model(data_coords)
            loss_data = torch.mean((pred_data - data_values) ** 2)
            total_loss = w_pde * loss_pde + w_bc * loss_bc + w_data * loss_data
        else:
            loss_data = torch.tensor(0.0, device=device)
            total_loss = w_pde * loss_pde + w_bc * loss_bc

        total_loss.backward()
        optimizer.step()
        scheduler.step(total_loss.item())
        losses['total'].append(total_loss.item())
        losses['pde'].append(loss_pde.item())
        losses['bc'].append(loss_bc.item())
        losses['data'].append(loss_data.item())

        # ? Save model every 10k epochs
        if (epoch + 1) % 20000 == 0:
            save_path = f'FINAL-PINNS-MODEL-EPOCH{epoch + 1}.pth'
            torch.save(model.state_dict(), save_path)
            print(f"Model checkpoint saved to {save_path}")

        # ? Track divergence explicitly every 500 epochs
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
                    f"BC Loss: {loss_bc.item():.6f}, Data Loss: {loss_data.item():.6f}, "
                    f"Divergence |Del·u|: {divergence:.8f}\n")
            else:
                residuals_file.write(
                    f"Epoch {epoch}, Total Loss: {total_loss.item():.6f}, PDE Loss: {loss_pde.item():.6f}, "
                    f"BC Loss: {loss_bc.item():.6f}, "
                    f"Divergence |Del·u|: {divergence:.8f}\n")
            residuals_file.flush()  # Write immediately
            
            # ? MODIFIED: Print statement based on data availability
            if has_data:
                print(
                    f"Epoch {epoch}, Total Loss: {total_loss.item():.6f}, PDE Loss: {loss_pde.item():.6f}, "
                    f"BC Loss: {loss_bc.item():.6f}, Data Loss: {loss_data.item():.6f}, "
                    f"Divergence |Del·u|: {divergence:.8f}")
            else:
                print(
                    f"Epoch {epoch}, Total Loss: {total_loss.item():.6f}, PDE Loss: {loss_pde.item():.6f}, "
                    f"BC Loss: {loss_bc.item():.6f}, "
                    f"Divergence |Del·u|: {divergence:.8f}")

    # ============================================================================
    residuals_file.close()
    print("✅ Residuals saved to training_residuals.txt\n")
    # Save final model
    torch.save(model.state_dict(), f'FINAL-PINNS-MODEL.pth')
    print(f"Final model saved to FINAL-PINNS-MODEL.pth")

    # ? MODIFIED: Enhanced loss plot with conditional data display
    plt.figure(figsize=(14, 10))

    plt.subplot(2, 2, 1)
    plt.semilogy(losses['total'], label='Total Loss')
    plt.semilogy(losses['pde'], label='PDE Loss')
    plt.semilogy(losses['bc'], label='BC Loss')
    # ? MODIFIED: Only plot data loss if data was available
    if has_data:
        plt.semilogy(losses['data'], label='Data Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (log scale)')
    # ? MODIFIED: Update title based on training mode
    mode_str = "DATA+PHYSICS" if has_data else "PHYSICS-ONLY"
    plt.title(f'Training Loss History ({mode_str})')
    plt.legend()
    plt.grid(True)

    # ? FIXED: Divergence plot
    plt.subplot(2, 2, 2)
    if len(losses['divergence']) > 0:
        epochs_div = np.arange(0, len(losses['divergence']) * 500, 500)
        min_len = min(len(epochs_div), len(losses['divergence']))
        epochs_div = epochs_div[:min_len]
        div_values = losses['divergence'][:min_len]
        plt.semilogy(epochs_div, div_values, 'r-', linewidth=2, label='|Del·u|')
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
    # ? MODIFIED: Only plot data loss if available
    if has_data:
        plt.semilogy(losses['data'], 'g-', label='Data Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Data Loss')
        plt.title('Data Fitting Loss')
        plt.legend()
        plt.grid(True)
    else:
        # ? NEW: Show training mode info instead
        plt.text(0.5, 0.5, 'PHYSICS-ONLY MODE\nNo Data Available',
                 ha='center', va='center', fontsize=14, transform=plt.gca().transAxes)
        plt.axis('off')

    plt.tight_layout()
    plt.savefig('loss_history_enhanced.png', dpi=2000)
    plt.close()

    # Save model weights
    torch.save(model.state_dict(), f'2FINAL-PINNS-MODEL.pth')

    # Save and plot for user-defined AOAs
    user_aoas = [0]  # or any other AOAs you want to extract results for
    for aoa in user_aoas:
        print(f"Saving results for user AOA={aoa}")
        aoa_tensor = torch.full((airfoil_points.shape[0], 1), aoa, dtype=torch.float32, device=device)
        airfoil_points_aoa = torch.cat([airfoil_points[:, :2], aoa_tensor], dim=1)
        write_results_to_file(model, lb, ub, chord, U_inf, rho, output_file=f'Results_AOA{aoa}.dat', aoa=aoa)
        write_cp_tecplot(model, airfoil_points_aoa, rho, U_inf, p_inf, chord=chord,
                         output_file=f'Cp_AOA{aoa}.dat')
        CDCL(model, airfoil_points_aoa, rho, U_inf, p_inf, np.radians(aoa), chord)

    # ? MODIFIED: Print final summary with data availability info
    print(f"\n{'=' * 60}")
    print(f"TRAINING COMPLETE")
    print(f"{'=' * 60}")
    print(f"Training Mode: {'DATA+PHYSICS' if has_data else 'PHYSICS-ONLY'}")
    print(f"AOAs with data: {len(aoas_with_data)}/{len(aoa_list)}")
    if len(losses['divergence']) > 0:
        print(f"Final Divergence |Del·u|: {losses['divergence'][-1]:.8f}")
    print(f"Model saved: 1FINAL-PINNS-MODEL.pth, 2FINAL-PINNS-MODEL.pth")
    print(f"Enhanced loss plot: loss_history_enhanced.png")
    print(f"{'=' * 60}\n")