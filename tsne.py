"""
t-SNE Analysis for RDB-MultiScale-PINN
Visualizes learned features and prediction errors in both feature space and physical domain
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import seaborn as sns
from model import MultiScalePINN
from data_utils import generate_training_data, get_airfoil_points
import os
from collections import OrderedDict

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model_from_checkpoint(model, checkpoint_path, device):
    """
    Load model weights, handling both single-GPU and DataParallel checkpoints

    Args:
        model: PyTorch model instance
        checkpoint_path: Path to . pth file
        device: torch.device

    Returns:
        model with loaded weights
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found:  {checkpoint_path}")

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Handle different checkpoint formats
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint

    # Remove 'module.' prefix from DataParallel models
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v

    # Load weights
    model.load_state_dict(new_state_dict)
    return model


def extract_features(model, x_input, layer_name='encoder'):
    """
    Extract intermediate features from the model

    Args:
        model:  Trained MultiScalePINN model
        x_input: Input tensor [N, 3] (x, y, AOA)
        layer_name:  Which layer to extract features from
                   Options: 'encoder', 'middle', 'decoder', 'physics_rdb'

    Returns:
        features: Extracted feature tensor
    """
    model.eval()
    features = None

    def hook_fn(module, input, output):
        nonlocal features
        features = output.detach()

    # Register hook based on layer selection
    if layer_name == 'encoder':
        hook = model.encoder[-2].register_forward_hook(hook_fn)  # Before last activation
    elif layer_name == 'middle':
        hook = model.middle_layers[len(model.middle_layers) // 2].register_forward_hook(hook_fn)
    elif layer_name == 'physics_rdb':
        if len(model.physics_rdb_blocks) > 0:
            hook = model.physics_rdb_blocks[0].register_forward_hook(hook_fn)
        else:
            print("No Physics-Aware RDB blocks found!")
            return None
    else:
        hook = model.decoder.register_forward_hook(hook_fn)

    with torch.no_grad():
        _ = model(x_input)

    hook.remove()
    return features


def visualize_tsne_by_aoa(model, aoa_list, N_samples=80000, layer_name='encoder'):
    """
    Visualize t-SNE embeddings colored by angle of attack

    Args:
        model: Trained model
        aoa_list: List of AOA values to analyze
        N_samples: Number of samples per AOA
        layer_name:  Layer to extract features from
    """
    # Generate data for different AOAs
    all_features = []
    all_aoas = []
    all_coords = []

    lb = np.array([-0.5, -0.5])
    ub = np.array([1.5, 0.5])
    chord = 1.0

    for aoa in aoa_list:
        print(f"Extracting features for AOA={aoa}°")
        x_f, _, _, _, _, _, _ = generate_training_data(
            chord, N_samples, 2000, 1000, lb, ub, aoa
        )
        x_f = x_f.to(device)

        # Extract features
        features = extract_features(model, x_f, layer_name=layer_name)

        if features is not None:
            all_features.append(features.cpu().numpy())
            all_aoas.extend([aoa] * features.shape[0])
            all_coords.append(x_f[:, :2].detach().cpu().numpy())

    # Concatenate all features
    features_combined = np.vstack(all_features)
    aoas_combined = np.array(all_aoas)
    coords_combined = np.vstack(all_coords)

    print(f"\nTotal samples: {features_combined.shape[0]}")
    print(f"Feature dimension: {features_combined.shape[1]}")

    # Optional: PCA preprocessing to reduce dimensionality (speeds up t-SNE)
    if features_combined.shape[1] > 50:
        print("Applying PCA preprocessing (80 -> 50 dims)...")
        pca = PCA(n_components=50, random_state=42)
        features_combined = pca.fit_transform(features_combined)
        print(f"Explained variance: {pca.explained_variance_ratio_.sum():.3f}")

    # Apply t-SNE
    print("Computing t-SNE embedding...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=2000, verbose=1)
    embeddings = tsne.fit_transform(features_combined)

    # Plot 1: Color by AOA
    plt.figure(figsize=(18, 5))

    plt.subplot(1, 3, 1)
    scatter = plt.scatter(embeddings[:, 0], embeddings[:, 1],
                          c=aoas_combined, cmap='viridis',
                          s=10, alpha=0.6)
    plt.colorbar(scatter, label='AOA (degrees)')
    plt.title(f't-SNE Embedding Colored by AOA\n(Layer: {layer_name}, Feature Space)',
              fontsize=12, fontweight='bold')
    plt.xlabel('t-SNE Dimension 1 (Abstract Feature Space)')
    plt.ylabel('t-SNE Dimension 2 (Abstract Feature Space)')
    plt.grid(True, alpha=0.3)

    # Plot 2: Color by x-coordinate
    plt.subplot(1, 3, 2)
    scatter = plt.scatter(embeddings[:, 0], embeddings[:, 1],
                          c=coords_combined[:, 0], cmap='coolwarm',
                          s=10, alpha=0.6)
    plt.colorbar(scatter, label='x/L (Physical)')
    plt.title(f't-SNE Embedding Colored by x-coordinate\n(Layer:  {layer_name}, Feature Space)',
              fontsize=12, fontweight='bold')
    plt.xlabel('t-SNE Dimension 1 (Abstract Feature Space)')
    plt.ylabel('t-SNE Dimension 2 (Abstract Feature Space)')
    plt.grid(True, alpha=0.3)

    # Plot 3: Color by y-coordinate
    plt.subplot(1, 3, 3)
    scatter = plt.scatter(embeddings[:, 0], embeddings[:, 1],
                          c=coords_combined[:, 1], cmap='RdYlBu',
                          s=10, alpha=0.6)
    plt.colorbar(scatter, label='y/L (Physical)')
    plt.title(f't-SNE Embedding Colored by y-coordinate\n(Layer: {layer_name}, Feature Space)',
              fontsize=12, fontweight='bold')
    plt.xlabel('t-SNE Dimension 1 (Abstract Feature Space)')
    plt.ylabel('t-SNE Dimension 2 (Abstract Feature Space)')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'tsne_visualization_{layer_name}.png', dpi=300, bbox_inches='tight')
    print(f"✅ Saved:  tsne_visualization_{layer_name}.png\n")
    plt.close()


def visualize_multiscale_branches_physical(model, aoa=0, N_samples=80000):
    """
    Compare multi-scale branch outputs in PHYSICAL DOMAIN (x, y coordinates)
    Shows where each scale branch makes predictions and their spatial patterns
    """
    lb = np.array([-0.5, -0.5])
    ub = np.array([1.5, 0.5])
    chord = 1.0

    print(f"Generating samples for multi-scale analysis (AOA={aoa}°)...")
    x_f, _, _, _, _, _, _ = generate_training_data(
        chord, N_samples, 2000, 500, lb, ub, aoa
    )
    x_f = x_f.to(device)

    # Extract PREDICTIONS from each scale branch (not intermediate features)
    model.eval()

    # Get main branch output
    with torch.no_grad():
        main_output = model(x_f)

    # Get individual scale branch outputs
    scale_outputs = []
    for i, scale_branch in enumerate(model.scale_layers):
        scale_input = x_f
        for layer in scale_branch:
            scale_input = layer(scale_input)
        scale_outputs.append(scale_input.detach().cpu().numpy())

    main_output_np = main_output.detach().cpu().numpy()

    # Compute scale contributions (weighted)
    scale_weights = [0.5, 0.3, 0.2]
    scale_contributions = [w * s for w, s in zip(scale_weights, scale_outputs)]

    # Final combined
    combined_output = main_output_np + sum(scale_contributions)

    # Extract physical coordinates
    x_phys = x_f[:, 0].detach().cpu().numpy()
    y_phys = x_f[:, 1].detach().cpu().numpy()

    # Get NACA 0012 airfoil coordinates
    x_airfoil, y_airfoil = get_airfoil_points(N_b=500)

    # Create 3x3 visualization in PHYSICAL SPACE
    fig, axes = plt.subplots(3, 3, figsize=(22, 18))

    # Row 1: Velocity magnitude from each scale
    for idx, (scale_output, weight) in enumerate(zip(scale_outputs, scale_weights)):
        ax = axes[0, idx]

        # Compute velocity magnitude
        u_scale = scale_output[:, 0]
        v_scale = scale_output[:, 1]
        vel_mag = np.sqrt(u_scale ** 2 + v_scale ** 2)

        scatter = ax.scatter(x_phys, y_phys, c=vel_mag,
                             cmap='jet', s=3, alpha=0.6, vmin=0, vmax=1.2)
        ax.plot(x_airfoil, y_airfoil, 'k-', linewidth=2)
        ax.fill(x_airfoil, y_airfoil, color='white', zorder=10)

        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Velocity Magnitude', fontsize=10)

        ax.set_xlim([lb[0], ub[0]])
        ax.set_ylim([lb[1], ub[1]])
        ax.set_aspect('equal')
        ax.set_xlabel('x/L (Physical)', fontsize=11)
        ax.set_ylabel('y/L (Physical)', fontsize=11)
        ax.set_title(f'Scale Branch {idx + 1} (w={weight})\nVelocity Magnitude (Physical Domain)',
                     fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)

    # Row 2: Pressure from each scale
    for idx, (scale_output, weight) in enumerate(zip(scale_outputs, scale_weights)):
        ax = axes[1, idx]

        p_scale = scale_output[:, 2]

        scatter = ax.scatter(x_phys, y_phys, c=p_scale,
                             cmap='RdBu_r', s=3, alpha=0.6)
        ax.plot(x_airfoil, y_airfoil, 'k-', linewidth=2)
        ax.fill(x_airfoil, y_airfoil, color='white', zorder=10)

        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Pressure (normalized)', fontsize=10)

        ax.set_xlim([lb[0], ub[0]])
        ax.set_ylim([lb[1], ub[1]])
        ax.set_aspect('equal')
        ax.set_xlabel('x/L (Physical)', fontsize=11)
        ax.set_ylabel('y/L (Physical)', fontsize=11)
        ax.set_title(f'Scale Branch {idx + 1} (w={weight})\nPressure (Physical Domain)',
                     fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)

    # Row 3: Comparison - Main, Combined, and Difference
    # Panel 1: Main branch
    ax = axes[2, 0]
    u_main = main_output_np[:, 0]
    v_main = main_output_np[:, 1]
    vel_main = np.sqrt(u_main ** 2 + v_main ** 2)

    scatter = ax.scatter(x_phys, y_phys, c=vel_main,
                         cmap='jet', s=3, alpha=0.6, vmin=0, vmax=1.2)
    ax.plot(x_airfoil, y_airfoil, 'k-', linewidth=2)
    ax.fill(x_airfoil, y_airfoil, color='white', zorder=10)

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Velocity Magnitude', fontsize=10)

    ax.set_xlim([lb[0], ub[0]])
    ax.set_ylim([lb[1], ub[1]])
    ax.set_aspect('equal')
    ax.set_xlabel('x/L (Physical)', fontsize=11)
    ax.set_ylabel('y/L (Physical)', fontsize=11)
    ax.set_title('Main Branch Only\n(Physical Domain)',
                 fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # Panel 2: Final combined
    ax = axes[2, 1]
    u_combined = combined_output[:, 0]
    v_combined = combined_output[:, 1]
    vel_combined = np.sqrt(u_combined ** 2 + v_combined ** 2)

    scatter = ax.scatter(x_phys, y_phys, c=vel_combined,
                         cmap='jet', s=3, alpha=0.6, vmin=0, vmax=1.2)
    ax.plot(x_airfoil, y_airfoil, 'k-', linewidth=2)
    ax.fill(x_airfoil, y_airfoil, color='white', zorder=10)

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Velocity Magnitude', fontsize=10)

    ax.set_xlim([lb[0], ub[0]])
    ax.set_ylim([lb[1], ub[1]])
    ax.set_aspect('equal')
    ax.set_xlabel('x/L (Physical)', fontsize=11)
    ax.set_ylabel('y/L (Physical)', fontsize=11)
    ax.set_title('Combined Output (Main + Scales)\n(Physical Domain)',
                 fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # Panel 3: Scale correction magnitude
    ax = axes[2, 2]
    scale_total_u = sum(s[:, 0] for s in scale_contributions)
    scale_total_v = sum(s[:, 1] for s in scale_contributions)
    correction_mag = np.sqrt(scale_total_u ** 2 + scale_total_v ** 2)

    scatter = ax.scatter(x_phys, y_phys, c=correction_mag,
                         cmap='hot_r', s=3, alpha=0.6)
    ax.plot(x_airfoil, y_airfoil, 'k-', linewidth=2)
    ax.fill(x_airfoil, y_airfoil, color='white', zorder=10)

    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Correction Magnitude', fontsize=10)

    ax.set_xlim([lb[0], ub[0]])
    ax.set_ylim([lb[1], ub[1]])
    ax.set_aspect('equal')
    ax.set_xlabel('x/L (Physical)', fontsize=11)
    ax.set_ylabel('y/L (Physical)', fontsize=11)
    ax.set_title('Total Scale Correction\n(Physical Domain)',
                 fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

    plt.suptitle(
        f'Multi-Scale Branch Outputs in Physical Domain (AOA={aoa}°)\nShowing Spatial Distribution of Each Scale\'s Contribution',
        fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig('multiscale_branches_physical_space.png', dpi=300, bbox_inches='tight')
    print("✅ Saved:  multiscale_branches_physical_space.png\n")
    plt.close()

    # Print statistics
    print("\n📊 Multi-Scale Branch Statistics (Physical Domain):")
    for idx, (scale_output, weight) in enumerate(zip(scale_outputs, scale_weights)):
        vel_mag = np.sqrt(scale_output[:, 0] ** 2 + scale_output[:, 1] ** 2)
        print(f"   Scale {idx + 1} (weight={weight}):")
        print(f"      Mean velocity magnitude: {np.mean(vel_mag):.4f}")
        print(f"      Std velocity magnitude: {np.std(vel_mag):.4f}")
        print(f"      Mean pressure: {np.mean(scale_output[:, 2]):.4f}")

    print(f"\n   Main Branch:")
    print(f"      Mean velocity magnitude: {np.mean(vel_main):.4f}")
    print(f"   Combined Output:")
    print(f"      Mean velocity magnitude: {np.mean(vel_combined):.4f}")
    print(f"   Scale Correction:")
    print(f"      Mean correction magnitude: {np.mean(correction_mag):.4f}")
    print(f"      Max correction:  {np.max(correction_mag):.4f}\n")


def visualize_physics_aware_rdb_physical(model, aoa=0, N_samples=80000):
    """
    Visualize velocity vs pressure predictions in PHYSICAL DOMAIN (x, y coordinates)
    Shows spatial distribution of velocity-pressure decomposition effects
    """
    lb = np.array([-0.5, -0.5])
    ub = np.array([1.5, 0.5])
    chord = 1.0

    print(f"Generating samples for Physics-Aware RDB analysis (AOA={aoa}°)...")
    x_f, _, _, _, _, _, _ = generate_training_data(
        chord, N_samples, 2000, 1000, lb, ub, aoa
    )
    x_f = x_f.to(device)

    # Get full model predictions
    model.eval()
    with torch.no_grad():
        predictions = model(x_f)

    # Extract physical coordinates
    x_phys = x_f[:, 0].detach().cpu().numpy()
    y_phys = x_f[:, 1].detach().cpu().numpy()

    # Extract predictions
    u_pred = predictions[:, 0].detach().cpu().numpy()
    v_pred = predictions[:, 1].detach().cpu().numpy()
    p_pred = predictions[:, 2].detach().cpu().numpy()

    # Compute derived quantities
    vel_magnitude = np.sqrt(u_pred ** 2 + v_pred ** 2)

    # Compute divergence using numerical gradients
    # Create a simple grid for gradient computation
    from scipy.interpolate import griddata

    # Create regular grid
    xi = np.linspace(lb[0], ub[0], 100)
    yi = np.linspace(lb[1], ub[1], 80)
    Xi, Yi = np.meshgrid(xi, yi)

    # Interpolate u and v onto grid
    u_grid = griddata((x_phys, y_phys), u_pred, (Xi, Yi), method='linear', fill_value=0)
    v_grid = griddata((x_phys, y_phys), v_pred, (Xi, Yi), method='linear', fill_value=0)

    # Compute divergence
    du_dx = np.gradient(u_grid, xi, axis=1)
    dv_dy = np.gradient(v_grid, yi, axis=0)
    divergence_grid = du_dx + dv_dy

    # Interpolate back to original points
    divergence = griddata((Xi.ravel(), Yi.ravel()), divergence_grid.ravel(),
                          (x_phys, y_phys), method='linear', fill_value=0)

    # Get NACA 0012 airfoil coordinates
    x_airfoil, y_airfoil = get_airfoil_points(N_b=500)

    # Create comprehensive 2x3 visualization
    fig, axes = plt.subplots(2, 3, figsize=(22, 14))

    # Panel 1: U-velocity component
    ax = axes[0, 0]
    scatter = ax.scatter(x_phys, y_phys, c=u_pred, cmap='RdBu_r', s=3, alpha=0.6)
    ax.plot(x_airfoil, y_airfoil, 'k-', linewidth=2)
    ax.fill(x_airfoil, y_airfoil, color='white', zorder=10)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('u (normalized)', fontsize=11)
    ax.set_xlim([lb[0], ub[0]])
    ax.set_ylim([lb[1], ub[1]])
    ax.set_aspect('equal')
    ax.set_xlabel('x/L (Physical)', fontsize=12)
    ax.set_ylabel('y/L (Physical)', fontsize=12)
    ax.set_title('U-Velocity Component\n(Physical Domain)', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # Panel 2: V-velocity component
    ax = axes[0, 1]
    scatter = ax.scatter(x_phys, y_phys, c=v_pred, cmap='RdBu_r', s=3, alpha=0.6)
    ax.plot(x_airfoil, y_airfoil, 'k-', linewidth=2)
    ax.fill(x_airfoil, y_airfoil, color='white', zorder=10)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('v (normalized)', fontsize=11)
    ax.set_xlim([lb[0], ub[0]])
    ax.set_ylim([lb[1], ub[1]])
    ax.set_aspect('equal')
    ax.set_xlabel('x/L (Physical)', fontsize=12)
    ax.set_ylabel('y/L (Physical)', fontsize=12)
    ax.set_title('V-Velocity Component\n(Physical Domain)', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # Panel 3: Velocity Magnitude
    ax = axes[0, 2]
    scatter = ax.scatter(x_phys, y_phys, c=vel_magnitude, cmap='jet', s=3, alpha=0.6)
    ax.plot(x_airfoil, y_airfoil, 'k-', linewidth=2)
    ax.fill(x_airfoil, y_airfoil, color='white', zorder=10)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('|V| (normalized)', fontsize=11)
    ax.set_xlim([lb[0], ub[0]])
    ax.set_ylim([lb[1], ub[1]])
    ax.set_aspect('equal')
    ax.set_xlabel('x/L (Physical)', fontsize=12)
    ax.set_ylabel('y/L (Physical)', fontsize=12)
    ax.set_title('Velocity Magnitude\n(Physical Domain)', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # Panel 4: Pressure
    ax = axes[1, 0]
    scatter = ax.scatter(x_phys, y_phys, c=p_pred, cmap='coolwarm', s=3, alpha=0.6)
    ax.plot(x_airfoil, y_airfoil, 'k-', linewidth=2)
    ax.fill(x_airfoil, y_airfoil, color='white', zorder=10)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('p (normalized)', fontsize=11)
    ax.set_xlim([lb[0], ub[0]])
    ax.set_ylim([lb[1], ub[1]])
    ax.set_aspect('equal')
    ax.set_xlabel('x/L (Physical)', fontsize=12)
    ax.set_ylabel('y/L (Physical)', fontsize=12)
    ax.set_title('Pressure Field\n(Physical Domain)', fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # Panel 5: Divergence (incompressibility check)
    ax = axes[1, 1]
    scatter = ax.scatter(x_phys, y_phys, c=np.log10(np.abs(divergence) + 1e-10),
                         cmap='hot_r', s=3, alpha=0.6, vmin=-8, vmax=-3)
    ax.plot(x_airfoil, y_airfoil, 'k-', linewidth=2)
    ax.fill(x_airfoil, y_airfoil, color='white', zorder=10)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('log₁₀(|∇·u|)', fontsize=11)
    ax.set_xlim([lb[0], ub[0]])
    ax.set_ylim([lb[1], ub[1]])
    ax.set_aspect('equal')
    ax.set_xlabel('x/L (Physical)', fontsize=12)
    ax.set_ylabel('y/L (Physical)', fontsize=12)
    ax.set_title('Divergence (Incompressibility)\n(Physical Domain)',
                 fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)

    # Panel 6: Velocity streamlines + pressure contours
    ax = axes[1, 2]

    # Create streamline plot
    # Grid for streamlines
    u_stream = griddata((x_phys, y_phys), u_pred, (Xi, Yi), method='linear', fill_value=0)
    v_stream = griddata((x_phys, y_phys), v_pred, (Xi, Yi), method='linear', fill_value=0)
    p_contour = griddata((x_phys, y_phys), p_pred, (Xi, Yi), method='linear', fill_value=0)

    # Plot pressure contours
    contour = ax.contourf(Xi, Yi, p_contour, levels=20, cmap='coolwarm', alpha=0.7)

    # Add streamlines
    ax.streamplot(Xi, Yi, u_stream, v_stream, color='black', density=1.5,
                  linewidth=0.8, arrowsize=1.2)

    # Add airfoil
    ax.plot(x_airfoil, y_airfoil, 'k-', linewidth=3)
    ax.fill(x_airfoil, y_airfoil, color='white', zorder=10)

    cbar = plt.colorbar(contour, ax=ax)
    cbar.set_label('Pressure (normalized)', fontsize=11)

    ax.set_xlim([lb[0], ub[0]])
    ax.set_ylim([lb[1], ub[1]])
    ax.set_aspect('equal')
    ax.set_xlabel('x/L (Physical)', fontsize=12)
    ax.set_ylabel('y/L (Physical)', fontsize=12)
    ax.set_title('Streamlines + Pressure\n(Physical Domain)',
                 fontsize=13, fontweight='bold')
    ax.grid(True, alpha=0.3)

    plt.suptitle(
        f'Physics-Aware RDB Output:  Velocity-Pressure Fields in Physical Domain (AOA={aoa}°)\nDemonstrating Divergence-Free Velocity and Smooth Pressure',
        fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig('physics_aware_rdb_physical_space.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: physics_aware_rdb_physical_space.png\n")
    plt.close()

    # Print statistics
    print("\n📊 Physics-Aware RDB Statistics (Physical Domain):")
    print(f"   U-velocity: mean={np.mean(u_pred):.4f}, std={np.std(u_pred):.4f}")
    print(f"   V-velocity: mean={np.mean(v_pred):.4f}, std={np.std(v_pred):.4f}")
    print(f"   Pressure: mean={np.mean(p_pred):.4f}, std={np.std(p_pred):.4f}")
    print(f"   Velocity magnitude: mean={np.mean(vel_magnitude):.4f}, max={np.max(vel_magnitude):.4f}")
    print(f"   Divergence:  mean(|∇·u|)={np.mean(np.abs(divergence)):.2e}, max={np.max(np.abs(divergence)):.2e}")
    print(f"   Incompressibility quality: {100 * (1 - np.mean(np.abs(divergence))):.2f}%\n")

def visualize_prediction_errors_tsne(model, aoa=0, N_samples=80000):
    """
    Use t-SNE to visualize regions with high/low prediction errors (Feature Space)
    """
    try:
        from data_utils import load_steady_data
    except:
        print("❌ load_steady_data not available.  Skipping t-SNE error analysis.")
        return

    lb = np.array([-0.5, -0.5])
    ub = np.array([1.5, 0.5])
    chord = 1.0
    rho = 0.000544567
    U_inf = 171.5

    # Load reference data
    data_filename = f'ICEM-N12-AOA{int(aoa)}'
    try:
        print(f"Loading reference data from {data_filename}...")
        data_coords, data_values = load_steady_data(data_filename, L=chord,
                                                    U_inf=U_inf, rho=rho,
                                                    aoa_deg=aoa)
    except Exception as e:
        print(f"❌ Error loading reference data file '{data_filename}':")
        print(f"   {e}")
        print(f"\n💡 Skipping t-SNE error analysis (requires CFD reference data)")
        return

    data_coords = data_coords.to(device)
    data_values = data_values.to(device)

    print(f"Reference data shape: {data_coords.shape}")
    print(f"Reference values shape: {data_values.shape}")

    # Subsample if too many points (for faster t-SNE)
    if data_coords.shape[0] > N_samples:
        indices = torch.randperm(data_coords.shape[0])[:N_samples]
        data_coords = data_coords[indices]
        data_values = data_values[indices]
        print(f"Subsampled to {N_samples} points for t-SNE efficiency")

    # Extract features and compute errors
    print("Extracting encoder features...")
    features = extract_features(model, data_coords, layer_name='encoder')

    if features is None:
        print("❌ Failed to extract features")
        return

    print("Computing predictions and errors...")
    model.eval()
    with torch.no_grad():
        predictions = model(data_coords)

    # Compute pointwise errors (MSE per sample)
    errors = torch.mean((predictions - data_values) ** 2, dim=1).detach().cpu().numpy()

    # Get coordinates for additional coloring
    coords = data_coords[:, :2].detach().cpu().numpy()

    # Compute component-wise errors
    u_error = ((predictions[:, 0] - data_values[:, 0]) ** 2).detach().cpu().numpy()
    v_error = ((predictions[:, 1] - data_values[:, 1]) ** 2).detach().cpu().numpy()
    p_error = ((predictions[:, 2] - data_values[:, 2]) ** 2).detach().cpu().numpy()

    print(f"\n📊 Error Statistics:")
    print(f"   Mean error: {np.mean(errors):.6f}")
    print(f"   Median error: {np.median(errors):.6f}")
    print(f"   Max error: {np.max(errors):.6f}")
    print(f"   90th percentile: {np.percentile(errors, 90):.6f}")
    print(f"   u-velocity MSE: {np.mean(u_error):.6f}")
    print(f"   v-velocity MSE: {np.mean(v_error):.6f}")
    print(f"   pressure MSE: {np.mean(p_error):.6f}\n")

    # Apply t-SNE
    print("Computing t-SNE for error analysis...")
    features_np = features.cpu().numpy()

    # PCA preprocessing if high-dimensional
    if features_np.shape[1] > 50:
        print("Applying PCA preprocessing...")
        pca = PCA(n_components=50, random_state=42)
        features_np = pca.fit_transform(features_np)
        print(f"Explained variance: {pca.explained_variance_ratio_.sum():.3f}")

    # Apply t-SNE
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000, verbose=1)
    embeddings = tsne.fit_transform(features_np)

    # Create comprehensive visualization
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))

    # Plot 1: Total error (log scale)
    scatter1 = axes[0, 0].scatter(embeddings[:, 0], embeddings[:, 1],
                                  c=np.log10(errors + 1e-10), cmap='hot_r',
                                  s=20, alpha=0.7)
    cbar1 = plt.colorbar(scatter1, ax=axes[0, 0])
    cbar1.set_label('log₁₀(MSE)', fontsize=10)
    axes[0, 0].set_title(f't-SNE Colored by Total Prediction Error\n(Feature Space, AOA={aoa}°)',
                         fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('t-SNE Dimension 1 (Abstract Feature Space)')
    axes[0, 0].set_ylabel('t-SNE Dimension 2 (Abstract Feature Space)')
    axes[0, 0].grid(True, alpha=0.3)

    # Plot 2: High vs Low error regions
    error_threshold = np.percentile(errors, 90)
    colors_binary = ['#2ecc71' if e < error_threshold else '#e74c3c' for e in errors]
    axes[0, 1].scatter(embeddings[:, 0], embeddings[:, 1],
                       c=colors_binary, s=20, alpha=0.6)

    from matplotlib.patches import Patch
    n_low = np.sum(errors < error_threshold)
    n_high = np.sum(errors >= error_threshold)
    legend_elements = [
        Patch(facecolor='#2ecc71', label=f'Low Error (<90th %ile, n={n_low})'),
        Patch(facecolor='#e74c3c', label=f'High Error (≥90th %ile, n={n_high})')
    ]
    axes[0, 1].legend(handles=legend_elements, loc='best', fontsize=10)
    axes[0, 1].set_title(f't-SNE: High vs Low Error Regions\n(Threshold: {error_threshold:.6f})',
                         fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('t-SNE Dimension 1 (Abstract Feature Space)')
    axes[0, 1].set_ylabel('t-SNE Dimension 2 (Abstract Feature Space)')
    axes[0, 1].grid(True, alpha=0.3)

    # Plot 3: u-velocity error
    scatter3 = axes[1, 0].scatter(embeddings[:, 0], embeddings[:, 1],
                                  c=np.log10(u_error + 1e-10), cmap='Reds',
                                  s=20, alpha=0.7)
    cbar3 = plt.colorbar(scatter3, ax=axes[1, 0])
    cbar3.set_label('log₁₀(u-MSE)', fontsize=10)
    axes[1, 0].set_title('u-Velocity Error in Feature Space',
                         fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('t-SNE Dimension 1 (Abstract)')
    axes[1, 0].set_ylabel('t-SNE Dimension 2 (Abstract)')
    axes[1, 0].grid(True, alpha=0.3)

    # Plot 4: v-velocity error
    scatter4 = axes[1, 1].scatter(embeddings[:, 0], embeddings[:, 1],
                                  c=np.log10(v_error + 1e-10), cmap='Blues',
                                  s=20, alpha=0.7)
    cbar4 = plt.colorbar(scatter4, ax=axes[1, 1])
    cbar4.set_label('log₁₀(v-MSE)', fontsize=10)
    axes[1, 1].set_title('v-Velocity Error in Feature Space',
                         fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('t-SNE Dimension 1 (Abstract)')
    axes[1, 1].set_ylabel('t-SNE Dimension 2 (Abstract)')
    axes[1, 1].grid(True, alpha=0.3)

    plt.suptitle(f'Prediction Error Analysis via t-SNE Feature Space (AOA={aoa}°)',
                 fontsize=15, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig('tsne_error_analysis_feature_space.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: tsne_error_analysis_feature_space.png\n")
    plt.close()


def visualize_errors_physical_space(model, aoa=0, N_samples=80000):
    """
    Visualize prediction errors in ACTUAL physical (x, y) coordinates with airfoil
    """
    try:
        from data_utils import load_steady_data
    except:
        print("❌ load_steady_data not available. Skipping physical space error analysis.")
        return

    # ✅ Import formatter at the top
    from matplotlib.ticker import FormatStrFormatter

    lb = np.array([-0.5, -0.5])
    ub = np.array([1.5, 0.5])
    chord = 1.0
    rho = 0.000544567
    U_inf = 171.5

    # Load reference data
    data_filename = f'ICEM-N12-AOA{int(aoa)}'
    try:
        print(f"Loading reference data from {data_filename}...")
        data_coords, data_values = load_steady_data(data_filename, L=chord,
                                                    U_inf=U_inf, rho=rho,
                                                    aoa_deg=aoa)
    except Exception as e:
        print(f"❌ Error loading reference data:    {e}")
        print(f"💡 Skipping physical space error analysis (requires CFD reference data)")
        return

    data_coords = data_coords.to(device)
    data_values = data_values.to(device)

    # Subsample if needed
    if data_coords.shape[0] > N_samples:
        indices = torch.randperm(data_coords.shape[0])[:N_samples]
        data_coords = data_coords[indices]
        data_values = data_values[indices]
        print(f"Subsampled to {N_samples} points for visualization")

    # Get predictions and compute errors
    print("Computing predictions...")
    model.eval()
    with torch.no_grad():
        predictions = model(data_coords)

    # Extract physical coordinates
    x_phys = data_coords[:, 0].detach().cpu().numpy()
    y_phys = data_coords[:, 1].detach().cpu().numpy()

    # Compute errors
    errors = torch.mean((predictions - data_values) ** 2, dim=1).detach().cpu().numpy()
    u_error = ((predictions[:, 0] - data_values[:, 0]) ** 2).detach().cpu().numpy()
    v_error = ((predictions[:, 1] - data_values[:, 1]) ** 2).detach().cpu().numpy()
    p_error = ((predictions[:, 2] - data_values[:, 2]) ** 2).detach().cpu().numpy()

    # Get NACA 0012 airfoil coordinates
    x_airfoil, y_airfoil = get_airfoil_points(N_b=500)

    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(22, 18))

    # ═══════════════════════════════════════════════════════════════════════════
    # PLOT 1: TOTAL ERROR
    # ═══════════════════════════════════════════════════════════════════════════
    scatter1 = axes[0, 0].scatter(x_phys, y_phys, c=np.log10(errors + 1e-10),
                                  cmap='hot_r', s=7, alpha=0.8)
    axes[0, 0].plot(x_airfoil, y_airfoil, 'k-', linewidth=3, label='NACA 0012')
    axes[0, 0].fill(x_airfoil, y_airfoil, color='white', zorder=10)

    cbar1 = plt.colorbar(scatter1, ax=axes[0, 0],
                         fraction=0.036, pad=0.04, aspect=18, shrink=0.45)
    cbar1.set_label('log₁₀(Total MSE)', fontsize=18, fontweight='bold')
    cbar1.ax.tick_params(labelsize=18)

    axes[0, 0].set_xlim([lb[0], ub[0]])
    axes[0, 0].set_ylim([lb[1], ub[1]])
    axes[0, 0].set_aspect('equal')

    # ✅ FIX: Set both axes to 1 decimal place
    axes[0, 0].xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    axes[0, 0].yaxis.set_major_formatter(FormatStrFormatter('%.1f'))

    axes[0, 0].set_xlabel('X', fontsize=18, fontweight='bold')
    axes[0, 0].set_ylabel('Y', fontsize=18, fontweight='bold')
    axes[0, 0].set_title(f'Total Prediction Error (AOA={aoa}°)',
                         fontsize=18, fontweight='bold', pad=8)

    axes[0, 0].tick_params(axis='both', labelsize=18)
    axes[0, 0].legend(loc='upper right', fontsize=18, framealpha=0.9)
    axes[0, 0].grid(True, alpha=0.3, linestyle='--', linewidth=0.8)

    # ═══════════════════════════════════════════════════════════════════════════
    # PLOT 2: U-VELOCITY ERROR
    # ═══════════════════════════════════════════════════════════════════════════
    scatter2 = axes[0, 1].scatter(x_phys, y_phys, c=np.log10(u_error + 1e-10),
                                  cmap='Reds', s=7, alpha=0.8)
    axes[0, 1].plot(x_airfoil, y_airfoil, 'k-', linewidth=3, label='NACA 0012')
    axes[0, 1].fill(x_airfoil, y_airfoil, color='white', zorder=10)

    cbar2 = plt.colorbar(scatter2, ax=axes[0, 1],
                         fraction=0.036, pad=0.04, aspect=18, shrink=0.45)
    cbar2.set_label('log₁₀(u-velocity MSE)', fontsize=18, fontweight='bold')
    cbar2.ax.tick_params(labelsize=18)

    axes[0, 1].set_xlim([lb[0], ub[0]])
    axes[0, 1].set_ylim([lb[1], ub[1]])
    axes[0, 1].set_aspect('equal')

    # ✅ FIX: Set both axes to 1 decimal place
    axes[0, 1].xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    axes[0, 1].yaxis.set_major_formatter(FormatStrFormatter('%.1f'))

    axes[0, 1].set_xlabel('X', fontsize=18, fontweight='bold')
    axes[0, 1].set_ylabel('Y', fontsize=18, fontweight='bold')
    axes[0, 1].set_title('u-Velocity Error Distribution', fontsize=18, fontweight='bold', pad=8)

    axes[0, 1].tick_params(axis='both', labelsize=18)
    axes[0, 1].grid(True, alpha=0.3, linestyle='--', linewidth=0.8)

    # ═══════════════════════════════════════════════════════════════════════════
    # PLOT 3: V-VELOCITY ERROR
    # ═══════════════════════════════════════════════════════════════════════════
    scatter3 = axes[1, 0].scatter(x_phys, y_phys, c=np.log10(v_error + 1e-10),
                                  cmap='Blues', s=7, alpha=0.8)
    axes[1, 0].plot(x_airfoil, y_airfoil, 'k-', linewidth=3, label='NACA 0012')
    axes[1, 0].fill(x_airfoil, y_airfoil, color='white', zorder=10)

    cbar3 = plt.colorbar(scatter3, ax=axes[1, 0],
                         fraction=0.036, pad=0.04, aspect=18, shrink=0.45)
    cbar3.set_label('log₁₀(v-velocity MSE)', fontsize=18, fontweight='bold')
    cbar3.ax.tick_params(labelsize=18)

    axes[1, 0].set_xlim([lb[0], ub[0]])
    axes[1, 0].set_ylim([lb[1], ub[1]])
    axes[1, 0].set_aspect('equal')

    # ✅ FIX: Set both axes to 1 decimal place
    axes[1, 0].xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    axes[1, 0].yaxis.set_major_formatter(FormatStrFormatter('%.1f'))

    axes[1, 0].set_xlabel('X', fontsize=18, fontweight='bold')
    axes[1, 0].set_ylabel('Y', fontsize=18, fontweight='bold')
    axes[1, 0].set_title('v-Velocity Error Distribution', fontsize=18, fontweight='bold', pad=8)

    axes[1, 0].tick_params(axis='both', labelsize=18)
    axes[1, 0].grid(True, alpha=0.3, linestyle='--', linewidth=0.8)

    # ═══════════════════════════════════════════════════════════════════════════
    # PLOT 4: PRESSURE ERROR
    # ═══════════════════════════════════════════════════════════════════════════
    scatter4 = axes[1, 1].scatter(x_phys, y_phys, c=np.log10(p_error + 1e-10),
                                  cmap='Greens', s=7, alpha=0.8)
    axes[1, 1].plot(x_airfoil, y_airfoil, 'k-', linewidth=3, label='NACA 0012')
    axes[1, 1].fill(x_airfoil, y_airfoil, color='white', zorder=10)

    cbar4 = plt.colorbar(scatter4, ax=axes[1, 1],
                         fraction=0.036, pad=0.04, aspect=18, shrink=0.45)
    cbar4.set_label('log₁₀(Pressure MSE)', fontsize=18, fontweight='bold')
    cbar4.ax.tick_params(labelsize=18)

    axes[1, 1].set_xlim([lb[0], ub[0]])
    axes[1, 1].set_ylim([lb[1], ub[1]])
    axes[1, 1].set_aspect('equal')

    # ✅ FIX: Set both axes to 1 decimal place
    axes[1, 1].xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    axes[1, 1].yaxis.set_major_formatter(FormatStrFormatter('%.1f'))

    axes[1, 1].set_xlabel('X', fontsize=18, fontweight='bold')
    axes[1, 1].set_ylabel('Y', fontsize=18, fontweight='bold')
    axes[1, 1].set_title('Pressure Error Distribution', fontsize=18, fontweight='bold', pad=8)

    axes[1, 1].tick_params(axis='both', labelsize=18)
    axes[1, 1].grid(True, alpha=0.3, linestyle='--', linewidth=0.8)

    # Main title and save
    plt.suptitle(f'Prediction Errors in Physical Domain with NACA 0012 Airfoil (AOA={aoa}°)',
                 fontsize=20, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig('errors_physical_space.png', dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print("✅ Saved:  errors_physical_space.png\n")
    plt.close()

    # Print error statistics
    print("\n📊 Error Statistics by Physical Region:")
    near_airfoil = (np.abs(x_phys) < 1.5) & (np.abs(y_phys) < 0.5)
    if np.sum(near_airfoil) > 0:
        print(f"   Near Airfoil: Mean MSE = {np.mean(errors[near_airfoil]):.6f}")

    wake = (x_phys > 1.0) & (np.abs(y_phys) < 1.0)
    if np.sum(wake) > 0:
        print(f"   Wake Region: Mean MSE = {np.mean(errors[wake]):.6f}")

    far_field = (np.abs(x_phys) > 3.0) | (np.abs(y_phys) > 3.0)
    if np.sum(far_field) > 0:
        print(f"   Far Field: Mean MSE = {np.mean(errors[far_field]):.6f}\n")

def visualize_tsne_with_airfoil_overlay(model, aoa=0, N_samples=80000):
    """
    t-SNE with airfoil boundary points highlighted in feature space
    """
    lb = np.array([-0.5, -0.5])
    ub = np.array([1.5, 0.5])
    chord = 1.0

    # Generate domain collocation points
    print(f"Generating domain and airfoil samples (AOA={aoa}°)...")
    x_f, _, _, _, _, _, airfoil_points = generate_training_data(
        chord, N_samples, 1000, 100, lb, ub, aoa
    )
    x_f = x_f.to(device)
    airfoil_points = airfoil_points.to(device)

    # Extract features for both
    print("Extracting features...")
    features_domain = extract_features(model, x_f, layer_name='encoder')
    features_airfoil = extract_features(model, airfoil_points, layer_name='encoder')

    if features_domain is None or features_airfoil is None:
        print("❌ Failed to extract features")
        return

    # Combine for joint t-SNE
    all_features = torch.cat([features_domain, features_airfoil], dim=0).cpu().numpy()

    # Labels:  0 = domain, 1 = airfoil
    labels = np.array([0] * features_domain.shape[0] + [1] * features_airfoil.shape[0])

    # Apply t-SNE
    print("Computing joint t-SNE...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000, verbose=1)
    embeddings = tsne.fit_transform(all_features)

    # Split back
    domain_embed = embeddings[labels == 0]
    airfoil_embed = embeddings[labels == 1]

    # Get physical coordinates for coloring
    coords = x_f[:, : 2].detach().cpu().numpy()

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    # Plot 1: Colored by x-coordinate
    scatter1 = axes[0].scatter(domain_embed[:, 0], domain_embed[:, 1],
                               c=coords[:, 0], cmap='coolwarm', s=10, alpha=0.5)
    axes[0].scatter(airfoil_embed[:, 0], airfoil_embed[:, 1],
                    c='black', s=30, alpha=1.0, marker='s',
                    edgecolors='yellow', linewidths=1.5, label='Airfoil Boundary')
    cbar1 = plt.colorbar(scatter1, ax=axes[0])
    cbar1.set_label('x/L (Physical)')
    axes[0].legend(fontsize=12, loc='best')
    axes[0].set_title(f't-SNE with Airfoil Boundary Highlighted\n(Colored by x-coord, Feature Space, AOA={aoa}°)',
                      fontsize=13, fontweight='bold')
    axes[0].set_xlabel('t-SNE Dimension 1 (Abstract Feature Space)')
    axes[0].set_ylabel('t-SNE Dimension 2 (Abstract Feature Space)')
    axes[0].grid(True, alpha=0.3)

    # Plot 2: Colored by y-coordinate
    scatter2 = axes[1].scatter(domain_embed[:, 0], domain_embed[:, 1],
                               c=coords[:, 1], cmap='RdYlBu', s=10, alpha=0.5)
    axes[1].scatter(airfoil_embed[:, 0], airfoil_embed[:, 1],
                    c='black', s=30, alpha=1.0, marker='s',
                    edgecolors='yellow', linewidths=1.5, label='Airfoil Boundary')
    cbar2 = plt.colorbar(scatter2, ax=axes[1])
    cbar2.set_label('y/L (Physical)')
    axes[1].legend(fontsize=12, loc='best')
    axes[1].set_title(f't-SNE with Airfoil Boundary Highlighted\n(Colored by y-coord, Feature Space, AOA={aoa}°)',
                      fontsize=13, fontweight='bold')
    axes[1].set_xlabel('t-SNE Dimension 1 (Abstract Feature Space)')
    axes[1].set_ylabel('t-SNE Dimension 2 (Abstract Feature Space)')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('tsne_with_airfoil_overlay.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: tsne_with_airfoil_overlay.png\n")
    plt.close()


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print(" RDB-MSPINN:  t-SNE ANALYSIS & ERROR VISUALIZATION")
    print("=" * 70 + "\n")

    # Load trained model
    layers = [3, 80, 80, 80, 80,80, 80,80, 80,80, 80,  3]
    model = MultiScalePINN(layers, activation='tanh').to(device)

    # Load trained weights with DataParallel compatibility
    model_path = 'FINAL-PINNS-MODEL.pth'

    # Try alternative model names if default not found
    alternative_paths = [
        '1FINAL-PINNS-MODEL.pth',
        'FINAL-PINNS-MODEL-EPOCH150000.pth',
        'FINAL-PINNS-MODEL-EPOCH60000.pth',
    ]

    model_loaded = False
    for path in alternative_paths:
        if os.path.exists(path):
            try:
                print(f"Loading model from {path}...")
                model = load_model_from_checkpoint(model, path, device)
                print(f"✅ Model loaded successfully from {path}!\n")
                model_loaded = True
                break
            except Exception as e:
                print(f"❌ Failed to load {path}: {e}")
                continue

    if not model_loaded:
        print(f"❌ Error: No valid model checkpoint found!")
        print(f"   Current directory: {os.getcwd()}")
        print(f"   Available . pth files:")
        pth_files = [f for f in os.listdir('.') if f.endswith('.pth')]
        if pth_files:
            for f in pth_files:
                print(f"   - {f}")
        else:
            print("   (none found)")
        print("\n💡 Please ensure a trained model checkpoint is in the current directory.")
        exit()

    # Set model to evaluation mode
    model.eval()

    # ========================================================================
    # PART 1: t-SNE FEATURE SPACE ANALYSIS
    # ========================================================================
    '''
    print("\n" + "=" * 70)
    print("PART 1: t-SNE FEATURE SPACE ANALYSIS")
    print("=" * 70)
    print("NOTE: These visualizations show ABSTRACT FEATURE SPACE (80D→2D)")
    print("      NOT physical (x,y) coordinates!")
    print("=" * 70 + "\n")

    # 1. t-SNE by AOA
    print("=" * 70)
    print("1. t-SNE Visualization by AOA (Encoder Layer)")
    print("=" * 70)
    visualize_tsne_by_aoa(model, aoa_list=[0, 1, 2, 3],
                          N_samples=80000, layer_name='encoder')
    
    # 3. Multi-scale branches IN PHYSICAL SPACE
    print("\n" + "=" * 70)
    print("3. Multi-Scale Branch Outputs (PHYSICAL DOMAIN)")
    print("=" * 70)
    visualize_multiscale_branches_physical(model, aoa=0, N_samples=80000)

    # 2. Physics-Aware RDB separation IN PHYSICAL SPACE
    print("\n" + "=" * 70)
    print("2. Physics-Aware RDB:   Velocity-Pressure Fields (PHYSICAL DOMAIN)")
    print("=" * 70)
    visualize_physics_aware_rdb_physical(model, aoa=0, N_samples=80000)

    # 4. t-SNE error analysis (feature space)
    print("\n" + "=" * 70)
    print("4. Prediction Error Analysis (t-SNE Feature Space)")
    print("=" * 70)
    visualize_prediction_errors_tsne(model, aoa=0, N_samples=80000)

    # 5. t-SNE with airfoil overlay
    print("\n" + "=" * 70)
    print("5. t-SNE with Airfoil Boundary Overlay")
    print("=" * 70)
    visualize_tsne_with_airfoil_overlay(model, aoa=0, N_samples=80000)
    '''
    # ========================================================================
    # PART 2: PHYSICAL DOMAIN ERROR ANALYSIS
    # ========================================================================

    print("\n\n" + "=" * 70)
    print("PART 2: PHYSICAL DOMAIN ERROR ANALYSIS")
    print("=" * 70)
    print("NOTE: These visualizations show ACTUAL PHYSICAL DOMAIN (x,y)")
    print("      with NACA 0012 airfoil geometry visible!")
    print("=" * 70 + "\n")

    # 6. Physical space error analysis
    print("=" * 70)
    print("6. Prediction Errors in Physical Domain (with Airfoil)")
    print("=" * 70)
    visualize_errors_physical_space(model, aoa=0, N_samples=80000)

    # ========================================================================
    # SUMMARY
    # ========================================================================

    print("\n\n" + "=" * 70)
    print("✅ ALL VISUALIZATIONS COMPLETED!")
    print("=" * 70)
    print("\n📊 Generated Files:")
    print("   Feature Space Analysis (t-SNE - Abstract 2D projections):")
    print("   - tsne_visualization_encoder.png")
    print("   - tsne_physics_aware_separation.png")
    print("   - tsne_multiscale_branches.png")
    print("   - tsne_error_analysis_feature_space.png")
    print("   - tsne_with_airfoil_overlay.png")
    print("\n   Physical Domain Analysis (Actual x,y coordinates):")
    print("   - errors_physical_space.png  ← SHOWS NACA 0012 AIRFOIL!")
    print("\n" + "=" * 70)
    print("📖 INTERPRETATION GUIDE:")
    print("=" * 70)
    print("t-SNE plots:  Show how the network INTERNALLY represents data")
    print("             - Axes are abstract (no physical meaning)")
    print("             - Useful for understanding learned features")
    print("             - NOT the actual flow domain!")
    print("")
    print("Physical plots: Show ACTUAL flow field with airfoil geometry")
    print("               - Axes are x/L and y/L (normalized coordinates)")
    print("               - NACA 0012 airfoil visible as black outline")
    print("               - Useful for identifying error locations")
    print("=" * 70 + "\n")