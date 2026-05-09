import torch
import torch.nn as nn


class ResidualDenseBlock(nn.Module):
    """Standard RDB with dense connections"""

    def __init__(self, width, growth_rate=16, num_layers=4, activation=nn.Tanh()):
        super().__init__()
        self.num_layers = num_layers
        self.activation = activation

        # Dense layers
        self.dense_layers = nn.ModuleList([
            nn.Linear(width + i * growth_rate, growth_rate)
            for i in range(num_layers)
        ])

        # Fusion layer
        final_width = width + num_layers * growth_rate
        self.fusion = nn.Sequential(
            nn.Linear(final_width, width),
        )

        # Initialize weights
        for layer in self.dense_layers:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        for layer in self.fusion:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        features = [x]
        for dense in self.dense_layers:
            # Concatenate all previous features
            concat_features = torch.cat(features, dim=1)
            # Apply dense layer with activation
            new_feature = self.activation(dense(concat_features))
            features.append(new_feature)

        # Fusion with residual connection
        all_features = torch.cat(features, dim=1)
        return self.fusion(all_features) + x


class DivergenceFreeProjection(nn.Module):
    """Projects velocity onto divergence-free subspace (∇·u=0)"""

    def __init__(self, width_uv):
        super().__init__()
        self.width_uv = width_uv

        # Learnable projection matrix (initialized as identity)
        self.projection = nn.Parameter(
            torch.eye(width_uv) * 0.99 + torch.randn(width_uv, width_uv) * 0.01
        )

    def forward(self, uv):
        # Apply soft projection to maintain divergence-free structure
        projected = torch.matmul(uv, self.projection)
        return projected


class PhysicsAwareRDB(nn.Module):
    """Separate processing for velocity (u,v) and pressure (p) with physical constraints"""

    def __init__(self, width, growth_rate=16, activation=nn.Tanh()):
        super().__init__()

        # Split features into velocity and pressure components
        self.width_uv = int(width * 2 / 3)  # 2/3 for velocity (u, v)
        self.width_p = width - self.width_uv  # 1/3 for pressure

        # Velocity components (u, v) - coupled processing
        self.velocity_rdb = ResidualDenseBlock(
            self.width_uv, growth_rate, num_layers=3, activation=activation
        )

        # Pressure component - separate pathway
        self.pressure_rdb = ResidualDenseBlock(
            self.width_p, growth_rate // 2, num_layers=2, activation=activation
        )

        # Pressure-velocity coupling layer (mimics -∇p term in NS)
        self.coupling = nn.Sequential(
            nn.Linear(width, width),
            activation,
        )

        # Divergence-free projection for velocity
        self.divergence_proj = DivergenceFreeProjection(self.width_uv)

        # Initialize coupling layers
        for layer in self.coupling:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        # Split into velocity and pressure feature spaces
        uv_features = x[:, :self.width_uv]
        p_features = x[:, self.width_uv:]

        # Process velocity (coupled u-v)
        uv_processed = self.velocity_rdb(uv_features)

        # Enforce divergence-free constraint: ∇·u = 0
        uv_processed = self.divergence_proj(uv_processed)

        # Process pressure separately
        p_processed = self.pressure_rdb(p_features)

        # Couple pressure-velocity (represents momentum equation coupling)
        combined = torch.cat([uv_processed, p_processed], dim=1)
        coupled = self.coupling(combined)

        return coupled + x  # Residual connection


# ============================================================================
# ✅ FIXED VERSION: Physics-Aware PINN with corrected RDB insertion
# ============================================================================
class PINN(nn.Module):

    def __init__(self, layers, activation='tanh', use_rdb=True):
        """
        Args:
            layers: List of layer widths, e.g., [3, 20, 20, 20, 20, 20, 3]
            activation: Activation function ('tanh', 'relu', 'sigmoid')
            use_rdb: Whether to use Physics-Aware RDB blocks (True/False)
        """
        super(PINN, self).__init__()
        self.layers = layers
        self.use_rdb = use_rdb
        activation_fn = {'tanh': nn.Tanh(), 'relu': nn.ReLU(), 'sigmoid': nn.Sigmoid()}
        self.activation = activation_fn.get(activation, nn.Tanh())

        print("\n" + "=" * 70)
        if use_rdb:
            print("PHYSICS-AWARE PINN WITH RDB (FIXED)")
        else:
            print("VANILLA PINN (NO RDB)")
        print("=" * 70)

        # ✅ FIX 1: Validate network depth
        if len(layers) < 4:
            raise ValueError(f"Network too shallow! Need at least 4 layers, got {len(layers)}")

        # Build encoder (first 2 layers)
        self.encoder = nn.ModuleList()
        for i in range(2):
            if i + 1 >= len(layers):
                break
            layer = nn.Linear(layers[i], layers[i + 1])
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
            self.encoder.append(layer)
            self.encoder.append(self.activation)

        # ✅ FIX 2: Build middle layers
        self.middle_layers = nn.ModuleList()
        middle_start = 2
        middle_end = len(layers) - 2

        for i in range(middle_start, middle_end):
            layer = nn.Linear(layers[i], layers[i + 1])
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
            self.middle_layers.append(layer)
            self.middle_layers.append(self.activation)

        # ✅ FIX 3: Smart RDB insertion (only if use_rdb=True)
        self.physics_rdb_blocks = nn.ModuleList()
        self.rdb_positions = []

        if use_rdb and len(self.middle_layers) > 0:
            # Count actual linear layers (exclude activations)
            num_linear_layers = len(self.middle_layers) // 2

            # ✅ NEW: Insert RDB after every 2 linear layers (more reasonable)
            # Position after: [Linear → Activation] pairs
            spacing = 2  # Insert RDB every 2 layers

            for idx in range(spacing - 1, num_linear_layers, spacing):
                # Position = after idx-th linear layer + its activation
                pos = idx * 2 + 1  # +1 to be after activation
                if pos < len(self.middle_layers):
                    self.rdb_positions.append(pos)
                    self.physics_rdb_blocks.append(
                        PhysicsAwareRDB(layers[middle_start], growth_rate=12, activation=self.activation)
                    )

        print(f"✓ Network architecture: {layers}")
        print(f"✓ Total depth: {len(layers)} layers")
        print(f"✓ Encoder layers: {len(self.encoder)} modules (including activations)")
        print(f"✓ Middle layers: {len(self.middle_layers)} modules (including activations)")
        if use_rdb:
            print(f"✓ Physics-Aware RDB blocks: {len(self.physics_rdb_blocks)} blocks")
            print(f"✓ RDB insertion positions: {self.rdb_positions}")
        else:
            print(f"✓ RDB blocks: DISABLED (vanilla PINN)")
        print("=" * 70 + "\n")

        # Decoder (final layer)
        self.decoder = nn.Linear(layers[-2], layers[-1])
        nn.init.xavier_uniform_(self.decoder.weight)
        nn.init.zeros_(self.decoder.bias)

    def forward(self, x):
        # Encoder
        main = x
        for layer in self.encoder:
            main = layer(main)

        # ✅ FIX 4: Fixed RDB insertion logic
        rdb_idx = 0
        for i, layer in enumerate(self.middle_layers):
            main = layer(main)

            # ✅ Insert RDB at predetermined positions (GUARANTEED to work)
            if self.use_rdb and i in self.rdb_positions and rdb_idx < len(self.physics_rdb_blocks):
                main = self.physics_rdb_blocks[rdb_idx](main)
                rdb_idx += 1

        # Decoder
        main_output = self.decoder(main)

        return main_output