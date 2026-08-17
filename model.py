import torch
import torch.nn as nn


class ResidualDenseBlock(nn.Module):
    """Standard RDB with dense connections"""

    def __init__(self, width, growth_rate=16, num_layers=4, activation=nn.Tanh()):
        super().__init__()
        self.num_layers = num_layers
        self.activation = activation

        self.dense_layers = nn.ModuleList([
            nn.Linear(width + i * growth_rate, growth_rate)
            for i in range(num_layers)
        ])

        final_width = width + num_layers * growth_rate
        self.fusion = nn.Sequential(
            nn.Linear(final_width, width),
        )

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
            concat_features = torch.cat(features, dim=1)
            new_feature = self.activation(dense(concat_features))
            features.append(new_feature)

        all_features = torch.cat(features, dim=1)
        return self.fusion(all_features) + x


class DivergenceFreeProjection(nn.Module):
    """Projects velocity-feature space with a learnable linear projection"""

    def __init__(self, width_uv):
        super().__init__()
        self.width_uv = width_uv
        self.projection = nn.Parameter(
            torch.eye(width_uv) * 0.99 + torch.randn(width_uv, width_uv) * 0.01
        )

    def forward(self, uv):
        return torch.matmul(uv, self.projection)


class PhysicsAwareRDB(nn.Module):
    """Separate processing for velocity-like and pressure-like latent features"""

    def __init__(self, width, growth_rate=16, activation=nn.Tanh()):
        super().__init__()
        self.width_uv = int(width * 2 / 3)
        self.width_p = width - self.width_uv

        self.velocity_rdb = ResidualDenseBlock(
            self.width_uv, growth_rate, num_layers=3, activation=activation
        )
        self.pressure_rdb = ResidualDenseBlock(
            self.width_p, max(growth_rate // 2, 1), num_layers=2, activation=activation
        )

        self.coupling = nn.Sequential(
            nn.Linear(width, width),
            activation,
        )

        self.divergence_proj = DivergenceFreeProjection(self.width_uv)

        for layer in self.coupling:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        uv_features = x[:, :self.width_uv]
        p_features = x[:, self.width_uv:]

        uv_processed = self.velocity_rdb(uv_features)
        uv_processed = self.divergence_proj(uv_processed)
        p_processed = self.pressure_rdb(p_features)

        combined = torch.cat([uv_processed, p_processed], dim=1)
        coupled = self.coupling(combined)
        return coupled + x


class PINN(nn.Module):

    def __init__(self, layers, activation='tanh', use_rdb=True):
        """
        Args:
            layers: Network widths, e.g., [3, 80, ..., 3].
                    For unsteady flow the 3 inputs are (x, y, t).
            activation: Activation function ('tanh', 'relu', 'sigmoid')
            use_rdb: Whether to use Physics-Aware RDB blocks
        """
        super(PINN, self).__init__()
        self.layers = layers
        self.use_rdb = use_rdb
        activation_fn = {'tanh': nn.Tanh(), 'relu': nn.ReLU(), 'sigmoid': nn.Sigmoid()}
        self.activation = activation_fn.get(activation, nn.Tanh())

        if len(layers) < 4:
            raise ValueError(f"Network too shallow! Need at least 4 layers, got {len(layers)}")

        self.encoder = nn.ModuleList()
        for i in range(2):
            if i + 1 >= len(layers):
                break
            layer = nn.Linear(layers[i], layers[i + 1])
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
            self.encoder.append(layer)
            self.encoder.append(self.activation)

        self.middle_layers = nn.ModuleList()
        middle_start = 2
        middle_end = len(layers) - 2

        for i in range(middle_start, middle_end):
            layer = nn.Linear(layers[i], layers[i + 1])
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
            self.middle_layers.append(layer)
            self.middle_layers.append(self.activation)

        self.physics_rdb_blocks = nn.ModuleList()
        self.rdb_positions = []

        if use_rdb and len(self.middle_layers) > 0:
            num_linear_layers = len(self.middle_layers) // 2
            spacing = 2
            for idx in range(spacing - 1, num_linear_layers, spacing):
                pos = idx * 2 + 1
                if pos < len(self.middle_layers):
                    self.rdb_positions.append(pos)
                    self.physics_rdb_blocks.append(
                        PhysicsAwareRDB(layers[middle_start], growth_rate=12, activation=self.activation)
                    )

        self.decoder = nn.Linear(layers[-2], layers[-1])
        nn.init.xavier_uniform_(self.decoder.weight)
        nn.init.zeros_(self.decoder.bias)

    def forward(self, x):
        main = x
        for layer in self.encoder:
            main = layer(main)

        rdb_idx = 0
        for i, layer in enumerate(self.middle_layers):
            main = layer(main)
            if self.use_rdb and i in self.rdb_positions and rdb_idx < len(self.physics_rdb_blocks):
                main = self.physics_rdb_blocks[rdb_idx](main)
                rdb_idx += 1

        return self.decoder(main)
