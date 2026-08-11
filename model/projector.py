import torch.nn as nn


class MLPProjector(nn.Module):

    def __init__(self, input_dim, output_dim, hidden_dims):
        super().__init__()
        if not hidden_dims:
            raise ValueError("hidden_dims must contain at least one hidden-layer size.")
        if any(int(dim) <= 0 for dim in hidden_dims):
            raise ValueError("All hidden-layer sizes must be positive integers.")

        layers = []
        prev_dim = int(input_dim)
        for hidden_dim in hidden_dims:
            hidden_dim = int(hidden_dim)
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, int(output_dim)))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)
