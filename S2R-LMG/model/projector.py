import torch
import torch.nn as nn


class MLPProjector(nn.Module):
   
    def __init__(self, input_dim, output_dim, hidden_dims=None):
        super(MLPProjector, self).__init__()
        if hidden_dims is None:
            hidden_dims = [output_dim * 2]  # Default: one hidden layer

        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, output_dim))

        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        
        return self.mlp(x)
