import torch
import torch.nn as nn



class CreditScoringMLP(nn.Module):

    def __init__(self, n_features: int = 10, hidden_dims=(64, 32), dropout: float = 0.3):
        super().__init__() 

        layers = []
        prev_dim = n_features
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)  