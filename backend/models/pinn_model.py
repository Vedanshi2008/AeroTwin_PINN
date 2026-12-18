import torch
import torch.nn as nn

class ThermalPINN(nn.Module):
    def __init__(self, layers=(4, 64, 64, 64, 1)):
        super().__init__()
        self.activation = nn.Tanh()
        self.linears = nn.ModuleList(
            [nn.Linear(layers[i], layers[i + 1]) for i in range(len(layers) - 1)]
        )
        for linear in self.linears:
            nn.init.xavier_uniform_(linear.weight)
            nn.init.zeros_(linear.bias)

    def forward(self, x, y=None, z=None, t=None):
        coordinates = (y, z, t)
        if all(coordinate is None for coordinate in coordinates):
            if x.ndim == 0 or x.shape[-1] != 4:
                raise ValueError("Combined input must have four columns: (x, y, z, t)")
        elif any(coordinate is None for coordinate in coordinates):
            raise ValueError("Pass either combined coordinates or all of x, y, z, and t")
        else:
            x, y, z, t = (coordinate.reshape(-1, 1) for coordinate in (x, y, z, t))
            x = torch.cat((x, y, z, t), dim=1)

        for i in range(len(self.linears) - 1):
            x = self.activation(self.linears[i](x))
        return self.linears[-1](x)