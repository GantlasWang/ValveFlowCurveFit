import torch.nn as nn


class MonotonicNetwork(nn.Module):
    """单调递增的神经网络"""

    def __init__(self, hidden_layers, dropout_rate):
        super(MonotonicNetwork, self).__init__()

        layers = []
        input_size = 1
        for hidden_size in hidden_layers:
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            input_size = hidden_size
        layers.append(nn.Linear(input_size, 1))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)