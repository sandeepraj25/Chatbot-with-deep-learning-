"""
Neural Network Architecture for Chatbot_with_Pytorch
Author: Sandeep Raj
"""

import torch
import torch.nn as nn


class NeuralNet(nn.Module):
    """
    Feed-Forward Neural Network (Multi-Layer Perceptron) for Intent Classification.
    Features 2 hidden layers with ReLU activations and Dropout for regularization.
    """
    def __init__(self, input_size: int, hidden_size: int, num_classes: int, dropout_rate: float = 0.1):
        super(NeuralNet, self).__init__()
        self.l1 = nn.Linear(input_size, hidden_size)
        self.l2 = nn.Linear(hidden_size, hidden_size)
        self.l3 = nn.Linear(hidden_size, num_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.l1(x)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.l2(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.l3(out)
        # No activation and no softmax at the end (handled by nn.CrossEntropyLoss)
        return out