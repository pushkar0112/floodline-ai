
import torch
import torch.nn as nn


class FloodCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv2d(10, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(32, 1, kernel_size=1),
            nn.ReLU()
        )

        nn.init.constant_(self.network[-2].bias, 0.1)

    def forward(self, x):
        return self.network(x)


if __name__ == "__main__":

    model = FloodCNN()

    dummy_input = torch.randn(1, 10, 15, 15)

    output = model(dummy_input)

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("FLOODLINE AI CNN")
    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)
    print("Trainable parameters:", parameters)

    assert output.shape == (1, 1, 15, 15)

    print("MODEL CHECK: PASSED")
