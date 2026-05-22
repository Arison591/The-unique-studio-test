"""ResNet-152 implementation for the test4 assignment.

This file includes:
1. BottleneckBranch: the bottleneck main branch.
2. ResidualBottleneck: the full residual bottleneck block.
3. ResNet152: the full network with stage layout [3, 8, 36, 3].

Running this file directly will print the output shapes requested by the task.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class BottleneckBranch(nn.Module):
    """Main branch of the ResNet bottleneck block."""

    expansion = 4

    def __init__(self, in_channels: int, mid_channels: int, stride: int = 1) -> None:
        super().__init__()
        out_channels = mid_channels * self.expansion

        self.conv1 = nn.Conv2d(
            in_channels, mid_channels, kernel_size=1, stride=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.conv2 = nn.Conv2d(
            mid_channels,
            mid_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(mid_channels)
        self.conv3 = nn.Conv2d(
            mid_channels, out_channels, kernel_size=1, stride=1, bias=False
        )
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)
        return out


class ResidualBottleneck(nn.Module):
    """Complete bottleneck residual block."""

    expansion = 4

    def __init__(self, in_channels: int, mid_channels: int, stride: int = 1) -> None:
        super().__init__()
        out_channels = mid_channels * self.expansion

        self.branch = BottleneckBranch(in_channels, mid_channels, stride)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.branch(x)
        out = out + self.shortcut(x)
        out = self.relu(out)
        return out


class ResNet152(nn.Module):
    """ResNet-152 for ImageNet-style classification."""

    def __init__(self, num_classes: int = 1000) -> None:
        super().__init__()
        self.in_channels = 64

        self.conv1 = nn.Conv2d(
            3, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(mid_channels=64, blocks=3, stride=1)
        self.layer2 = self._make_layer(mid_channels=128, blocks=8, stride=2)
        self.layer3 = self._make_layer(mid_channels=256, blocks=36, stride=2)
        self.layer4 = self._make_layer(mid_channels=512, blocks=3, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * ResidualBottleneck.expansion, num_classes)

        self._initialize_weights()

    def _make_layer(
        self, mid_channels: int, blocks: int, stride: int
    ) -> nn.Sequential:
        layers: list[nn.Module] = []
        layers.append(ResidualBottleneck(self.in_channels, mid_channels, stride))
        self.in_channels = mid_channels * ResidualBottleneck.expansion

        for _ in range(1, blocks):
            layers.append(ResidualBottleneck(self.in_channels, mid_channels, stride=1))

        return nn.Sequential(*layers)

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def run_shape_checks() -> None:
    """Run the three shape checks from the assignment."""
    with torch.no_grad():
        x_a = torch.randn(2, 64, 56, 56)
        branch = BottleneckBranch(64, 64, stride=1)
        y_a = branch(x_a)
        print("Part a:", y_a.shape)

        x_b = torch.randn(2, 256, 56, 56)
        block = ResidualBottleneck(256, 128, stride=2)
        y_b = block(x_b)
        print("Part b:", y_b.shape)

        x_c = torch.randn(2, 3, 224, 224)
        model = ResNet152(num_classes=1000)
        model.eval()
        y_c = model(x_c)
        print("Part c:", y_c.shape)


if __name__ == "__main__":
    run_shape_checks()
