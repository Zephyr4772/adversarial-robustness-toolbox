# MIT License
#
# Copyright (C) The Adversarial Robustness Toolbox (ART) Authors 2022
#
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
# documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
# rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
# persons to whom the Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
# Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
# WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
# TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""
This module implements helper functions to convert PyTorch models to models with certified layers.
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)


def get_device(device_type: str) -> torch.device:
    """
    Return the device that :class:`.PyTorchClassifier` uses for `device_type`.

    :param device_type: Type of device on which the classifier is run, either `gpu` or `cpu`.
    :return: The device.
    """
    if device_type == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(f"cuda:{torch.cuda.current_device()}")


def check_convolution(module: torch.nn.Conv2d) -> None:
    """
    Raise an error if a convolutional layer has options that the certified layers do not support.

    :param module: The convolutional layer to convert.
    """
    if module.groups != 1 or module.padding_mode != "zeros":
        raise ValueError("Only Conv2d layers with `groups=1` and `padding_mode='zeros'` are supported.")


def convert_optimizer(
    optimizer: torch.optim.Optimizer, parameter_pairs: list[tuple[torch.Tensor, torch.Tensor]]
) -> torch.optim.Optimizer:
    """
    Create an optimizer for the converted parameters with the options and the state of the original optimizer.

    :param optimizer: The optimizer of the original model.
    :param parameter_pairs: Pairs of the parameters of the original model and the parameters they are converted to. The
                            shapes may differ, but not the order of the elements.
    :return: The optimizer of the converted model.
    """
    supported_classes = (torch.optim.Adam, torch.optim.SGD)
    optimizer_class = next((cls for cls in supported_classes if isinstance(optimizer, cls)), None)
    if optimizer_class is None:
        raise ValueError("Optimiser not supported for conversion")
    logger.info("Converting %s Optimiser", optimizer_class.__name__)

    param_groups = []
    for group in optimizer.param_groups:
        params = [new for original in group["params"] for old, new in parameter_pairs if old is original]
        if params:
            param_groups.append({**group, "params": params})
    converted_optimizer = optimizer_class(param_groups, lr=1e-4)

    for old, new in parameter_pairs:
        state = {}
        for key, value in optimizer.state.get(old, {}).items():
            if isinstance(value, torch.Tensor):
                value = value.detach().clone()
                if value.shape == old.shape:
                    value = value.reshape(new.shape).to(new.device)
            state[key] = value
        if state:
            converted_optimizer.state[new] = state

    return converted_optimizer
