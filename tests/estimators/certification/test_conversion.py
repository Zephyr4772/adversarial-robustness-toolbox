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
from copy import deepcopy

import numpy as np
import pytest

from tests.utils import ARTTestException


def _get_model(conv_bias=True, linear_bias=True, **kwargs):
    import torch

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(2, 4, 3, bias=conv_bias, **kwargs)
            self.relu = torch.nn.ReLU()
            self.linear = torch.nn.Linear(self.conv(torch.zeros(1, 2, 6, 6)).numel(), 3, bias=linear_bias)

        def forward(self, x):
            return self.linear(torch.flatten(self.relu(self.conv(x)), 1))

    torch.manual_seed(0)
    return Model()


def _get_classifier(classifier_name, model, optimizer=None):
    import torch

    from art.estimators import certification

    return getattr(certification, classifier_name)(
        model=model,
        loss=torch.nn.CrossEntropyLoss(),
        optimizer=optimizer,
        input_shape=(2, 6, 6),
        nb_classes=3,
        clip_values=(0, 1),
        device_type="cpu",
    )


@pytest.mark.only_with_platform("pytorch")
@pytest.mark.parametrize("classifier_name", ["PyTorchIBPClassifier", "PytorchDeepZ"])
@pytest.mark.parametrize("conv_bias, linear_bias", [(True, True), (False, True), (True, False), (False, False)])
def test_bias(art_warning, classifier_name, conv_bias, linear_bias):
    try:
        import torch

        model = _get_model(conv_bias, linear_bias)
        classifier = _get_classifier(classifier_name, model, torch.optim.Adam(model.parameters()))
        assert len(list(classifier.model.parameters())) == len(list(model.parameters()))

        rng = np.random.default_rng(0)
        x = rng.uniform(0.1, 0.9, size=(4, 2, 6, 6)).astype(np.float32)
        expected = model(torch.from_numpy(x)).detach().numpy()

        classifier.model.set_forward_mode("concrete")
        np.testing.assert_allclose(classifier.predict(x), expected, atol=1e-5)

        # The predictions of perturbed samples have to be within the bounds
        bound = 0.05
        classifier.model.set_forward_mode("abstract")
        if classifier_name == "PyTorchIBPClassifier":
            bounds = classifier.predict_intervals(x, bounds=bound)
            lower, upper = bounds[:, 0], bounds[:, 1]
        else:
            center, eps = classifier.predict_zonotopes(x, bound)
            center = np.array(center).reshape(4, 3)
            radius = np.array([np.sum(np.abs(eps_i), axis=0) for eps_i in eps])
            lower, upper = center - radius, center + radius

        for _ in range(20):
            x_perturbed = x + bound * rng.choice([-1, 1], size=x.shape).astype(np.float32)
            predictions = model(torch.from_numpy(x_perturbed)).detach().numpy()
            assert np.all(predictions >= lower - 1e-5)
            assert np.all(predictions <= upper + 1e-5)
    except ARTTestException as e:
        art_warning(e)


@pytest.mark.only_with_platform("pytorch")
@pytest.mark.parametrize("classifier_name", ["PyTorchIBPClassifier", "PytorchDeepZ"])
@pytest.mark.parametrize("optimizer_name, params", [("Adam", {"lr": 0.01}), ("SGD", {"lr": 0.01, "momentum": 0.9})])
def test_optimizer(art_warning, classifier_name, optimizer_name, params):
    """
    Training has to continue in the same way with the converted model and optimizer.
    """
    try:
        import torch

        def train(model, optimizer, nb_steps):
            for _ in range(nb_steps):
                optimizer.zero_grad()
                torch.nn.functional.cross_entropy(model(x), y).backward()
                optimizer.step()

        model = _get_model()
        x, y = torch.rand(8, 2, 6, 6), torch.arange(8) % 3
        groups = [{"params": model.conv.parameters()}, {"params": model.linear.parameters(), "lr": 0.001}]
        optimizer = getattr(torch.optim, optimizer_name)(groups, **params)
        train(model, optimizer, 3)

        # The converted model can share its weights with the original model
        model_expected = deepcopy(model)
        groups = [{"params": model_expected.conv.parameters()}, {"params": model_expected.linear.parameters()}]
        optimizer_expected = getattr(torch.optim, optimizer_name)(groups, **params)
        optimizer_expected.load_state_dict(optimizer.state_dict())

        classifier = _get_classifier(classifier_name, model, optimizer)
        classifier.model.set_forward_mode("concrete")
        for _ in range(3):
            train(classifier.model, classifier.optimizer, 1)
            if classifier_name == "PyTorchIBPClassifier":
                classifier.re_convert()
        train(model_expected, optimizer_expected, 3)

        torch.testing.assert_close(classifier.model(x), model_expected(x), atol=1e-5, rtol=0)
    except ARTTestException as e:
        art_warning(e)


@pytest.mark.only_with_platform("pytorch")
@pytest.mark.parametrize("classifier_name", ["PyTorchIBPClassifier", "PytorchDeepZ"])
@pytest.mark.parametrize("params", [{"groups": 2}, {"padding": 1, "padding_mode": "reflect"}])
def test_unsupported_convolution(art_warning, classifier_name, params):
    try:
        with pytest.raises(ValueError, match="Only Conv2d layers"):
            _get_classifier(classifier_name, _get_model(**params))
    except ARTTestException as e:
        art_warning(e)
