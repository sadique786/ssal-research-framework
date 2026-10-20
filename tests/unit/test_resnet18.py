import pytest
import torch
from torch import nn
from torch.nn import functional as F

from ssal.models import ResNet18Classifier


def test_resnet18_output_shape() -> None:
    model = ResNet18Classifier(
        num_classes=10,
        pretrained=False,
    )

    inputs = torch.randn(4, 3, 32, 32)

    outputs = model(inputs)

    assert list(outputs.shape) == [4, 10]
    assert model.rotation_head is None


def test_resnet18_feature_shape() -> None:
    model = ResNet18Classifier(
        num_classes=10,
        pretrained=False,
    )

    inputs = torch.randn(4, 3, 32, 32)

    features = model.extract_features(inputs)

    assert features.shape[0] == 4
    assert features.shape[1] == 512


def test_resnet18_invalid_num_classes() -> None:
    with pytest.raises(ValueError):
        ResNet18Classifier(num_classes=0)


def test_resnet18_rotation_head_returns_expected_shapes() -> None:
    model = ResNet18Classifier(
        num_classes=10,
        pretrained=False,
        enable_rotation_head=True,
    )
    inputs = torch.randn(2, 3, 32, 32)

    classification_logits = model(inputs)
    rotation_logits = model.forward_rotation(inputs)

    assert classification_logits.shape == (2, 10)
    assert rotation_logits.shape == (2, 4)


def test_resnet18_rotation_head_reuses_feature_extractor() -> None:
    model = ResNet18Classifier(
        num_classes=10,
        pretrained=False,
        enable_rotation_head=True,
    )
    inputs = torch.randn(2, 3, 32, 32)

    assert isinstance(model.rotation_head, nn.Linear)
    assert model.rotation_head.in_features == model.model.fc.in_features
    assert (
        sum(1 for module in model.modules() if module.__class__.__name__ == "ResNet")
        == 1
    )

    model.eval()
    with torch.no_grad():
        features = model.extract_features(inputs)
        expected_classification = model.model.fc(features)
        expected_rotation = model.rotation_head(features)

        assert torch.allclose(model(inputs), expected_classification)
        assert torch.allclose(model.forward_rotation(inputs), expected_rotation)


def test_resnet18_rotation_head_combined_loss_updates_shared_backbone() -> None:
    model = ResNet18Classifier(
        num_classes=3,
        pretrained=False,
        enable_rotation_head=True,
    )
    classification_images = torch.randn(2, 3, 32, 32)
    rotation_images = torch.randn(2, 3, 32, 32)
    classification_targets = torch.tensor([0, 2])
    rotation_targets = torch.tensor([1, 3])

    loss = F.cross_entropy(
        model(classification_images), classification_targets
    ) + F.cross_entropy(model.forward_rotation(rotation_images), rotation_targets)
    loss.backward()

    assert model.model.conv1.weight.grad is not None
    assert torch.count_nonzero(model.model.conv1.weight.grad) > 0
    assert model.model.fc.weight.grad is not None
    assert torch.count_nonzero(model.model.fc.weight.grad) > 0
    assert model.rotation_head is not None
    assert model.rotation_head.weight.grad is not None
    assert torch.count_nonzero(model.rotation_head.weight.grad) > 0


def test_resnet18_rotation_prediction_requires_enabled_head() -> None:
    model = ResNet18Classifier(num_classes=10, pretrained=False)

    with pytest.raises(RuntimeError, match="Rotation head is disabled"):
        model.forward_rotation(torch.randn(1, 3, 32, 32))
