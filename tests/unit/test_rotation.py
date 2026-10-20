import pytest
import torch

from ssal.training import rotate_all_quarter_turns


def test_rotate_all_quarter_turns_has_expected_orientations() -> None:
    images = torch.tensor([[[[1, 2], [3, 4]]]])

    rotated_images, rotation_targets = rotate_all_quarter_turns(images)

    expected_images = torch.tensor(
        [
            [[[1, 2], [3, 4]]],
            [[[2, 4], [1, 3]]],
            [[[4, 3], [2, 1]]],
            [[[3, 1], [4, 2]]],
        ]
    )
    assert torch.equal(rotated_images, expected_images)
    assert torch.equal(rotation_targets, torch.tensor([0, 1, 2, 3]))


def test_rotate_all_quarter_turns_preserves_source_image_grouping() -> None:
    images = torch.tensor(
        [
            [[[1, 2], [3, 4]]],
            [[[10, 20], [30, 40]]],
        ]
    )

    rotated_images, rotation_targets = rotate_all_quarter_turns(images)

    assert rotated_images.shape == (8, 1, 2, 2)
    assert rotation_targets.shape == (8,)
    assert rotation_targets.dtype == torch.long
    assert torch.equal(rotation_targets, torch.tensor([0, 1, 2, 3, 0, 1, 2, 3]))
    assert torch.equal(rotated_images[0], images[0])
    assert torch.equal(rotated_images[3], torch.rot90(images[0], k=3, dims=(-2, -1)))
    assert torch.equal(rotated_images[4], images[1])
    assert torch.equal(rotated_images[7], torch.rot90(images[1], k=3, dims=(-2, -1)))


def test_rotate_all_quarter_turns_is_repeatable() -> None:
    images = torch.randn(3, 2, 4, 4)

    first_images, first_targets = rotate_all_quarter_turns(images)
    second_images, second_targets = rotate_all_quarter_turns(images)

    assert torch.equal(first_images, second_images)
    assert torch.equal(first_targets, second_targets)


def test_rotate_all_quarter_turns_preserves_dtype_and_device() -> None:
    images = torch.ones(2, 3, 4, 4, dtype=torch.float64, device="cpu")

    rotated_images, rotation_targets = rotate_all_quarter_turns(images)

    assert rotated_images.dtype == images.dtype
    assert rotated_images.device == images.device
    assert rotation_targets.dtype == torch.long
    assert rotation_targets.device == images.device


@pytest.mark.parametrize(
    "images",
    [
        torch.zeros(3, 4, 4),
        torch.zeros(1, 3, 4, 4, 1),
    ],
)
def test_rotate_all_quarter_turns_rejects_invalid_dimensionality(images) -> None:
    with pytest.raises(ValueError, match=r"shape \[B, C, H, W\]"):
        rotate_all_quarter_turns(images)


def test_rotate_all_quarter_turns_rejects_empty_batch() -> None:
    with pytest.raises(ValueError, match="non-empty batch"):
        rotate_all_quarter_turns(torch.empty(0, 3, 4, 4))


def test_rotate_all_quarter_turns_rejects_non_square_images() -> None:
    with pytest.raises(ValueError, match="square spatial dimensions"):
        rotate_all_quarter_turns(torch.zeros(1, 3, 2, 3))
