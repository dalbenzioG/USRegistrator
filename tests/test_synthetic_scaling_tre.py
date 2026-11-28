"""Regression tests for normalized DDF scaling and fixed-grid TRE sampling."""

import pytest
import torch

from datasets.deepreg_synthetic import (
    DeepRegLikeDVFSyntheticGenerator,
    normalized_xyz_to_monai_ddf,
)
from metrics.tre import mean_tre


def test_normalized_displacement_has_full_voxel_scale_and_zyx_order():
    image_size = (5, 7, 9)
    normalized_xyz = torch.tensor([0.5, -0.5, 0.5])
    field = normalized_xyz.view(1, 1, 1, 1, 3).expand(1, *image_size, 3)

    actual = normalized_xyz_to_monai_ddf(field, image_size)

    # (D-1)/2, (H-1)/2, (W-1)/2 convert normalized displacement to voxels.
    expected = torch.tensor([1.0, -1.5, 2.0])[:, None, None, None]
    torch.testing.assert_close(actual, expected.expand(3, *image_size))


@pytest.mark.parametrize(
    "landmark_offset,expected_tre",
    [((0.0, 0.0, 0.0), 0.0), ((0.3, 0.4, 0.0), 0.5)],
    ids=["exact-correspondence", "known-half-voxel-error"],
)
def test_tre_samples_spatially_varying_ddf_at_fixed_subvoxel_landmarks(
    landmark_offset, expected_tre
):
    z, y, x = torch.meshgrid(
        torch.arange(5, dtype=torch.float32),
        torch.arange(7, dtype=torch.float32),
        torch.arange(9, dtype=torch.float32),
        indexing="ij",
    )
    ddf = torch.stack([z / 8, y / 16, -x / 8])[None]
    fixed = torch.tensor([[[1.25, 2.5, 3.75], [2.5, 4.25, 5.5]]])
    # Analytic fixed + DDF(fixed), not computed through the sampler under test.
    moving = torch.tensor(
        [[[1.40625, 2.65625, 3.28125], [2.8125, 4.515625, 4.8125]]]
    )
    moving = moving + torch.tensor(landmark_offset)

    assert mean_tre(ddf, moving, fixed) == pytest.approx(expected_tre, abs=1e-6)


def test_synthetic_generator_dvf_matches_approximate_landmarks():
    image_size = (32, 32, 32)
    rng_devices = (
        list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    )
    with torch.random.fork_rng(devices=rng_devices):
        torch.manual_seed(2026)
        generator = DeepRegLikeDVFSyntheticGenerator(
            num_samples=1,
            image_size=image_size,
            max_disp=0.1,
            cp_spacing=8,
            noise_std=0.03,
            smooth=True,
            seed=17,
        )
        sample = generator.get_sample()

    fixed_points = sample["fixed_points"].unsqueeze(0)
    moving_points = sample["moving_points"].unsqueeze(0)
    sample_dvf = sample["dvf"].unsqueeze(0)
    zero_dvf = torch.zeros_like(sample_dvf)

    assert torch.equal(fixed_points, fixed_points.round())

    # TRE samples the DDF at fixed points, so keep those points off the boundary.
    lower_bound = torch.ones(3)
    upper_bound = torch.tensor(image_size, dtype=torch.float32) - 2
    fixed_interior = (
        (fixed_points[0] >= lower_bound) & (fixed_points[0] <= upper_bound)
    ).all(-1)
    assert torch.any(fixed_interior)
    fixed_points = fixed_points[:, fixed_interior]
    moving_points = moving_points[:, fixed_interior]

    landmark_motion = torch.linalg.vector_norm(moving_points - fixed_points, dim=-1)
    assert torch.any(landmark_motion > 0)

    sample_dvf_tre = mean_tre(sample_dvf, moving_points, fixed_points)
    zero_field_tre = mean_tre(zero_dvf, moving_points, fixed_points)

    # The generator's first-order inverse is not exact for spatially varying fields.
    # At integer fixed voxels, both paths sample the same field values.
    assert sample_dvf_tre == pytest.approx(0.0, abs=1e-5)
    assert zero_field_tre > sample_dvf_tre
