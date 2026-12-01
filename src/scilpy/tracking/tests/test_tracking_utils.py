import numpy as np
import nibabel as nib
import pytest

from dipy.io.streamline import load_tractogram

from scilpy.tracking.utils import save_tractogram as scil_save_tractogram


def create_fake_header(affine, shape=(10, 10, 10)):
    data = np.zeros(shape)
    img = nib.Nifti1Image(data, affine)
    return img


@pytest.mark.parametrize("affine_type",
                         ["iso_1mm", "iso_2mm", "aniso", "complex"])
@pytest.mark.parametrize("ext", [".trk", ".tck"])
def test_scil_save_tractogram_alignment(tmp_path, affine_type, ext):
    if affine_type == "iso_1mm":
        affine = np.diag([1, 1, 1, 1])
    elif affine_type == "iso_2mm":
        affine = np.diag([2, 2, 2, 1])
    elif affine_type == "aniso":
        affine = np.diag([1, 1, 2, 1])
    elif affine_type == "complex":
        # Rotation 30 deg around Z, scaling, translation
        theta = np.radians(30)
        c, s = np.cos(theta), np.sin(theta)
        R = np.array([
            [c, -s, 0],
            [s, c, 0],
            [0, 0, 1]
        ])
        S = np.diag([1.1, 0.9, 1.2])
        T = np.array([10, -20, 30])
        affine = np.eye(4)
        affine[:3, :3] = R @ S
        affine[:3, 3] = T

    img = create_fake_header(affine)
    img_path = str(tmp_path / "ref.nii.gz")
    nib.save(img, img_path)

    # Create streamlines in VOXEL space, origin CENTER
    vox_streamlines = [np.array([
        [1, 1, 1],
        [2, 2, 2],
        [5, 5, 5]
    ], dtype=float)]

    # Generator for scil_save_tractogram
    # it yields (streamline, seed)
    stream_gen_list = [(s.copy(), s[0].copy()) for s in vox_streamlines]

    output_path = str(tmp_path / f"scil_tracto{ext}")
    tracts_format = nib.streamlines.detect_format(output_path)

    # scil_save_tractogram(streamlines_generator, tracts_format, ref_img, total_nb_seeds,
    # out_tractogram, min_length, max_length, compress, save_seeds, verbose)
    scil_save_tractogram(stream_gen_list, tracts_format, img, len(
        vox_streamlines), output_path, 0, 1000, None, False, False)

    # Reload and check
    sft_loaded = load_tractogram(output_path, img_path)
    sft_loaded.to_vox()
    loaded_vox = sft_loaded.streamlines

    assert len(loaded_vox) == len(vox_streamlines)
    for orig, loaded in zip(vox_streamlines, loaded_vox):
        assert np.allclose(orig, loaded, atol=1e-3)


def test_rasmm_origin_alignment():
    """DataVolume and SeedGenerator must treat NIfTI affine as center-origin."""
    from dipy.io.stateful_tractogram import Origin, Space
    from scilpy.image.volume_space_management import DataVolume
    from scilpy.tracking.seed import SeedGenerator

    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [10.0, 20.0, 30.0]
    data = np.zeros((5, 5, 5), dtype=np.float32)
    data[2, 3, 4] = 1.0

    # Voxel (2, 3, 4) center in RASMM is affine @ [2, 3, 4, 1] = [14, 26, 38]
    dv = DataVolume(data, [2.0, 2.0, 2.0], interpolation='nearest',
                    affine=affine)
    np.testing.assert_allclose(
        dv.vox_to_rasmm(2.0, 3.0, 4.0, Origin.NIFTI), [14.0, 26.0, 38.0])
    np.testing.assert_allclose(
        dv.rasmm_to_vox(14.0, 26.0, 38.0, Origin.NIFTI), [2.0, 3.0, 4.0])

    # Seeds in voxel (2, 3, 4) must lie within [13, 15] x [25, 27] x [37, 39]
    sg = SeedGenerator(data, [2.0, 2.0, 2.0], affine=affine,
                       space=Space.RASMM, origin=Origin.NIFTI)
    rng, idx = sg.init_generator(42, 0)
    pos = sg.get_next_pos(rng, idx, 0)
    assert 13.0 <= pos[0] <= 15.0
    assert 25.0 <= pos[1] <= 27.0
    assert 37.0 <= pos[2] <= 39.0
