#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import tempfile

import nibabel as nib
import numpy as np

from scilpy import SCILPY_HOME
from scilpy.io.fetcher import fetch_data, get_testing_files_dict

# If they already exist, this only takes 5 seconds (check md5sum)
fetch_data(get_testing_files_dict(), keys=['others.zip'])
tmp_dir = tempfile.TemporaryDirectory()
in_img = os.path.join(SCILPY_HOME, 'others', 'fa.nii.gz')


def test_help_option(script_runner):
    ret = script_runner.run(['scil_volume_local_orientation', '--help'])
    assert ret.success


def test_structure_tensor(script_runner, monkeypatch):
    monkeypatch.chdir(os.path.expanduser(tmp_dir.name))

    out_direction = 'direction.nii.gz'
    out_probability = 'probability.nii.gz'
    ret = script_runner.run([
        'scil_volume_local_orientation',
        in_img, out_direction, out_probability,
        '--method', 'structure_tensor', '--sigma', '1.0'])

    assert ret.success

    in_data = nib.load(in_img)
    direction = nib.load(out_direction)
    probability = nib.load(out_probability)

    assert direction.shape == in_data.shape + (3,)
    assert probability.shape == in_data.shape
    assert np.allclose(direction.affine, in_data.affine)
    assert np.allclose(probability.affine, in_data.affine)
    assert np.isfinite(direction.get_fdata()).all()
    assert np.isfinite(probability.get_fdata()).all()


def test_structure_tensor_multiscale(script_runner, monkeypatch):
    monkeypatch.chdir(os.path.expanduser(tmp_dir.name))
 
    out_direction = 'direction.nii.gz'
    out_probability = 'probability.nii.gz'
    ret = script_runner.run([
        'scil_volume_local_orientation',
        in_img, out_direction, out_probability,
        '--method', 'structure_tensor', '--sigma', '1.0', '2.0'])

    assert not ret.success


def test_frangi(script_runner, monkeypatch):
    monkeypatch.chdir(os.path.expanduser(tmp_dir.name))

    out_direction = 'direction_frangi_2.nii.gz'
    out_probability = 'probability_frangi_2.nii.gz'
    ret = script_runner.run([
        'scil_volume_local_orientation',
        in_img, out_direction, out_probability,
        '--sigma', '1.0', '2.0'])

    assert ret.success

    in_data = nib.load(in_img)
    direction = nib.load(out_direction)
    probability = nib.load(out_probability)

    assert direction.shape == in_data.shape + (3,)
    assert probability.shape == in_data.shape
    assert np.allclose(direction.affine, in_data.affine)
    assert np.allclose(probability.affine, in_data.affine)
    assert np.isfinite(direction.get_fdata()).all()
    assert np.isfinite(probability.get_fdata()).all()


def test_parser_error_4d_input(script_runner, monkeypatch):
    monkeypatch.chdir(os.path.expanduser(tmp_dir.name))
    in_image_4d = 'image_4d.nii.gz'

    in_image = nib.load(in_img)
    nib.save(nib.Nifti1Image(in_image.get_fdata()[..., None], in_image.affine), in_image_4d)

    out_direction = 'direction_frangi_3.nii.gz'
    out_probability = 'probability_frangi_3.nii.gz'
    ret = script_runner.run([
        'scil_volume_local_orientation',
        in_image_4d, out_direction, out_probability,
        '--sigma', '1.0', '2.0'])

    # should raise a parser.error
    assert not ret.success


def test_oblique_world_direction(script_runner, tmp_path):
    """Output direction must be in world space on oblique affines."""
    data = np.zeros((15, 15, 15), dtype=np.float32)
    data[:, 7, 7] = 1.0  # tube along voxel axis 0
    theta = np.deg2rad(45)
    affine = np.array([
        [np.cos(theta), -np.sin(theta), 0.0, 0.0],
        [np.sin(theta),  np.cos(theta), 0.0, 0.0],
        [0.0,            0.0,           1.0, 0.0],
        [0.0,            0.0,           0.0, 1.0],
    ])
    in_path = str(tmp_path / 'oblique_tube.nii.gz')
    out_dir = str(tmp_path / 'dir.nii.gz')
    out_prob = str(tmp_path / 'prob.nii.gz')
    nib.save(nib.Nifti1Image(data, affine), in_path)

    ret = script_runner.run([
        'scil_volume_local_orientation', in_path, out_dir, out_prob,
        '--method', 'structure_tensor', '--sigma', '1.0'])
    assert ret.success

    v = nib.load(out_dir).get_fdata()[7, 7, 7]
    expected = np.array([np.cos(theta), np.sin(theta), 0.0])
    assert abs(np.dot(v / np.linalg.norm(v), expected)) > 0.99
