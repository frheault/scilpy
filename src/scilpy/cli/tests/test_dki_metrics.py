#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import tempfile

from scilpy import SCILPY_HOME
from scilpy.io.fetcher import fetch_data, get_testing_files_dict

# If they already exist, this only takes 5 seconds (check md5sum)
fetch_data(get_testing_files_dict(), keys=['processing.zip'])
tmp_dir = tempfile.TemporaryDirectory()


def test_help_option(script_runner):
    ret = script_runner.run(['scil_dki_metrics', '--help'])
    assert ret.success


def test_execution_processing(script_runner, monkeypatch):
    monkeypatch.chdir(os.path.expanduser(tmp_dir.name))
    in_dwi = os.path.join(SCILPY_HOME, 'processing',
                          'dwi.nii.gz')
    in_bval = os.path.join(SCILPY_HOME, 'processing',
                           'dwi.bval')
    in_bvec = os.path.join(SCILPY_HOME, 'processing',
                           'dwi.bvec')
    in_mask = os.path.join(SCILPY_HOME, 'processing',
                           'small_roi_gm_mask.nii.gz')
    ret = script_runner.run(['scil_dki_metrics', in_dwi,
                             in_bval, in_bvec, '--not_all',
                             '--dki_fa', 'dki_fa.nii.gz',
                             '--dki_md', 'dki_md.nii.gz',
                             '--dki_rd', 'dki_rd.nii.gz',
                             '--dki_ad', 'dki_ad.nii.gz',
                             '--dki_residual', 'dki_res.nii.gz',
                             '--mask', in_mask])
    assert ret.success


def test_dki_metrics_non_ras_alignment(script_runner, tmp_path):
    """Non-RAS (LAS) input must produce outputs aligned with RAS in world space."""
    import nibabel as nib
    import numpy as np
    from scilpy.io.stateful_image import StatefulImage

    in_dwi = os.path.join(SCILPY_HOME, 'processing', 'dwi.nii.gz')
    in_bval = os.path.join(SCILPY_HOME, 'processing', 'dwi.bval')
    in_bvec = os.path.join(SCILPY_HOME, 'processing', 'dwi.bvec')
    in_mask = os.path.join(SCILPY_HOME, 'processing', 'small_roi_gm_mask.nii.gz')

    # Reorient DWI + bvecs and mask to LAS
    dwi_simg = StatefulImage.load(in_dwi)
    dwi_simg.load_gradients(in_bval, in_bvec)
    dwi_simg.reorient(('L', 'A', 'S'))
    dwi_simg._original_axcodes = ('L', 'A', 'S')
    dwi_simg._original_affine = dwi_simg.affine.copy()
    las_dwi = str(tmp_path / 'dwi_las.nii.gz')
    las_bval = str(tmp_path / 'dwi_las.bval')
    las_bvec = str(tmp_path / 'dwi_las.bvec')
    dwi_simg.save(las_dwi)
    dwi_simg.save_gradients(las_bval, las_bvec)

    mask_simg = StatefulImage.load(in_mask)
    mask_simg.reorient(('L', 'A', 'S'))
    mask_simg._original_axcodes = ('L', 'A', 'S')
    mask_simg._original_affine = mask_simg.affine.copy()
    las_mask = str(tmp_path / 'mask_las.nii.gz')
    mask_simg.save(las_mask)

    fa_ras = str(tmp_path / 'fa_ras.nii.gz')
    fa_las = str(tmp_path / 'fa_las.nii.gz')
    assert script_runner.run([
        'scil_dki_metrics', in_dwi, in_bval, in_bvec, '--not_all',
        '--dki_fa', fa_ras, '--mask', in_mask]).success
    assert script_runner.run([
        'scil_dki_metrics', las_dwi, las_bval, las_bvec, '--not_all',
        '--dki_fa', fa_las, '--mask', las_mask]).success

    simg_ras = StatefulImage.load(fa_ras)
    simg_las = StatefulImage.load(fa_las)
    np.testing.assert_allclose(simg_ras.affine, simg_las.affine, atol=1e-5)
    np.testing.assert_allclose(
        simg_ras.get_fdata(), simg_las.get_fdata(), atol=1e-4)
