#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import tempfile

import numpy as np

from scilpy import SCILPY_HOME
from scilpy.io.fetcher import fetch_data, get_testing_files_dict
from scilpy.io.stateful_image import StatefulImage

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


def test_non_ras_dki_metrics(script_runner, monkeypatch):
    monkeypatch.chdir(os.path.expanduser(tmp_dir.name))
    in_dwi = os.path.join(SCILPY_HOME, 'processing', 'dwi.nii.gz')
    in_bval = os.path.join(SCILPY_HOME, 'processing', 'dwi.bval')
    in_bvec = os.path.join(SCILPY_HOME, 'processing', 'dwi.bvec')
    in_mask = os.path.join(SCILPY_HOME, 'processing', 'small_roi_gm_mask.nii.gz')

    # Save LAS copies of DWI, bvecs, and mask
    dwi_simg = StatefulImage.load(in_dwi)
    dwi_simg.load_gradients(in_bval, in_bvec)
    dwi_simg.reorient(('L', 'A', 'S'))
    dwi_simg._original_axcodes = ('L', 'A', 'S')
    dwi_simg._original_affine = dwi_simg.affine.copy()
    dwi_simg.save('dwi_las.nii.gz')
    dwi_simg.save_gradients('dwi_las.bval', 'dwi_las.bvec')

    mask_simg = StatefulImage.load(in_mask)
    mask_simg.reorient(('L', 'A', 'S'))
    mask_simg._original_axcodes = ('L', 'A', 'S')
    mask_simg._original_affine = mask_simg.affine.copy()
    mask_simg.save('mask_las.nii.gz')

    ret_ras = script_runner.run(['scil_dki_metrics', in_dwi, in_bval, in_bvec,
                                 '--not_all', '--dki_fa', 'fa_ras.nii.gz',
                                 '--mask', in_mask, '-f'])
    assert ret_ras.success

    ret_las = script_runner.run(['scil_dki_metrics', 'dwi_las.nii.gz',
                                 'dwi_las.bval', 'dwi_las.bvec',
                                 '--not_all', '--dki_fa', 'fa_las.nii.gz',
                                 '--mask', 'mask_las.nii.gz', '-f'])
    assert ret_las.success

    simg_ras = StatefulImage.load('fa_ras.nii.gz')
    simg_las = StatefulImage.load('fa_las.nii.gz')
    assert np.allclose(simg_ras.affine, simg_las.affine, atol=1e-5)
    assert np.allclose(simg_ras.get_fdata(), simg_las.get_fdata(), atol=1e-4)
