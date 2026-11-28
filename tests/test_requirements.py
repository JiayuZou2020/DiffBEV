# Copyright (c) OpenMMLab. All rights reserved.
import os.path as osp

from setup import parse_requirements

REPO_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))


def test_setup_referenced_requirement_files_exist():
    """All requirement files referenced by setup.py exist on disk."""
    expected_files = [
        'requirements/build.txt',
        'requirements/tests.txt',
        'requirements/runtime.txt',
        'requirements/optional.txt',
        'requirements.txt',
    ]
    missing = [
        rel for rel in expected_files
        if not osp.isfile(osp.join(REPO_ROOT, rel))
    ]
    assert missing == []


def test_build_requirements_parses():
    """requirements/build.txt exists and parses without error."""
    build_req = osp.join(REPO_ROOT, 'requirements', 'build.txt')
    assert osp.isfile(build_req)
    assert parse_requirements(build_req) == []
