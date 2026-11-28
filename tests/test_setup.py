# Copyright (c) OpenMMLab. All rights reserved.
import os.path as osp
import subprocess
import sys

from setup import parse_requirements

REPO_ROOT = osp.dirname(osp.dirname(osp.abspath(__file__)))


def test_parse_requirements_repo_file():
    """Repo requirements.txt parses cleanly despite -e lines without #egg=."""
    req_path = osp.join(REPO_ROOT, 'requirements.txt')
    packages = parse_requirements(req_path)
    assert 'argoverse' in packages
    assert 'mmaction2' in packages
    assert 'mmpose' in packages
    assert all(not pkg.startswith('-e ') for pkg in packages)


def test_parse_requirements_editable_without_egg(tmp_path):
    """Editable entries without #egg= are skipped instead of crashing."""
    req_file = tmp_path / 'reqs.txt'
    req_file.write_text(
        '\n'.join([
            '# comment',
            '-e /mnt/cfs/local/mmdet-2.17.0-py3.7.egg',
            '-e git+https://example.com/pkg.git#egg=example_pkg',
            'numpy>=1.20.0',
        ]),
        encoding='utf-8',
    )
    assert parse_requirements(str(req_file)) == [
        'example_pkg',
        'numpy>=1.20.0',
    ]
    assert parse_requirements(str(req_file), with_version=False) == [
        'example_pkg',
        'numpy',
    ]


def test_setup_py_metadata_succeeds():
    """Executing setup.py --name succeeds without IndexError."""
    result = subprocess.run(
        [sys.executable, 'setup.py', '--name'],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == 'mmsegmentation'
