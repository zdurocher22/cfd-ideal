import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WRITE_REPORT = ROOT / 'write_report'
sys.path.insert(0, str(WRITE_REPORT))

from tecplot_runner import extract_leftmost_x, read_line_profile_data


def test_extract_leftmost_x_reads_first_zone_block(tmp_path):
    fvs_path = tmp_path / 'fvs.dat'
    fvs_path.write_text(
        'VARIABLES=x,y,z\n'
        'ZONE N=4, E=1\n'
        'SOLUTIONTIME = 1.0, STRANDID = 0\n'
        '1.0\n'
        '2.0\n'
        '3.0\n'
        '4.0\n'
        '0.1\n'
        '0.2\n'
        '0.3\n'
        '0.4\n'
        '0.5\n'
        '0.6\n'
        '0.7\n'
        '0.8\n',
        encoding='utf-8',
    )

    assert extract_leftmost_x(fvs_path) == 1.0


def test_read_line_profile_data_reads_numeric_columns(tmp_path):
    line_path = tmp_path / 'line.dat'
    line_path.write_text(
        'VARIABLES = "x" "y" "p"\n'
        'ZONE\n'
        'DT=(DOUBLE,DOUBLE,DOUBLE)\n'
        '0.0 1.0 10.0\n'
        '1.0 2.0 20.0\n',
        encoding='utf-8',
    )

    data = read_line_profile_data(line_path)

    assert np.allclose(data['x'], np.array([0.0, 1.0]))
    assert np.allclose(data['p'], np.array([10.0, 20.0]))


def test_read_line_profile_data_collects_multiline_variable_names(tmp_path):
    line_path = tmp_path / 'line.dat'
    line_path.write_text(
        'VARIABLES = "x"\n'
        ' "y"\n'
        ' "rho"\n'
        ' "u"\n'
        'ZONE\n'
        'DT=(DOUBLE,DOUBLE,DOUBLE,DOUBLE)\n'
        '0.0 1.0 1.5 10.0\n'
        '1.0 2.0 2.5 20.0\n',
        encoding='utf-8',
    )

    data = read_line_profile_data(line_path)

    assert list(data.keys()) == ['x', 'y', 'rho', 'u']
    assert np.allclose(data['rho'], np.array([1.5, 2.5]))
    assert np.allclose(data['u'], np.array([10.0, 20.0]))
