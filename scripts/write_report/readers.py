"""
readers.py

Extract and parse CFD output data (convergence, wall variables, field stats).
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import re
import numpy as np
import yaml

from constants import VARIABLE_METADATA
from data_structures import StatisticsSummary, ConvergenceResults, WallQuantitiesResults


class CaseSeedReader:
    """Read case_seed.yaml and extract grid sizing parameters."""
    
    def __init__(self, case_seed_path: Path):
        """
        Initialize reader.
        
        Args:
            case_seed_path: Path to case_seed.yaml
        """
        self.case_seed_path = Path(case_seed_path)
    
    def read_grid_sizing(self) -> Dict[str, Optional[float]]:
        """
        Extract grid sizing values from case seed.
        
        Handles two naming conventions:
        - Modern: inner_dim, outer_dim, lengthwise_dim
        - Legacy: boundary_layer_dim, shock_outer_dim, shock_inner_dim, lengthwise_dim
        
        Returns:
            Dict with keys: inner_layers, outer_layers, flowwise_points,
                           nose_spacing, shock_spacing
        """
        if not self.case_seed_path.exists():
            print(f'  WARNING: {self.case_seed_path} not found.')
            return {}
        
        try:
            with open(self.case_seed_path, 'r') as f:
                seed_data = yaml.safe_load(f)
            
            grid_sizing = seed_data.get('grid_sizing', {})
            
            # Handle both naming conventions
            inner_dim = grid_sizing.get('inner_dim') or grid_sizing.get('shock_inner_dim')
            outer_dim = grid_sizing.get('outer_dim') or grid_sizing.get('shock_outer_dim')
            
            return {
                'inner_layers': inner_dim,
                'outer_layers': outer_dim,
                'flowwise_points': grid_sizing.get('lengthwise_dim'),
                'nose_spacing': grid_sizing.get('nose_spacing_wall'),
                'shock_spacing': grid_sizing.get('shock_spacing_start'),
                'downstream_growth_factor_shock': grid_sizing.get('shock_x_y_scale'),
                'first_cell_height': grid_sizing.get('user_first_cell_height_m'),
            }
        
        except Exception as e:
            print(f'  WARNING: could not read case seed: {e}')
            return {}

class GridMetricsReader:
    """Read grid_metrics.json and extract quality metrics."""
    
    def __init__(self, grid_metrics_path: Path):
        """
        Initialize reader.
        
        Args:
            grid_metrics_path: Path to grid_metrics.json
        """
        self.grid_metrics_path = Path(grid_metrics_path)
    
    def read_metrics(self) -> Dict[str, Optional[float]]:
        """
        Extract grid quality metrics.
        
        Returns:
            Dict with keys: total_cells, max_equiangle_skewness,
                           max_area_ratio, max_aspect_ratio
        """
        if not self.grid_metrics_path.exists():
            print(f'  WARNING: {self.grid_metrics_path} not found.')
            return {}
        
        try:
            with open(self.grid_metrics_path, 'r') as f:
                metrics = yaml.safe_load(f)

            grid_metrics = metrics.get('grid_quality_metrics', {})
            return {
                'total_cells': grid_metrics.get('quad_cell_count'),
                'max_equiangle_skewness': grid_metrics.get('skew_equiangle_max'),
                'max_area_ratio': grid_metrics.get('area_ratio_max'),
                'max_aspect_ratio': grid_metrics.get('aspect_ratio_max'),
            }
        
        except Exception as e:
            print(f'  WARNING: could not read grid metrics: {e}')
            return {}

class SLURMReader:
    """Read SLURM job output file and extract job metadata (processor count, total time)."""
    
    def __init__(self, slurm_file_path: Optional[Path] = None, case_dir: Optional[Path] = None):
        """
        Initialize reader.
        
        Args:
            slurm_file_path: Path to slurm-*.out file. If None, auto-discovers from case_dir.
            case_dir: Directory to search for SLURM files (used if slurm_file_path is None).
        """
        if slurm_file_path:
            self.slurm_file_path = Path(slurm_file_path)
        elif case_dir:
            self.slurm_file_path = self._find_latest_slurm_file(Path(case_dir))
        else:
            self.slurm_file_path = None
    
    @staticmethod
    def _find_latest_slurm_file(case_dir: Path) -> Optional[Path]:
        """
        Find the most recent SLURM output file in case directory.
        
        SLURM files are named: slurm-<job_id>.out
        Returns the file with the highest job_id (most recent).
        
        Args:
            case_dir: Directory to search
            
        Returns:
            Path to most recent SLURM file, or None if no SLURM files found
        """
        case_dir = Path(case_dir)
        
        if not case_dir.exists():
            print(f'  WARNING: case directory not found: {case_dir}')
            return None
        
        try:
            slurm_files = list(case_dir.glob('slurm-*.out'))
            
            if not slurm_files:
                print(f'  WARNING: no SLURM files found in {case_dir}')
                return None
            
            if len(slurm_files) > 1:
                # Extract job IDs and find the maximum (most recent)
                def get_job_id(filepath: Path) -> Optional[int]:
                    """Extract job ID from slurm-<id>.out filename."""
                    match = re.search(r'slurm-(\d+)\.out', filepath.name)
                    return int(match.group(1)) if match else None
                
                slurm_files_with_ids = [
                    (f, get_job_id(f)) for f in slurm_files
                ]
                slurm_files_with_ids = [
                    (f, jid) for f, jid in slurm_files_with_ids if jid is not None
                ]
                
                if slurm_files_with_ids:
                    latest_file = max(slurm_files_with_ids, key=lambda x: x[1])[0]
                    print(f'  Found {len(slurm_files)} SLURM files; using most recent: {latest_file.name}')
                    return latest_file
            
            return slurm_files[0]
        
        except Exception as e:
            print(f'  WARNING: error searching for SLURM files: {e}')
            return None
    
    def read_processor_count(self) -> Optional[int]:
        """
        Extract number of processors from SLURM file header.
        
        Searches for pattern: "-- Number of processors      :         <count>"
        Expected location: ~line 175
        
        Returns:
            Number of processors, or None if not found
        """
        if not self.slurm_file_path or not self.slurm_file_path.exists():
            print(f'  WARNING: SLURM file not found: {self.slurm_file_path}')
            return None
        
        try:
            with open(self.slurm_file_path, 'r') as f:
                # Read first 250 lines to find processor count
                for i, line in enumerate(f):
                    if i >= 250:  # Stop after header region
                        break
                    
                    if '-- Number of processors' in line:
                        # Extract number after the colon
                        parts = line.split(':')
                        if len(parts) >= 2:
                            count_str = parts[-1].strip()
                            try:
                                return int(count_str)
                            except ValueError:
                                return None
            
            return None
        
        except Exception as e:
            print(f'  WARNING: could not read processor count from SLURM: {e}')
            return None
    
    def read_total_time(self) -> Optional[Tuple[float, str]]:
        """
        Extract US3D total simulation time from SLURM file footer.
        
        Searches for pattern: "US3D Total      : Time  <value> <units>"
        Expected location: near end of file (~line 30,003)
        
        Returns:
            Tuple of (time_value, time_units) or None if not found.
            Example: (266.38, "secs")
        """
        if not self.slurm_file_path or not self.slurm_file_path.exists():
            print(f'  WARNING: SLURM file not found: {self.slurm_file_path}')
            return None
        
        try:
            # Get file size to estimate footer location
            file_size = self.slurm_file_path.stat().st_size
            
            # Read last 5000 bytes which should contain the timing block
            with open(self.slurm_file_path, 'r') as f:
                # Seek to a position near the end
                seek_pos = max(0, file_size - 5000)
                f.seek(seek_pos)
                footer_text = f.read()
            
            # Find "US3D Total" line
            for line in footer_text.split('\n'):
                if 'US3D Total' in line and 'Time' in line:
                    # Parse: "US3D Total      : Time  266.38 secs"
                    # After "Time" keyword, expect: <value> <units>
                    match = re.search(r'Time\s+([\d.]+)\s+(\w+)', line)
                    if match:
                        time_value = float(match.group(1))
                        time_units = match.group(2)
                        return (time_value, time_units)
            
            return None
        
        except Exception as e:
            print(f'  WARNING: could not read total time from SLURM: {e}')
            return None
    
    def read_slurm_data(self) -> Dict[str, Any]:
        """
        Extract all SLURM metadata.
        
        Returns:
            Dict with keys: num_processors, total_time_value, total_time_units
        """
        total_time = self.read_total_time()
        return {
            'num_processors': self.read_processor_count(),
            'total_time_value': total_time[0] if total_time else None,
            'total_time_units': total_time[1] if total_time else None,
        }

# ══════════════════════════════════════════════════════════════════════════════
# CONVERGENCE DATA READER
# ══════════════════════════════════════════════════════════════════════════════

class ConvergenceReader:
    """Read convergence.dat and convergence-vars.dat files."""
    
    def __init__(self, case_dir: Path):
        """
        Initialize reader.
        
        Args:
            case_dir: Directory containing convergence files
        """
        self.case_dir = Path(case_dir)
        self.varfile = self.case_dir / 'convergence-vars.dat'
        self.datafile = self.case_dir / 'convergence.dat'
    
    def read_varnames(self) -> List[str]:
        """
        Read variable names from convergence-vars.dat.
        
        Expected formats:
            - 'iter = iter, residual, CFL, wallf-x, ...'
            - 'iter, residual, CFL, wallf-x, ...'
        
        Returns:
            List of variable names
        """
        if not self.varfile.exists():
            raise FileNotFoundError(f'{self.varfile} not found')
        
        line = self.varfile.read_text().strip()
        
        # Handle format with '=' separator
        if '=' in line:
            _, rhs = line.split('=', 1)
        else:
            rhs = line
        
        # Split and clean
        names = [n.strip() for n in rhs.split(',') if n.strip()]
        return names
    
    def read_data(self) -> np.ndarray:
        """
        Read numeric data from convergence.dat.
        
        Skips empty lines and comment lines (starting with #).
        
        Returns:
            np.ndarray of shape (n_timesteps, n_variables)
        """
        if not self.datafile.exists():
            raise FileNotFoundError(f'{self.datafile} not found')
        
        rows = []
        with open(self.datafile) as f:
            for line in f:
                s = line.strip()
                
                # Skip empty and comment lines
                if not s or s.startswith('#'):
                    continue
                
                # Parse floats
                try:
                    parts = [float(p) for p in s.split()]
                    rows.append(parts)
                except ValueError:
                    continue
        
        if not rows:
            raise ValueError(f'No numeric data found in {self.datafile}')
        
        return np.array(rows)
    
    def extract_convergence_results(self) -> ConvergenceResults:
        """
        Parse convergence files and extract key metrics.
        
        Returns:
            ConvergenceResults object with summary stats
        """
        varnames = self.read_varnames()
        data = self.read_data()
        
        # Create variable dict
        variables = {
            name: data[:, i] for i, name in enumerate(varnames[:data.shape[1]])
        }
        
        results = ConvergenceResults()
        
        # Extract final residual
        if 'residual' in variables:
            res = variables['residual']
            results.final_residual = float(res[-1])
            # Check if converged (residual small)
            results.converged = res[-1] < 1e-3 if res[-1] > 0 else False
        
        # Iteration count
        if 'iter' in variables:
            results.n_iterations = int(variables['iter'][-1])
        else:
            results.n_iterations = len(data)
        
        # CFL final
        if 'CFL' in variables:
            results.cfl_final = float(variables['CFL'][-1])
        
        # Extract final forces
        for axis in ['x', 'y', 'z']:
            key = f'wallf-{axis}'
            if key in variables:
                results.forces[axis] = float(variables[key][-1])
        
        # Extract final moments
        for axis in ['x', 'y', 'z']:
            key = f'wallm-{axis}'
            if key in variables:
                results.moments[axis] = float(variables[key][-1])
        
        return results

# ══════════════════════════════════════════════════════════════════════════════
# COUNT NODES IN BL
# ══════════════════════════════════════════════════════════════════════════════

def count_cells_in_BL(x_cc: np.ndarray, y_cc: np.ndarray, BLTs: np.ndarray) -> np.ndarray:
    """
    Count cells inside boundary layer using cell-centered coordinates.
    
    Computes distance from wall (x_cc[0, :], y_cc[0, :]) for each cell-centered point
    and counts how many cells are within the BL thickness at each flowwise position.

    Args:
        x_cc: (n_x-1, n_y-1) array - cell-centered x coordinates
        y_cc: (n_x-1, n_y-1) array - cell-centered y coordinates
        BLTs: (n_x-1,) array - boundary layer thickness at each flowwise position (cell-centered)

    Returns:
        cells_per_wall_x: (n_x-1,) int array - one count per flowwise cell
    """

    # Basic checks
    x_cc = np.asarray(x_cc)
    y_cc = np.asarray(y_cc)
    BLTs = np.asarray(BLTs)
    
    if x_cc.ndim != 2 or y_cc.ndim != 2:
        raise ValueError(f"x_cc and y_cc must be 2D; got x_cc.shape={x_cc.shape}, y_cc.shape={y_cc.shape}")
    
    if x_cc.shape != y_cc.shape:
        raise ValueError(f"x_cc and y_cc shapes must match; got {x_cc.shape} vs {y_cc.shape}")
    
    n_x, n_y = x_cc.shape
    
    if BLTs.size != n_x:
        raise ValueError(f"BLTs must have length {n_x} (number of flowwise cells), got {BLTs.size}")
    
    n_x_actual = n_x

    cells_per_wall_x = np.zeros(n_x_actual, dtype=int)

    # Wall reference: cell-centered x, y at leftmost column (all flowwise positions)
    x_wall = x_cc[:, 0]  # (n_x,) - all flowwise cells, leftmost column
    y_wall = y_cc[:, 0]  # (n_x,) - all flowwise cells, leftmost column
    
    # Loop
    for i in range(n_x_actual):
        blt = float(BLTs[i]) if i < BLTs.size else None
        if blt is None or blt <= 0:
            cells_per_wall_x[i] = 0
            continue

        x_row = x_cc[i, :]
        y_row = y_cc[i, :]
        # Compute distances from wall at same flowwise position (leftmost column)
        x_wall_at_i = x_wall[i]
        y_wall_at_i = y_wall[i]
        distances = np.sqrt((x_row - x_wall_at_i)**2 + (y_row - y_wall_at_i)**2)
        # CRITICAL FIX: Sort distances first
        # The new grid mapping may scramble cell ordering within each column,
        # so we must sort to get correct BL cell count (lowest distances first)
        distances_sorted = np.sort(distances)
        # Vectorized count (robust)
        vect_count = int(np.sum(distances_sorted < blt))

        cells_per_wall_x[i] = vect_count

    return cells_per_wall_x

# ══════════════════════════════════════════════════════════════════════════════
# INPUT FILE READER
# ══════════════════════════════════════════════════════════════════════════════

class InputFileReader:
    """Read and store CFD input file."""
    
    def __init__(self, input_path: Path):
        """
        Initialize reader.
        
        Args:
            input_path: Path to input.inp file
        """
        self.input_path = Path(input_path)
    
    def read_input_file(self) -> Optional[str]:
        """
        Read entire input file as string.
        
        Args:
            None
            
        Returns:
            File contents as string, or None if file doesn't exist
        """
        if not self.input_path.exists():
            print(f'  WARNING: {self.input_path} not found. Skipping input file.')
            return None
        
        try:
            with open(self.input_path, 'r') as f:
                content = f.read()
            return content
        except Exception as e:
            print(f'  WARNING: could not read input file: {e}')
            return None

