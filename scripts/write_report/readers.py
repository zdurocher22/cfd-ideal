"""
readers.py

Extract and parse CFD output data (convergence, wall variables, field stats).
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import re
import numpy as np
import yaml
import json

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
        
        Returns:
            Dict with keys: inner_layers, outer_layers, flowwise_points,
                           nose_spacing, shock_spacing, target_yplus
        """
        if not self.case_seed_path.exists():
            print(f'  WARNING: {self.case_seed_path} not found.')
            return {}
        
        try:
            with open(self.case_seed_path, 'r') as f:
                seed_data = yaml.safe_load(f)
            
            grid_sizing = seed_data.get('grid_sizing', {})
            
            return {
                'inner_layers': grid_sizing.get('boundary_layer_dim')+grid_sizing.get('filler_dim')+grid_sizing.get('shock_inner_dim') - 2,
                'BL_layers': grid_sizing.get('boundary_layer_dim'),
                'filler_layers': grid_sizing.get('filler_dim')+grid_sizing.get('shock_inner_dim') - 1,
                'outer_layers': grid_sizing.get('shock_outer_dim'),
                'flowwise_points': grid_sizing.get('lengthwise_dim'),
                'nose_spacing': grid_sizing.get('nose_spacing_wall'),
                'shock_spacing': grid_sizing.get('shock_spacing_start'),
                # 'target_yplus': grid_sizing.get('target_yplus'),
                # 'downstream_growth_factor_body': grid_sizing.get('downstream_growth_factor_body'),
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
                # print(metrics)            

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
# WALL VARIABLES READER
# ══════════════════════════════════════════════════════════════════════════════

class WallVariablesReader:
    """Read wvars.dat (Tecplot ASCII BLOCK format)."""
    
    def __init__(self, wvars_path: Path):
        """
        Initialize reader.
        
        Args:
            wvars_path: Path to wvars.dat file
        """
        self.wvars_path = Path(wvars_path)
    
    def _parse_header(self, lines: List[str]) -> Tuple:
        """
        Parse Tecplot ASCII header.
        
        Returns:
            (varnames, n_nodes, n_elems, nodal_idx, cell_idx, hdr_end)
        """
        varnames = []
        n_nodes = n_elems = 0
        nodal_set = set()
        cell_set = set()
        hdr_end = 0
        
        for i, raw in enumerate(lines):
            s = raw.strip()
            su = s.upper()
            
            # Variable names
            if su.startswith('VARIABLES'):
                rhs = s.split('=', 1)[1]
                varnames = [v.strip().strip('"').strip("'")
                           for v in rhs.split(',') if v.strip()]
            
            # Node and element counts
            if su.startswith('ZONE'):
                m = re.search(r'\bN\s*=\s*(\d+)', s, re.IGNORECASE)
                if m:
                    n_nodes = int(m.group(1))
                m = re.search(r'\bE\s*=\s*(\d+)', s, re.IGNORECASE)
                if m:
                    n_elems = int(m.group(1))
            
            # Variable locations (nodal vs cell-centered)
            if 'VARLOCATION' in su:
                for m in re.finditer(r'\[(\d+)(?:-(\d+))?\]\s*=\s*(\w+)',
                                     s, re.IGNORECASE):
                    lo = int(m.group(1)) - 1
                    hi = (int(m.group(2)) - 1) if m.group(2) else lo
                    dest = (nodal_set if 'NODAL' in m.group(3).upper()
                            else cell_set)
                    dest.update(range(lo, hi + 1))
            
            # End of header
            if su.startswith('SOLUTIONTIME'):
                hdr_end = i + 1
                break
        
        # Default to all nodal if not specified
        if not nodal_set and not cell_set:
            nodal_set = set(range(len(varnames)))
        
        return (varnames, n_nodes, n_elems,
                sorted(nodal_set), sorted(cell_set), hdr_end)
    
    def _read_block_data(self, lines: List[str], hdr_end: int,
                        n_nodes: int, n_elems: int,
                        nodal_idx: List[int], cell_idx: List[int]) -> Tuple:
        """
        Parse BLOCK-format data and element connectivity.
        
        Returns:
            (data_arr, connectivity_array)
        """
        n_float = len(nodal_idx) * n_nodes + len(cell_idx) * n_elems
        n_conn_int = n_elems * 4  # FEQUADRILATERAL
        
        # Flatten all tokens after header
        tokens = ' '.join(lines[hdr_end:]).split()
        
        # Extract data and connectivity
        data_arr = np.array([float(t) for t in tokens[:n_float]])
        conn = (np.array([int(t) for t in tokens[n_float:n_float + n_conn_int]])
               .reshape(n_elems, 4) - 1)  # Convert 1-based to 0-based
        
        return data_arr, conn
    
    def read_wall_variables(self) -> Dict[str, np.ndarray]:
        """
        Read wvars.dat and return dict of cell-centered variables.
        
        Returns:
            {'pressure': array, 'temperature': array, ...}
        """
        if not self.wvars_path.exists():
            raise FileNotFoundError(f'{self.wvars_path} not found')
        
        with open(self.wvars_path) as f:
            lines = f.readlines()
        
        # Parse header
        varnames, n_nodes, n_elems, nodal_idx, cell_idx, hdr_end = \
            self._parse_header(lines)
        
        # Read data and connectivity
        data_arr, conn = self._read_block_data(lines, hdr_end, n_nodes, n_elems,
                                              nodal_idx, cell_idx)
        
        # Split into per-variable arrays
        nodal_set = set(nodal_idx)
        result = {}
        offset = 0
        
        for idx in sorted(nodal_idx + cell_idx):
            count = n_nodes if idx in nodal_set else n_elems
            result[varnames[idx]] = data_arr[offset:offset + count]
            offset += count
        
        # Compute cell-center x coordinates for sorting
        x_cell = result['x'][conn].mean(axis=1)
        order = np.argsort(x_cell)
        
        # Sort all cell-centered variables by x
        cell_names = [varnames[i] for i in cell_idx]
        result_sorted = {
            name: result[name][order]
            for name in cell_names if name in result
        }
        result_sorted['x_cell'] = x_cell[order]
        
        return result_sorted

# ══════════════════════════════════════════════════════════════════════════════
# FIELD DATA STATISTICS EXTRACTOR
# ══════════════════════════════════════════════════════════════════════════════

class FieldStatsExtractor:
    """
    Extract summary statistics from Tecplot ASCII field data WITHOUT
    loading entire dataset into memory.
    
    This performs a streaming pass to compute min/max/mean for each variable.
    """
    
    def __init__(self, fvs_path: Path):
        """
        Initialize extractor.
        
        Args:
            fvs_path: Path to fvs.dat file
        """
        self.fvs_path = Path(fvs_path)
    
    def _parse_header(self, lines: List[str]) -> Tuple:
        """
        Parse Tecplot ASCII header to get variable names and zone info.
        
        Returns:
            (varnames, n_zones, hdr_end)
        """
        varnames = []
        n_zones = 0
        hdr_end = 0
        
        for i, raw in enumerate(lines):
            s = raw.strip()
            su = s.upper()
            
            if su.startswith('VARIABLES'):
                rhs = s.split('=', 1)[1]
                varnames = [v.strip().strip('"').strip("'")
                           for v in rhs.split(',') if v.strip()]
            
            if su.startswith('ZONE'):
                n_zones += 1
            
            if su.startswith('SOLUTIONTIME'):
                hdr_end = i + 1
                break
        
        return varnames, n_zones, hdr_end
    
    def extract_field_statistics(self) -> Dict[str, StatisticsSummary]:
        """
        Scan through fvs.dat once, computing min/max/mean for each variable.
        
        Returns:
            {'density': StatisticsSummary(...), 'temperature': StatisticsSummary(...), ...}
        """
        if not self.fvs_path.exists():
            raise FileNotFoundError(f'{self.fvs_path} not found')
        
        with open(self.fvs_path) as f:
            lines = f.readlines()
        
        varnames, _, hdr_end = self._parse_header(lines)
        
        if not varnames:
            raise ValueError('No variables found in header')
        
        # Initialize stats for each variable
        stats = {
            name: {
                'min': float('inf'),
                'max': float('-inf'),
                'sum': 0.0,
                'count': 0,
            }
            for name in varnames
        }
        
        # Stream through data section
        tokens = ' '.join(lines[hdr_end:]).split()
        token_idx = 0
        
        try:
            for val_idx, value_str in enumerate(tokens):
                try:
                    value = float(value_str)
                except ValueError:
                    continue
                
                # Determine which variable this token belongs to
                var_idx = val_idx % len(varnames)
                varname = varnames[var_idx]
                
                # Update statistics
                stats[varname]['min'] = min(stats[varname]['min'], value)
                stats[varname]['max'] = max(stats[varname]['max'], value)
                stats[varname]['sum'] += value
                stats[varname]['count'] += 1
        
        except Exception as e:
            print(f'Warning: error during field statistics extraction: {e}')
        
        # Convert to StatisticsSummary objects
        results = {}
        for name, stat in stats.items():
            if stat['count'] > 0:
                mean = stat['sum'] / stat['count']
            else:
                mean = None
            
            results[name] = StatisticsSummary(
                min=stat['min'] if stat['min'] != float('inf') else None,
                max=stat['max'] if stat['max'] != float('-inf') else None,
                mean=mean,
            )
        
        return results

# ══════════════════════════════════════════════════════════════════════════════
# FVS READER FOR CELLS IN BL PLOT
# ══════════════════════════════════════════════════════════════════════════════

class FVSInnerDomainReader:
    """
    Read FVS (Tecplot ASCII BLOCK format) and organize inner domain z=0 data.
    
    Extracts x and y coordinates, organizes into rectangular grids,
    and calculates perpendicular distance from each node to the wall.
    """
    
    def __init__(self, fvs_path: Path):
        """
        Initialize reader.
        
        Args:
            fvs_path: Path to fvs.dat file
        """
        self.fvs_path = Path(fvs_path)
    
    def _parse_fvs_header(self) -> int:
        """
        Extract N (total number of nodes) from Tecplot ZONE line.
        
        Expected format: ZONE N=25600, E=12537, T="...", VARLOCATION=...
        
        Returns:
            Total number of nodes in the inner domain
        """
        if not self.fvs_path.exists():
            raise FileNotFoundError(f'{self.fvs_path} not found')
        
        with open(self.fvs_path, 'r') as f:
            for line in f:
                if 'ZONE' in line.upper():
                    # Extract N=<value>
                    match = re.search(r'\bN\s*=\s*(\d+)', line, re.IGNORECASE)
                    if match:
                        n_nodes = int(match.group(1))
                        print(f'  FVS file: N={n_nodes}')
                        return n_nodes
                    break
        
        raise ValueError(f'Could not find ZONE N= in {self.fvs_path}')
    
    def _calculate_grid_dimensions(self, n_x: int, n_y: int) -> Dict[str, int]:
        """
        Calculate derived grid dimensions.
        
        Perimeter is: 2*n_x + 2*(n_y - 2)  [corner points counted once]
        Interior layers: n_y - 2
        Points per interior layer: n_x - 2
        Total interior points: (n_y - 2) * (n_x - 2)
        
        Args:
            n_x: Flowwise points
            n_y: Spanwise points
            
        Returns:
            Dict with calculated dimensions
        """
        n_perimeter = 2 * n_x + 2 * (n_y - 2)
        n_interior_layers = n_y - 2
        n_interior_per_layer = n_x - 2
        n_interior_total = n_interior_layers * n_interior_per_layer
        n_inner_domain = n_perimeter + n_interior_total
        
        dims = {
            'n_perimeter': n_perimeter,
            'n_interior_layers': n_interior_layers,
            'n_interior_per_layer': n_interior_per_layer,
            'n_interior_total': n_interior_total,
            'n_inner_domain': n_inner_domain,
        }
        
        print(f'  Grid dimensions: {n_x} × {n_y}')
        print(f'    Perimeter points: {n_perimeter}')
        print(f'    Interior layers: {n_interior_layers}')
        print(f'    Points per layer: {n_interior_per_layer}')
        print(f'    Total inner domain: {n_inner_domain}')
        
        return dims
    
    def _extract_coordinates(self, n_nodes: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract x and y coordinate arrays from FVS data section.
        
        Tecplot BLOCK format stores all x values, then all y values, then all z values.
        x-data: indices [0 : n_nodes]
        y-data: indices [n_nodes : 2*n_nodes]
        
        Args:
            n_nodes: Total number of nodes (from header)
            
        Returns:
            Tuple of (x_flat, y_flat) arrays, each of shape (n_nodes,)
        """
        if not self.fvs_path.exists():
            raise FileNotFoundError(f'{self.fvs_path} not found')
        
        print(f'\n  Reading FVS file: {self.fvs_path}...')
        
        with open(self.fvs_path, 'r') as f:
            lines = f.readlines()
        
        # Find data section (after SOLUTIONTIME line)
        data_start = 0
        for i, line in enumerate(lines):
            if 'SOLUTIONTIME' in line.upper():
                data_start = i + 1
                break
        
        # Flatten all tokens after header
        tokens = ' '.join(lines[data_start:]).split()
        data_array = np.array([float(t) for t in tokens])
        
        # Extract x and y
        x_flat = data_array[0:n_nodes]
        y_flat = data_array[n_nodes:2*n_nodes]
        
        print(f'  Extracted {len(x_flat)} x values')
        print(f'  Extracted {len(y_flat)} y values')
        print(f'  X range: [{x_flat.min():.6f}, {x_flat.max():.6f}]')
        print(f'  Y range: [{y_flat.min():.6e}, {y_flat.max():.6e}]')
        
        return x_flat, y_flat
    
    def _organize_inner_domain_z0(self, x_flat: np.ndarray, y_flat: np.ndarray,
                                  n_x: int, n_y: int, dims: Dict) -> Tuple[np.ndarray, np.ndarray]:
        """
        Organize flat inner domain data into rectangular grid arrays.
        
        Perimeter ordering (clockwise):
          [0:n_x] = wall (y=0, x from 199→0)
          [n_x : n_x+(n_y-2)] = left (x=0, y from 1→n_y-2)
          [n_x+(n_y-2) : 2*n_x+(n_y-2)] = shock (y=n_y-1, x from 0→n_x-1)
          [2*n_x+(n_y-2) : 2*n_x+2*(n_y-2)] = right (x=n_x-1, y from n_y-2→1)
        
        Interior: Organized in layers from y=1 to y=n_y-2
        
        Args:
            x_flat: Flattened x coordinates
            y_flat: Flattened y coordinates
            n_x: Flowwise points
            n_y: Spanwise points
            dims: Dict from _calculate_grid_dimensions()
            
        Returns:
            Tuple of (x_grid, y_grid) arrays, each of shape (n_x, n_y)
        """
        n_perimeter = dims['n_perimeter']
        n_interior_per_layer = dims['n_interior_per_layer']
        
        # Split perimeter and interior
        x_perimeter = x_flat[:n_perimeter]
        x_interior_flat = x_flat[n_perimeter:]
        
        y_perimeter = y_flat[:n_perimeter]
        y_interior_flat = y_flat[n_perimeter:]
        
        # Initialize grid
        x_grid = np.zeros((n_x, n_y))
        y_grid = np.zeros((n_x, n_y))
        
        print(f'\n  Filling grid from perimeter...')
        
        # Perimeter section boundaries
        wall_end = n_x
        left_end = wall_end + (n_y - 2)
        shock_end = left_end + n_x
        right_end = shock_end + (n_y - 2)
        
        # Wall (y=0): x goes from n_x-1 down to 0
        x_grid[n_x-1::-1, 0] = x_perimeter[0:wall_end]
        y_grid[n_x-1::-1, 0] = y_perimeter[0:wall_end]
        
        # Left (x=0): y goes from 1 to n_y-2
        x_grid[0, 1:n_y-1] = x_perimeter[wall_end:left_end]
        y_grid[0, 1:n_y-1] = y_perimeter[wall_end:left_end]
        
        # Shock (y=n_y-1): x goes from 0 to n_x-1
        x_grid[0:n_x, n_y-1] = x_perimeter[left_end:shock_end]
        y_grid[0:n_x, n_y-1] = y_perimeter[left_end:shock_end]
        
        # Right (x=n_x-1): y goes from n_y-2 down to 1
        x_grid[n_x-1, n_y-2:0:-1] = x_perimeter[shock_end:right_end]
        y_grid[n_x-1, n_y-2:0:-1] = y_perimeter[shock_end:right_end]
        
        # Interior layers (fill in reverse x order)
        print(f'  Filling {dims["n_interior_layers"]} interior layers...')
        for j in range(1, n_y - 1):  # j = 1 to n_y-2
            layer_idx = (j - 1) * n_interior_per_layer
            # Reverse to match grid x ordering
            x_grid[1:n_x-1, j] = x_interior_flat[layer_idx:layer_idx + n_interior_per_layer][::-1]
            y_grid[1:n_x-1, j] = y_interior_flat[layer_idx:layer_idx + n_interior_per_layer][::-1]
        
        print(f'  Grid filled successfully')
        print(f'  X grid range: [{x_grid.min():.6f}, {x_grid.max():.6f}]')
        print(f'  Y grid range: [{y_grid.min():.6e}, {y_grid.max():.6e}]')
        
        return x_grid, y_grid
    
    def _calculate_distance_from_wall(self, x_grid: np.ndarray, y_grid: np.ndarray,
                                     n_x: int, n_y: int) -> np.ndarray:
        """
        Calculate perpendicular distance from each grid node to its wall node.
        
        For each i-index (flowwise position), the wall node is at [i, 0].
        Distance is computed as: sqrt((x[i,j] - x[i,0])^2 + (y[i,j] - y[i,0])^2)
        
        Args:
            x_grid: X coordinates (n_x, n_y)
            y_grid: Y coordinates (n_x, n_y)
            n_x: Flowwise points
            n_y: Spanwise points
            
        Returns:
            distance_from_wall array of shape (n_x, n_y)
        """
        print(f'\n  Calculating distance from wall...')
        
        distance_from_wall = np.zeros((n_x, n_y))
        
        for i in range(n_x):
            wall_x = x_grid[i, 0]
            wall_y = y_grid[i, 0]
            
            for j in range(n_y):
                dx = x_grid[i, j] - wall_x
                dy = y_grid[i, j] - wall_y
                distance_from_wall[i, j] = np.sqrt(dx**2 + dy**2)
        
        print(f'  Distance from wall:')
        print(f'    Min: {distance_from_wall.min():.6e}')
        print(f'    Max: {distance_from_wall.max():.6e}')
        print(f'    Wall (j=0): {distance_from_wall[:5, 0]} (should be ~0)')

        import pandas as pd
        df = pd.DataFrame(x_grid)
        df.to_excel('x.xlsx', index=False, header=False)

        df = pd.DataFrame(y_grid)
        df.to_excel('y.xlsx', index=False, header=False)

        df = pd.DataFrame(distance_from_wall)
        df.to_excel('d.xlsx', index=False, header=False)
        
        return distance_from_wall
    
    def read_and_organize(self, n_x: int, n_y: int) -> Dict[str, Any]:
        """
        Main method: read FVS file and organize inner domain z=0 data.
        
        Args:
            n_x: Flowwise points (lengthwise_dim from config)
            n_y: Spanwise points (shock_to_body_points from config)
            
        Returns:
            Dict with keys:
                'x_grid': (n_x, n_y) array of x coordinates
                'y_grid': (n_x, n_y) array of y coordinates
                'distance_from_wall': (n_x, n_y) array of distances
                'n_x': n_x (for reference)
                'n_y': n_y (for reference)
        """
        print(f'\n{"="*60}')
        print('READING FVS INNER DOMAIN')
        print(f'{"="*60}')
        
        # Step 1: Parse header to get N
        n_nodes = self._parse_fvs_header()
        
        # Step 2: Calculate dimensions
        dims = self._calculate_grid_dimensions(n_x, n_y)
        
        # Step 3: Extract coordinates
        x_flat, y_flat = self._extract_coordinates(n_nodes)
        
        # Step 4: Organize into grids
        x_grid, y_grid = self._organize_inner_domain_z0(x_flat, y_flat, n_x, n_y, dims)
        
        # Step 5: Calculate distance from wall
        distance_from_wall = self._calculate_distance_from_wall(x_grid, y_grid, n_x, n_y)
        
        print(f'\n{"="*60}')
        print('FVS READING COMPLETE')
        print(f'{"="*60}\n')
        
        return {
            'x_grid': x_grid,
            'y_grid': y_grid,
            'distance_from_wall': distance_from_wall,
            'n_x': n_x,
            'n_y': n_y,
        }

# ══════════════════════════════════════════════════════════════════════════════
# COUNT NODES IN BL
# ══════════════════════════════════════════════════════════════════════════════

def count_nodes_in_BL(distance_from_wall: np.ndarray, BLTs: np.ndarray, 
                      n_x: int) -> np.ndarray:
    """
    Diagnostic version: counts nodes inside BL and prints debug info.

    Args:
        distance_from_wall: (n_x, n_y) array
        BLTs: (n_x,) array (may be cell-centered)
        n_x: number of flowwise points

    Returns:
        nodes_per_wall_x: (n_x,) int array
    """

    # Basic checks
    distance_from_wall = np.asarray(distance_from_wall)
    BLTs = np.asarray(BLTs)
    if distance_from_wall.ndim != 2:
        raise ValueError(f"distance_from_wall must be 2D, got shape {distance_from_wall.shape}")
    n_y = distance_from_wall.shape[1]

    print("DEBUG: count_nodes_in_BL")
    print(f"  distance_from_wall.shape = {distance_from_wall.shape}")
    print(f"  BLTs.shape = {BLTs.shape}, requested n_x = {n_x}, n_y = {n_y}")

    if BLTs.size != n_x:
        print(f"  WARNING: BLTs length ({BLTs.size}) != n_x ({n_x}). Will use min(BLTs length, n_x).")

    nodes_per_wall_x = np.zeros(n_x, dtype=int)

    # Inspect samples
    samp_idx = list(range(0, min(5, n_x))) + list(range(max(0, n_x-5), n_x))
    samp_idx = sorted(set(samp_idx))
    print(f"  Sample indices for quick inspection: {samp_idx}")
    print(f"  Sample BLTs: {[float(BLTs[i]) if i < BLTs.size else None for i in samp_idx]}")

    # Loop with diagnostics
    for i in range(n_x):
        blt = float(BLTs[i]) if i < BLTs.size else None
        if blt is None or blt <= 0:
            print(f"  idx {i}: invalid BLT ({blt}), setting count=0")
            nodes_per_wall_x[i] = 0
            continue

        row = distance_from_wall[i, :]
        # Vectorized count (robust)
        vect_count = int(np.sum(row < blt))

        # Monotonic-break count (original algorithm)
        count_break = 0
        for j in range(n_y):
            if row[j] < blt:
                count_break += 1
            else:
                break

        nodes_per_wall_x[i] = vect_count

        # Diagnostics for a few indices and mismatches
        if i in samp_idx or vect_count != count_break or vect_count <= 1:
            # show first few distances
            preview = ", ".join(f"{val:.3e}" for val in row[:8])
            # check monotonicity
            diffs = np.diff(row)
            is_monotonic = np.all(diffs >= -1e-12)

    # Summary
    print("\n  SUMMARY nodes_per_wall_x")
    print(f"    min={nodes_per_wall_x.min()}, max={nodes_per_wall_x.max()}, mean={nodes_per_wall_x.mean():.2f}")
    print("    Example head(20):", nodes_per_wall_x[:20].tolist())

    return nodes_per_wall_x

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
