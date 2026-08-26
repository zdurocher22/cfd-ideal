"""
readers.py

Extract and parse CFD output data (convergence, wall variables, field stats).
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import re
import logging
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
                'inner_layers': grid_sizing.get('inner_dim'),
                'outer_layers': grid_sizing.get('outer_dim'),
                'flowwise_points': grid_sizing.get('lengthwise_dim'),
                'nose_spacing': grid_sizing.get('nose_spacing_wall'),
                'shock_spacing': grid_sizing.get('shock_spacing_start'),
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
    """Read wvars.dat (Tecplot ASCII BLOCK format) using new_tecplot_reader."""
    
    def __init__(self, wvars_path: Path):
        """
        Initialize reader.
        
        Args:
            wvars_path: Path to wvars.dat file
        """
        self.wvars_path = Path(wvars_path)
        import logging
        self.logger = logging.getLogger('WallVariablesReader')
    
    def read_wall_variables(self) -> Dict[str, np.ndarray]:
        """
        Read wvars.dat and return dict of cell-centered variables.
        
        Uses new_tecplot_reader for robust parsing.
        
        Returns:
            {'pressure': array, 'temperature': array, ...}
        """
        if not self.wvars_path.exists():
            raise FileNotFoundError(f'{self.wvars_path} not found')
        
        try:
            # Use new_tecplot_reader functions
            from new_tecplot_reader import split_tecplot_file, parse_tecplot_header, parse_tecplot_data, setup_logger
            
            logger = setup_logger('WallVariablesReader', verbose=False)
            
            # Split file
            result = split_tecplot_file(self.wvars_path, logger)
            if result is None:
                raise ValueError('Failed to split tecplot file')
            
            header_lines, data_lines, conn_lines = result
            
            # Parse header
            header_meta = parse_tecplot_header(header_lines, logger)
            if header_meta is None:
                raise ValueError('Failed to parse header')
            
            # Parse data
            data_dict = parse_tecplot_data(data_lines, header_meta, logger)
            if data_dict is None:
                raise ValueError('Failed to parse data')
            
            # Extract metadata
            n_nodes = header_meta.get('N', 0)
            n_elems = header_meta.get('E', 0)
            varnames = header_meta.get('varnames', [])
            cell_idx = header_meta.get('cellcentered_entries', 0)
            
            # Get x coordinates for sorting (from nodal data)
            x_nodal = data_dict.get('x')
            if x_nodal is not None and len(conn_lines) > 0:
                # Parse connectivity from conn_lines
                try:
                    tokens = ' '.join(conn_lines).split()
                    conn = np.array([int(t) for t in tokens]).reshape(n_elems, 4) - 1
                    
                    # Compute cell-center x coordinates
                    if x_nodal.size >= n_nodes:
                        x_nodal_subset = x_nodal[:n_nodes]
                        x_cell = x_nodal_subset[conn].mean(axis=1)
                        order = np.argsort(x_cell)
                        
                        # Sort all cell-centered variables by x
                        result_sorted = {'x_cell': x_cell[order]}
                        
                        # Add all cell-centered variables
                        for varname, var_data in data_dict.items():
                            if varname != 'x' and var_data.size == n_elems:
                                result_sorted[varname] = var_data[order]
                        
                        logger.info(f'Wall variables sorted by x: {len(result_sorted)} arrays')
                        return result_sorted
                except Exception as e:
                    logger.warning(f'Connectivity parsing failed: {e}; returning unsorted data')
            
            # Fallback: return as-is (unsorted)
            result_unsorted = {}
            for varname, var_data in data_dict.items():
                if var_data.size == n_elems:  # Cell-centered only
                    result_unsorted[varname] = var_data
            
            if 'x' in data_dict and data_dict['x'].size >= n_elems:
                result_unsorted['x_cell'] = data_dict['x'][:n_elems]
            
            return result_unsorted
        
        except Exception as e:
            logger.error(f'new_tecplot_reader failed: {e}; attempting fallback manual parsing')
            # Fallback to original implementation
            return self._read_wall_variables_manual()
    
    def _read_wall_variables_manual(self) -> Dict[str, np.ndarray]:
        """
        Fallback: original manual parsing implementation.
        
        Returns:
            {'pressure': array, 'temperature': array, ...}
        """
        with open(self.wvars_path) as f:
            lines = f.readlines()
        
        # Parse header using old method
        varnames = []
        n_nodes = n_elems = 0
        nodal_set = set()
        cell_set = set()
        hdr_end = 0
        
        for i, raw in enumerate(lines):
            s = raw.strip()
            su = s.upper()
            
            if su.startswith('VARIABLES'):
                rhs = s.split('=', 1)[1]
                varnames = [v.strip().strip('"').strip("'")
                           for v in rhs.split(',') if v.strip()]
            
            if su.startswith('ZONE'):
                m = re.search(r'\bN\s*=\s*(\d+)', s, re.IGNORECASE)
                if m:
                    n_nodes = int(m.group(1))
                m = re.search(r'\bE\s*=\s*(\d+)', s, re.IGNORECASE)
                if m:
                    n_elems = int(m.group(1))
            
            if 'VARLOCATION' in su:
                for m in re.finditer(r'\[(\d+)(?:-(\d+))?\]\s*=\s*(\w+)',
                                     s, re.IGNORECASE):
                    lo = int(m.group(1)) - 1
                    hi = (int(m.group(2)) - 1) if m.group(2) else lo
                    dest = (nodal_set if 'NODAL' in m.group(3).upper()
                            else cell_set)
                    dest.update(range(lo, hi + 1))
            
            if su.startswith('SOLUTIONTIME'):
                hdr_end = i + 1
                break
        
        if not nodal_set and not cell_set:
            nodal_set = set(range(len(varnames)))
        
        nodal_idx = sorted(nodal_set)
        cell_idx = sorted(cell_set)
        
        # Read data and connectivity
        n_float = len(nodal_idx) * n_nodes + len(cell_idx) * n_elems
        n_conn_int = n_elems * 4
        
        tokens = ' '.join(lines[hdr_end:]).split()
        
        data_arr = np.array([float(t) for t in tokens[:n_float]])
        conn = (np.array([int(t) for t in tokens[n_float:n_float + n_conn_int]])
               .reshape(n_elems, 4) - 1)
        
        # Split into per-variable arrays
        nodal_set_obj = set(nodal_idx)
        result = {}
        offset = 0
        
        for idx in sorted(nodal_idx + cell_idx):
            count = n_nodes if idx in nodal_set_obj else n_elems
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
    Extract summary statistics from Tecplot ASCII field data.
    
    Uses new_tecplot_reader for robust, efficient parsing.
    """
    
    def __init__(self, fvs_path: Path):
        """
        Initialize extractor.
        
        Args:
            fvs_path: Path to fvs.dat file
        """
        self.fvs_path = Path(fvs_path)
        import logging
        self.logger = logging.getLogger('FieldStatsExtractor')
    
    def extract_field_statistics(self) -> Dict[str, StatisticsSummary]:
        """
        Scan through fvs.dat and compute min/max/mean for each variable.
        
        Uses new_tecplot_reader for parsing.
        
        Returns:
            {'density': StatisticsSummary(...), 'temperature': StatisticsSummary(...), ...}
        """
        if not self.fvs_path.exists():
            raise FileNotFoundError(f'{self.fvs_path} not found')
        
        try:
            # Use new_tecplot_reader functions
            from new_tecplot_reader import split_tecplot_file, parse_tecplot_header, parse_tecplot_data, setup_logger
            
            logger = setup_logger('FieldStatsExtractor', verbose=False)
            
            # Split file
            result = split_tecplot_file(self.fvs_path, logger)
            if result is None:
                raise ValueError('Failed to split tecplot file')
            
            header_lines, data_lines, _ = result
            
            # Parse header
            header_meta = parse_tecplot_header(header_lines, logger)
            if header_meta is None:
                raise ValueError('Failed to parse header')
            
            # Parse data
            data_dict = parse_tecplot_data(data_lines, header_meta, logger)
            if data_dict is None:
                raise ValueError('Failed to parse data')
            
            # Compute statistics for each variable
            stats_dict = {}
            for varname, data_array in data_dict.items():
                if data_array.size > 0:
                    # Filter out NaNs for statistics
                    valid_data = data_array[~np.isnan(data_array)]
                    if valid_data.size > 0:
                        stats_dict[varname] = StatisticsSummary(
                            min=float(np.min(valid_data)),
                            max=float(np.max(valid_data)),
                            mean=float(np.mean(valid_data)),
                        )
                    else:
                        # All NaN
                        stats_dict[varname] = StatisticsSummary(
                            min=None,
                            max=None,
                            mean=None,
                        )
            
            logger.info(f'Extracted statistics for {len(stats_dict)} variables')
            return stats_dict
        
        except Exception as e:
            self.logger.warning(f'new_tecplot_reader failed: {e}; attempting fallback parsing')
            # Fallback to original implementation
            return self._extract_field_statistics_manual()
    
    def _extract_field_statistics_manual(self) -> Dict[str, StatisticsSummary]:
        """
        Fallback: original streaming parsing implementation.
        
        Returns:
            {'density': StatisticsSummary(...), ...}
        """
        with open(self.fvs_path) as f:
            lines = f.readlines()
        
        varnames = []
        hdr_end = 0
        
        for i, raw in enumerate(lines):
            s = raw.strip()
            su = s.upper()
            
            if su.startswith('VARIABLES'):
                rhs = s.split('=', 1)[1]
                varnames = [v.strip().strip('"').strip("'")
                           for v in rhs.split(',') if v.strip()]
            
            if su.startswith('SOLUTIONTIME'):
                hdr_end = i + 1
                break
        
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
    
    Extracts x and y coordinates, organizes into rectangular grids using make_col_to_grid_map,
    and calculates perpendicular distance from each node to the wall.
    """
    
    def __init__(self, fvs_path: Path, inner_layers: int = None, outer_layers: int = None):
        """
        Initialize reader.
        
        Args:
            fvs_path: Path to fvs.dat file
            inner_layers: Number of inner layer points (optional, can be inferred from grid)
            outer_layers: Number of outer layer points (optional)
        """
        self.fvs_path = Path(fvs_path)
        self.inner_layers = inner_layers
        self.outer_layers = outer_layers
    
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
        Extract x and y coordinate arrays from FVS data section using new_tecplot_reader.
        
        For 3D grids, uses N//2 split to extract only z=0 layer (first half).
        
        Args:
            n_nodes: Total number of nodes (from header, may include 3D extents)
            
        Returns:
            Tuple of (x_flat, y_flat) arrays, each of shape (n_nodes//2,) for 3D grids
        """
        if not self.fvs_path.exists():
            raise FileNotFoundError(f'{self.fvs_path} not found')
        
        print(f'\n  Reading FVS file: {self.fvs_path}...')
        
        try:
            # Use new_tecplot_reader functions for robust parsing
            from new_tecplot_reader import split_tecplot_file, parse_tecplot_header, parse_tecplot_data, setup_logger
            
            logger = setup_logger('FVSInnerDomainReader', verbose=False)
            
            # Split file into header and data sections
            result = split_tecplot_file(self.fvs_path, logger)
            if result is None:
                raise ValueError('Failed to split tecplot file')
            
            header_lines, data_lines, _ = result
            
            # Parse header
            header_meta = parse_tecplot_header(header_lines, logger)
            if header_meta is None:
                raise ValueError('Failed to parse tecplot header')
            
            # Parse data
            data_dict = parse_tecplot_data(data_lines, header_meta, logger)
            if data_dict is None:
                raise ValueError('Failed to parse tecplot data')
            
            # Extract x and y
            if 'x' not in data_dict or 'y' not in data_dict:
                raise ValueError('x or y variables not found in parsed data')
            
            x_full = data_dict['x']
            y_full = data_dict['y']
            
            # For 3D grids, use only z=0 layer (first N//2 entries)
            if x_full.size % 2 == 0:
                # Use first half (z=0 layer)
                half = x_full.size // 2
                x_flat = x_full[:half]
                y_flat = y_full[:half]
                print(f'  3D grid detected: extracting z=0 layer (first {half} of {x_full.size} nodes)')
            else:
                # Odd size, use all
                x_flat = x_full
                y_flat = y_full
                print(f'  Using all {x_full.size} nodes')
            
            print(f'  Extracted {len(x_flat)} x values')
            print(f'  Extracted {len(y_flat)} y values')
            print(f'  X range: [{x_flat.min():.6f}, {x_flat.max():.6f}]')
            print(f'  Y range: [{y_flat.min():.6e}, {y_flat.max():.6e}]')
            
            return x_flat, y_flat
        
        except Exception as e:
            print(f'  WARNING: new_tecplot_reader parsing failed ({e}), falling back to manual parsing')
            # Fallback to old manual parsing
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
            
            # For 3D grids, use only z=0 layer (first N//2 entries)
            if data_array.size % 2 == 0 and data_array.size >= 2 * n_nodes:
                # Likely a 3D grid; use first N//2 entries per coordinate
                half = n_nodes // 2
                x_flat = data_array[0:half]
                y_flat = data_array[n_nodes:n_nodes + half]
                print(f'  (Fallback) 3D grid: extracting z=0 layer (first {half} of {n_nodes} nodes)')
            else:
                # Use standard BLOCK format: all x, then all y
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
        Organize flat inner domain data into rectangular grid arrays using make_col_to_grid_map.
        
        Uses the centralized grid mapping from new_tecplot_reader to ensure
        consistent grid indexing. If layer information is available, uses make_col_to_grid_map()
        for proper 3-layer structure mapping. Otherwise, uses fallback manual organization.
        
        Args:
            x_flat: Flattened x coordinates (should be N nodes)
            y_flat: Flattened y coordinates (should be N nodes)
            n_x: Flowwise points
            n_y: Spanwise points
            dims: Dict from _calculate_grid_dimensions()
            
        Returns:
            Tuple of (x_grid, y_grid) arrays, each of shape (n_x, n_y)
        """
        from new_tecplot_reader import make_col_to_grid_map, setup_logger
        
        N = len(x_flat)
        logger = setup_logger('FVSGridOrganizer', verbose=False)
        
        # Initialize grids
        x_grid = np.zeros((n_x, n_y))
        y_grid = np.zeros((n_x, n_y))
        
        print(f'\n  Filling grid using make_col_to_grid_map...')
        
        # If layer information is available, use make_col_to_grid_map for structured mapping
        if self.inner_layers is not None and self.outer_layers is not None:
            # Use make_col_to_grid_map with proper layer structure
            map_to_grid, jmax = make_col_to_grid_map(
                N=N,
                E=0,  # Not used for nodal mapping
                flowwise_points=n_x,
                inner_layers=self.inner_layers,
                outer_layers=self.outer_layers,
                logger=logger
            )
            
            if map_to_grid is None:
                logger.warning('make_col_to_grid_map failed, falling back to manual organization')
                # Fall back to manual organization
                return self._organize_inner_domain_manual(x_flat, y_flat, n_x, n_y, dims)
            
            # Apply the mapping: for each flat index, place value at its (i, j) location
            for flat_idx in range(N):
                i, j = map_to_grid[flat_idx]
                if 0 <= i < n_x and 0 <= j < n_y:
                    x_grid[i, j] = x_flat[flat_idx]
                    y_grid[i, j] = y_flat[flat_idx]
        else:
            # Layer information not available, use fallback manual organization
            return self._organize_inner_domain_manual(x_flat, y_flat, n_x, n_y, dims)
        
        print(f'  Grid filled successfully')
        print(f'  X grid range: [{x_grid.min():.6f}, {x_grid.max():.6f}]')
        print(f'  Y grid range: [{y_grid.min():.6e}, {y_grid.max():.6e}]')
        
        return x_grid, y_grid
    
    def _organize_inner_domain_manual(self, x_flat: np.ndarray, y_flat: np.ndarray,
                                      n_x: int, n_y: int, dims: Dict) -> Tuple[np.ndarray, np.ndarray]:
        """
        Manual fallback for organizing grid when layer information is unavailable.
        
        Uses numpy slicing to map perimeter and interior data.
        
        Args:
            x_flat: Flattened x coordinates
            y_flat: Flattened y coordinates
            n_x: Flowwise points
            n_y: Spanwise points
            dims: Dict from _calculate_grid_dimensions()
            
        Returns:
            Tuple of (x_grid, y_grid) arrays, each of shape (n_x, n_y)
        """
        print(f'  Using fallback manual organization...')
        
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
        for j in range(1, n_y - 1):  # j = 1 to n_y-2
            layer_idx = (j - 1) * n_interior_per_layer
            # Reverse to match grid x ordering
            x_grid[1:n_x-1, j] = x_interior_flat[layer_idx:layer_idx + n_interior_per_layer][::-1]
            y_grid[1:n_x-1, j] = y_interior_flat[layer_idx:layer_idx + n_interior_per_layer][::-1]
        
        print(f'  Grid filled successfully (manual fallback)')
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

        # import pandas as pd
        # df = pd.DataFrame(x_grid)
        # df.to_excel('x.xlsx', index=False, header=False)

        # df = pd.DataFrame(y_grid)
        # df.to_excel('y.xlsx', index=False, header=False)

        # df = pd.DataFrame(distance_from_wall)
        # df.to_excel('d.xlsx', index=False, header=False)
        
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
    print("\n\n SHAPE \n\n")
    print(distance_from_wall.shape)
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

        nodes_per_wall_x[i] = vect_count

        # Diagnostics for a few indices and mismatches
        if i in samp_idx or vect_count <= 1:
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

# ══════════════════════════════════════════════════════════════════════════════
# TECPLOT GRID READER (Full file parsing with robustness)
# ══════════════════════════════════════════════════════════════════════════════

class TecplotGridReader:
    """
    Read full Tecplot ASCII file and extract coordinate grids.
    
    Internally calls refactored functions from new_tecplot_reader module.
    Follows pattern of CaseSeedReader: returns empty/None on error, no exceptions raised.
    
    Assumptions:
      - 2-layer grid structure (inner, outer)
      - First N//2 nodal entries correspond to z=0 layer
      - Requires case_seed.yaml to read grid sizing parameters
    """
    
    def __init__(self, fvs_path: Path, case_seed_path: Path, verbose: bool = False):
        """
        Initialize reader.
        
        Args:
            fvs_path: Path to fvs.dat Tecplot file
            case_seed_path: Path to case_seed.yaml for grid sizing
            verbose: Enable debug logging
        """
        self.fvs_path = Path(fvs_path)
        self.case_seed_path = Path(case_seed_path)
        self.verbose = verbose
        # Lazy import to avoid circular dependencies
        import logging
        self.logger = logging.getLogger('TecplotGridReader')
        if verbose:
            self.logger.setLevel(logging.DEBUG)
        else:
            self.logger.setLevel(logging.WARNING)
    
    def read_grids(self) -> Dict[str, Any]:
        """
        Read FVS file and extract x, y, z coordinate grids.
        
        Returns:
            Dict with keys:
                'x_grid': (flowwise_points, jmax) array of x coordinates
                'y_grid': (flowwise_points, jmax) array of y coordinates
                'z_grid': (flowwise_points, jmax) array of z coordinates
                'flowwise_points': flowwise dimension
                'jmax': spanwise dimension
                'varnames': list of all variable names from header
                'nodal_entries': count of nodal variables
                'cellcentered_entries': count of cell-centered variables
            
            Returns empty dict {} on failure (no exceptions raised)
        """
        try:
            # Import refactored functions
            from new_tecplot_reader import (
                split_tecplot_file, parse_tecplot_header, parse_tecplot_data,
                map_nodal_vars_to_grid, setup_logger
            )
            
            logger = setup_logger('TecplotGridReader', self.verbose)
            
            # Validate input files
            if not self.fvs_path.exists():
                logger.error(f'FVS file not found: {self.fvs_path}')
                return {}
            if not self.case_seed_path.exists():
                logger.error(f'Case seed file not found: {self.case_seed_path}')
                return {}
            
            # Read grid sizing from case_seed.yaml
            seed_reader = CaseSeedReader(self.case_seed_path)
            grid_sizing = seed_reader.read_grid_sizing()
            
            flowwise_points = grid_sizing.get('flowwise_points')
            inner_layers = grid_sizing.get('inner_layers')
            outer_layers = grid_sizing.get('outer_layers')
            
            if not all([flowwise_points, inner_layers, outer_layers]):
                logger.error('Could not read all required grid sizing parameters from case_seed')
                return {}
            
            # Split tecplot file
            result = split_tecplot_file(self.fvs_path, logger)
            if result is None:
                logger.error('Failed to split tecplot file')
                return {}
            
            header_lines, data_lines, conn_lines = result
            
            # Parse header
            header_meta = parse_tecplot_header(header_lines, logger)
            if header_meta is None:
                logger.error('Failed to parse header')
                return {}
            
            # Parse data
            data_dict = parse_tecplot_data(data_lines, header_meta, logger)
            if data_dict is None:
                logger.error('Failed to parse data')
                return {}
            
            # Map to grids
            grids = map_nodal_vars_to_grid(
                data_dict, header_meta,
                int(flowwise_points), int(inner_layers),
                int(outer_layers),
                logger=logger
            )
            
            if grids[0] is None:
                logger.error('Failed to map nodal variables to grid')
                return {}
            
            x_grid, y_grid, z_grid = grids
            
            # Compute jmax from grids
            jmax = x_grid.shape[1] if x_grid.size > 0 else 0
            
            logger.info(f'Successfully read grids: {x_grid.shape}')
            
            return {
                'x_grid': x_grid,
                'y_grid': y_grid,
                'z_grid': z_grid,
                'flowwise_points': int(flowwise_points),
                'jmax': jmax,
                'varnames': header_meta.get('varnames', []),
                'nodal_entries': header_meta.get('nodal_entries', 0),
                'cellcentered_entries': header_meta.get('cellcentered_entries', 0),
            }
        
        except Exception as e:
            logger = logging.getLogger('TecplotGridReader')
            logger.error(f'Unexpected error reading grids: {e}')
            return {}
    
    def read_field_statistics(self) -> Dict[str, StatisticsSummary]:
        """
        Extract min/max/mean statistics for all field variables.
        
        Returns:
            Dict mapping variable name → StatisticsSummary
            Returns empty dict {} on failure
        """
        try:
            from new_tecplot_reader import split_tecplot_file, parse_tecplot_header, parse_tecplot_data, setup_logger
            
            logger = setup_logger('TecplotGridReader', self.verbose)
            
            if not self.fvs_path.exists():
                logger.error(f'FVS file not found: {self.fvs_path}')
                return {}
            
            # Split and parse
            result = split_tecplot_file(self.fvs_path, logger)
            if result is None:
                return {}
            
            header_lines, data_lines, _ = result
            header_meta = parse_tecplot_header(header_lines, logger)
            if header_meta is None:
                return {}
            
            data_dict = parse_tecplot_data(data_lines, header_meta, logger)
            if data_dict is None:
                return {}
            
            # Compute statistics
            stats_dict = {}
            for varname, data_array in data_dict.items():
                if data_array.size > 0:
                    stats_dict[varname] = StatisticsSummary(
                        min=float(np.nanmin(data_array)),
                        max=float(np.nanmax(data_array)),
                        mean=float(np.nanmean(data_array)),
                    )
            
            return stats_dict
        
        except Exception as e:
            logger = logging.getLogger('TecplotGridReader')
            logger.error(f'Error reading field statistics: {e}')
            return {}
    
    def read_cell_centered_variables(self) -> Dict[str, np.ndarray]:
        """
        Extract cell-centered flowfield variables and map to 2D grids.
        
        Reads the FVS file, identifies cell-centered variables (skip first nodal_entries),
        reshapes them to 2D cell-centered grids, and returns as dict.
        
        Returns:
            Dict mapping variable name → 2D cell-centered grid array
            Shape: (flowwise_points - 1, jmax_cell) for each variable
            Returns empty dict {} on failure (no exceptions raised)
        """
        try:
            from new_tecplot_reader import (
                split_tecplot_file, parse_tecplot_header, parse_tecplot_data,
                make_col_to_cellcenter_map, apply_cell_map, setup_logger
            )
            
            logger = setup_logger('TecplotGridReader', self.verbose)
            
            # Validate input files
            if not self.fvs_path.exists():
                logger.error(f'FVS file not found: {self.fvs_path}')
                return {}
            if not self.case_seed_path.exists():
                logger.error(f'Case seed file not found: {self.case_seed_path}')
                return {}
            
            # Read grid sizing from case_seed.yaml
            seed_reader = CaseSeedReader(self.case_seed_path)
            grid_sizing = seed_reader.read_grid_sizing()
            
            flowwise_points = grid_sizing.get('flowwise_points')
            inner_layers = grid_sizing.get('inner_layers')
            outer_layers = grid_sizing.get('outer_layers')
            
            if not all([flowwise_points, inner_layers, outer_layers]):
                logger.error('Could not read all required grid sizing parameters from case_seed')
                return {}
            
            # Split tecplot file
            result = split_tecplot_file(self.fvs_path, logger)
            if result is None:
                logger.error('Failed to split tecplot file')
                return {}
            
            header_lines, data_lines, _ = result
            
            # Parse header
            header_meta = parse_tecplot_header(header_lines, logger)
            if header_meta is None:
                logger.error('Failed to parse header')
                return {}
            
            # Parse data
            data_dict = parse_tecplot_data(data_lines, header_meta, logger)
            if data_dict is None:
                logger.error('Failed to parse data')
                return {}
            
            # Get counts
            varnames = header_meta.get('varnames', [])
            nodal_entries = header_meta.get('nodal_entries', 0)
            cellcentered_entries = header_meta.get('cellcentered_entries', 0)
            N = header_meta.get('N')
            E = header_meta.get('E')
            
            if not cellcentered_entries or E is None:
                logger.warning('No cell-centered variables found or E not in header')
                return {}
            
            E = int(E)
            
            # Create cell-centered grid mapping
            map_to_cells, jmax_cell = make_col_to_cellcenter_map(
                N, E,
                int(flowwise_points), int(inner_layers),
                int(outer_layers),
                logger=logger
            )
            
            if map_to_cells is None:
                logger.error('Failed to create cell-centered grid mapping')
                return {}
            
            # Extract and reshape cell-centered variables
            cell_grids = {}
            cell_grid_shape = (int(flowwise_points) - 1, jmax_cell)
            
            for var_idx in range(nodal_entries, len(varnames)):
                varname = varnames[var_idx]
                if varname not in data_dict:
                    logger.warning(f'Cell-centered variable {varname} not in data_dict')
                    continue
                
                var_data = data_dict[varname]
                grid = apply_cell_map(map_to_cells, var_data, cell_grid_shape, logger)
                
                if grid is not None:
                    cell_grids[varname] = grid
                    logger.debug(f'Mapped cell-centered variable {varname} to shape {grid.shape}')
                else:
                    logger.warning(f'Failed to map cell-centered variable {varname}')
            
            if cell_grids:
                logger.info(f'Successfully extracted {len(cell_grids)} cell-centered variables')
            else:
                logger.warning('No cell-centered variables could be extracted')
            
            return cell_grids
        
        except Exception as e:
            logger = logging.getLogger('TecplotGridReader')
            logger.error(f'Unexpected error reading cell-centered variables: {e}')
            return {}


# ══════════════════════════════════════════════════════════════════════════════
# TECPLOT EXCEL EXPORTER
# ══════════════════════════════════════════════════════════════════════════════

class TecplotExcelExporter:
    """
    Export coordinate grids and field data to Excel workbook.
    
    Creates sheets for nodal and cell-centered x/y/z coordinates,
    plus per-variable cell-centered data sheets.
    
    Follows pattern: logs errors, returns bool on failure, no exceptions raised.
    """
    
    def __init__(self, output_dir: Path, verbose: bool = False):
        """
        Initialize exporter.
        
        Args:
            output_dir: Directory to write Excel files
            verbose: Enable debug logging
        """
        self.output_dir = Path(output_dir)
        self.verbose = verbose
        import logging
        self.logger = logging.getLogger('TecplotExcelExporter')
        if verbose:
            self.logger.setLevel(logging.DEBUG)
        else:
            self.logger.setLevel(logging.WARNING)
    
    def export_grids(
        self,
        grids_dict: Dict[str, np.ndarray],
        case_seed_path: Path,
        cell_variables: Optional[Dict[str, np.ndarray]] = None
    ) -> bool:
        """
        Export nodal grids and cell-centered data to Excel.
        
        Args:
            grids_dict: Dict with 'x_grid', 'y_grid', 'z_grid' (all required)
                       Also expects 'flowwise_points', 'jmax'
            case_seed_path: Path to case_seed.yaml (for grid sizing in cell mapping)
            cell_variables: Optional dict of cell-centered field variables {name: array}
            
        Returns:
            True on success, False on failure
        """
        try:
            import pandas as pd
            
            # Validate inputs
            required = {'x_grid', 'y_grid', 'z_grid', 'flowwise_points', 'jmax'}
            if not all(k in grids_dict for k in required):
                self.logger.error(f'Missing required keys in grids_dict: {required}')
                return False
            
            x_grid = grids_dict['x_grid']
            y_grid = grids_dict['y_grid']
            z_grid = grids_dict['z_grid']
            flowwise_points = int(grids_dict['flowwise_points'])
            jmax = int(grids_dict['jmax'])
            
            if x_grid.shape != (flowwise_points, jmax):
                self.logger.error(f'Grid shape mismatch: expected ({flowwise_points}, {jmax}), got {x_grid.shape}')
                return False
            
            # Create output file
            self.output_dir.mkdir(parents=True, exist_ok=True)
            output_file = self.output_dir / 'fvs_grids.xlsx'
            
            self.logger.info(f'Writing Excel to: {output_file}')
            
            # Compute cell-centered grids
            from new_tecplot_reader import compute_cell_centers
            x_cc, y_cc, z_cc = compute_cell_centers(x_grid, y_grid, z_grid, self.logger)
            
            if x_cc is None:
                self.logger.warning('Cell-centered computation failed; will skip cell-centered sheets')
                x_cc = np.full((max(0, flowwise_points - 1), max(0, jmax - 1)), np.nan)
                y_cc = np.full_like(x_cc, np.nan)
                z_cc = np.full_like(x_cc, np.nan)
            
            # Write Excel
            with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
                # Nodal coordinates
                pd.DataFrame(x_grid).to_excel(writer, sheet_name='x_nodal', index=False, header=False)
                pd.DataFrame(y_grid).to_excel(writer, sheet_name='y_nodal', index=False, header=False)
                pd.DataFrame(z_grid).to_excel(writer, sheet_name='z_nodal', index=False, header=False)
                
                # Cell-centered coordinates
                pd.DataFrame(x_cc).to_excel(writer, sheet_name='x_cc', index=False, header=False)
                pd.DataFrame(y_cc).to_excel(writer, sheet_name='y_cc', index=False, header=False)
                pd.DataFrame(z_cc).to_excel(writer, sheet_name='z_cc', index=False, header=False)
                
                # Cell-centered variables (if provided)
                if cell_variables:
                    for var_name, var_data in cell_variables.items():
                        try:
                            pd.DataFrame(var_data).to_excel(
                                writer, sheet_name=f'{var_name}_cc',
                                index=False, header=False
                            )
                        except Exception as e:
                            self.logger.warning(f'Could not write cell variable {var_name}: {e}')
            
            self.logger.info('Excel export successful')
            return True
        
        except Exception as e:
            self.logger.error(f'Excel export failed: {e}')
            return False

