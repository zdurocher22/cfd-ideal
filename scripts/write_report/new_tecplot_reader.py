"""
new_tecplot_reader.py

Robust parser for Tecplot ASCII files (.dat) with full grid extraction and Excel export.
Uses logging for error handling; no exceptions raised in parsing functions.

Grid Structure Assumptions:
  - 2-layer structure: inner (wall-to-shock) → outer (shock to domain boundary)
  - Layer overlap: 1 node (affects jmax calculation)
  - z=0 layer contains first N//2 nodal entries (configurable via half_split parameter)
  - Nodal and cell-centered variables separated by VARLOCATION header directive

Module Constants:
  LAYER_REGIONS: List of region names in order (inner, outer)
  NUM_REGIONS: Number of regions (always 2 for this structure)
  LAYER_OVERLAP: Overlap between consecutive layers in node count
"""

import logging
import re
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ═════════════════════════════════════════════════════════════════════════════
# MODULE CONSTANTS
# ═════════════════════════════════════════════════════════════════════════════

# Grid structure: 2-layer system (inner: wall-to-shock, outer: shock-to-domain-boundary)
LAYER_REGIONS = ['inner', 'outer']
NUM_REGIONS = len(LAYER_REGIONS)
LAYER_OVERLAP = 1  # Nodes overlap between consecutive layers

# ═════════════════════════════════════════════════════════════════════════════
# LOGGING SETUP
# ═════════════════════════════════════════════════════════════════════════════

def setup_logger(name: str, verbose: bool = False) -> logging.Logger:
    """
    Configure logger for tecplot parsing.
    
    Args:
        name: Logger name
        verbose: If True, use DEBUG level; otherwise WARNING
        
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        level = logging.DEBUG if verbose else logging.WARNING
        logger.setLevel(level)
        formatter = logging.Formatter(
            fmt='%(levelname)s: %(message)s'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


# ═════════════════════════════════════════════════════════════════════════════
# VALIDATION HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def _validate_grid_shape(
    grid: np.ndarray,
    expected_shape: Optional[Tuple[int, int]] = None,
    name: str = 'grid',
    logger: Optional[logging.Logger] = None
) -> bool:
    """
    Validate grid shape, NaN ratio, and finite values.
    
    Args:
        grid: Grid array to validate
        expected_shape: Expected shape tuple (ni, nj) or None to skip shape check
        name: Grid name for logging
        logger: Logger instance
        
    Returns:
        True if grid is valid, False otherwise
    """
    if logger is None:
        logger = logging.getLogger('tecplot')
    
    if grid is None or grid.size == 0:
        logger.warning(f'{name} is empty or None')
        return False
    
    if expected_shape and grid.shape != expected_shape:
        logger.warning(
            f'{name} shape mismatch: expected {expected_shape}, got {grid.shape}'
        )
        return False
    
    nan_count = np.isnan(grid).sum()
    nan_ratio = nan_count / grid.size if grid.size > 0 else 0
    
    if nan_ratio > 0.05:
        logger.warning(f'{name} has {nan_ratio*100:.1f}% NaN values (threshold 5%)')
        return False
    
    finite_count = np.isfinite(grid).sum()
    if finite_count == 0:
        logger.warning(f'{name} has no finite values')
        return False
    
    return True


# ═════════════════════════════════════════════════════════════════════════════
# HEADER PARSING
# ═════════════════════════════════════════════════════════════════════════════

def parse_tecplot_header(
    lines: List[str],
    logger: Optional[logging.Logger] = None
) -> Optional[Dict[str, Optional[object]]]:
    """
    Parse Tecplot ASCII file header (first ~4 lines).
    
    Returns dict with keys: varnames, N, E, ZONETYPE, DATAPACKING, VARLOCATION,
    nodal_entries, cellcentered_entries, header_end.
    
    Returns None if required fields (N, E, varnames) not found.
    
    Args:
        lines: Header lines (typically first 4-10 lines)
        logger: Logger instance
        
    Returns:
        Dict with header metadata, or None on validation failure
    """
    if logger is None:
        logger = logging.getLogger('tecplot')
    
    varnames: List[str] = []
    zone_meta: Dict[str, Optional[object]] = {
        'N': None,
        'E': None,
        'ZONETYPE': None,
        'DATAPACKING': None,
        'VARLOCATION': None,
        'nodal_entries': 0,
        'cellcentered_entries': 0,
        'header_end': 0,
    }

    def parse_varlist(rhs: str) -> List[str]:
        """Parse VARIABLES line into list of variable names."""
        raw = rhs.strip()
        if raw.startswith('='):
            raw = raw[1:]
        raw = raw.strip()
        return [v.strip().strip('"').strip("'") for v in raw.split(',') if v.strip()]

    def parse_zone_attributes(text: str) -> None:
        """Extract N, E, ZONETYPE, DATAPACKING, VARLOCATION from ZONE line."""
        n_match = re.search(r'\bN\s*=\s*(\d+)', text, re.IGNORECASE)
        e_match = re.search(r'\bE\s*=\s*(\d+)', text, re.IGNORECASE)
        if n_match:
            zone_meta['N'] = int(n_match.group(1))
        if e_match:
            zone_meta['E'] = int(e_match.group(1))

        ztype_match = re.search(r'\bZONETYPE\s*=\s*([A-Za-z0-9_"]+)', text, re.IGNORECASE)
        if ztype_match:
            zone_meta['ZONETYPE'] = ztype_match.group(1).strip('"').strip("'")

        dp_match = re.search(r'\bDATAPACKING\s*=\s*([A-Za-z0-9_"]+)', text, re.IGNORECASE)
        if dp_match:
            zone_meta['DATAPACKING'] = dp_match.group(1).strip('"').strip("'")

        vloc_match = re.search(r'\bVARLOCATION\s*=\s*\((.+)\)', text, re.IGNORECASE)
        if vloc_match:
            zone_meta['VARLOCATION'] = vloc_match.group(1).strip()

    def parse_varlocation(vloc_text: str) -> None:
        """Parse VARLOCATION to count nodal vs cell-centered entries."""
        nodal = 0
        cell = 0
        for m in re.finditer(r'\[(\d+)(?:-(\d+))?\]\s*=\s*([A-Za-z]+)', vloc_text):
            lo = int(m.group(1))
            hi = int(m.group(2)) if m.group(2) else lo
            count = hi - lo + 1
            kind = m.group(3).upper()
            if 'NODAL' in kind:
                nodal += count
            elif 'CELLCENTERED' in kind or 'CELL CENTERED' in kind:
                cell += count
        zone_meta['nodal_entries'] = nodal
        zone_meta['cellcentered_entries'] = cell

    try:
        for i, raw in enumerate(lines):
            line = raw.strip()
            upper = line.upper()

            if not line:
                continue

            if upper.startswith('VARIABLES'):
                rhs = line.split('=', 1)[1] if '=' in line else ''
                varnames = parse_varlist(rhs)

            elif upper.startswith('ZONE'):
                parse_zone_attributes(line)
                if 'VARLOCATION' in line.upper():
                    vloc_text = re.search(r'VARLOCATION\s*=\s*(.*)', line, re.IGNORECASE)
                    if vloc_text:
                        parse_varlocation(vloc_text.group(1))

            elif upper.startswith('ZONETYPE'):
                ztype = line.split('=', 1)[1].strip()
                zone_meta['ZONETYPE'] = ztype.strip('"').strip("'")

            elif upper.startswith('DATAPACKING'):
                dp = line.split('=', 1)[1].strip()
                zone_meta['DATAPACKING'] = dp.strip('"').strip("'")

            elif upper.startswith('VARLOCATION'):
                vloc_text = line.split('=', 1)[1].strip()
                parse_varlocation(vloc_text)

            elif upper.startswith('SOLUTIONTIME'):
                zone_meta['header_end'] = i + 1
                break

        if zone_meta['VARLOCATION'] and zone_meta['nodal_entries'] == 0:
            parse_varlocation(zone_meta['VARLOCATION'])

        if varnames and zone_meta['nodal_entries'] == 0 and zone_meta['cellcentered_entries'] == 0:
            # Fallback: assume first 3 are nodal, rest are cell-centered
            zone_meta['nodal_entries'] = min(3, len(varnames))
            zone_meta['cellcentered_entries'] = max(0, len(varnames) - zone_meta['nodal_entries'])
            logger.info(
                f'No VARLOCATION found; assuming first {zone_meta["nodal_entries"]} '
                f'vars nodal, remaining {zone_meta["cellcentered_entries"]} cell-centered'
            )

    except Exception as e:
        logger.error(f'Exception during header parsing: {e}')
        return None

    # Validate required fields
    if not varnames:
        logger.warning('Header parsing: no variable names found')
        return None
    if zone_meta['N'] is None or zone_meta['E'] is None:
        logger.warning('Header parsing: N or E not found')
        return None
    if zone_meta['nodal_entries'] is None or zone_meta['cellcentered_entries'] is None:
        logger.warning('Header parsing: nodal/cellcentered entry counts not found')
        return None

    return {
        'varnames': varnames,
        'N': zone_meta['N'],
        'E': zone_meta['E'],
        'nodal_entries': zone_meta['nodal_entries'],
        'cellcentered_entries': zone_meta['cellcentered_entries'],
        'ZONETYPE': zone_meta['ZONETYPE'],
        'DATAPACKING': zone_meta['DATAPACKING'],
        'VARLOCATION': zone_meta['VARLOCATION'],
        'header_end': zone_meta['header_end'],
    }


# ═════════════════════════════════════════════════════════════════════════════
# FILE SPLITTING
# ═════════════════════════════════════════════════════════════════════════════

def split_tecplot_file(
    fvs_path: Path,
    logger: Optional[logging.Logger] = None
) -> Optional[Tuple[List[str], List[str], List[str]]]:
    """
    Split a Tecplot ASCII file into header, data, and connectivity sections.

    Args:
        fvs_path: Path to the Tecplot file.
        logger: Logger instance

    Returns:
        Tuple of (header_lines, data_lines, connectivity_lines), or None on failure.
    """
    if logger is None:
        logger = logging.getLogger('tecplot')
    
    try:
        fvs_path = Path(fvs_path)
        if not fvs_path.exists():
            logger.error(f'File not found: {fvs_path}')
            return None

        with open(fvs_path, 'r') as f:
            lines = [line.rstrip('\n') for line in f]

        if len(lines) < 4:
            logger.error(f'File must contain at least 4 header lines, got {len(lines)}')
            return None

        header_lines = lines[:4]
        header_meta = parse_tecplot_header(header_lines, logger)
        
        if header_meta is None:
            logger.error('Header validation failed')
            return None

        N = header_meta.get('N')
        E = header_meta.get('E')
        nodal_entries = header_meta.get('nodal_entries', 0)
        cellcentered_entries = header_meta.get('cellcentered_entries', 0)

        # Validate after extraction
        try:
            N = int(N) if N is not None else None
            E = int(E) if E is not None else None
            nodal_entries = int(nodal_entries) if nodal_entries else 0
            cellcentered_entries = int(cellcentered_entries) if cellcentered_entries else 0
        except (ValueError, TypeError) as e:
            logger.error(f'Invalid N/E/entry counts: {e}')
            return None

        if N is None or E is None or N <= 0 or E <= 0:
            logger.error(f'Invalid N={N} or E={E} (must be positive)')
            return None
        if nodal_entries is None or cellcentered_entries is None:
            logger.error('Invalid nodal/cellcentered entry counts')
            return None

        nodal_length = N * nodal_entries
        cellcentered_length = E * cellcentered_entries
        data_length = nodal_length + cellcentered_length

        data_start = 4
        data_end = data_start + data_length

        if len(lines) < data_end:
            logger.error(
                f'File appears truncated: expected {data_length} data lines, '
                f'but only found {len(lines) - data_start}'
            )
            return None

        data_lines = lines[data_start:data_end]
        connectivity_lines = lines[data_end:]

        logger.debug(f'File split: {len(header_lines)} header, {len(data_lines)} data, {len(connectivity_lines)} connectivity')
        return header_lines, data_lines, connectivity_lines

    except Exception as e:
        logger.error(f'Error splitting file: {e}')
        return None


# ═════════════════════════════════════════════════════════════════════════════
# DATA PARSING
# ═════════════════════════════════════════════════════════════════════════════

def parse_tecplot_data(
    data_lines: List[str],
    header_meta: Dict[str, Optional[object]],
    logger: Optional[logging.Logger] = None
) -> Optional[Dict[str, np.ndarray]]:
    """
    Parse the Tecplot data block into named variable arrays.

    Args:
        data_lines: lines containing only the numeric data values.
        header_meta: header metadata from parse_tecplot_header.
        logger: Logger instance

    Returns:
        Dict mapping variable names to numpy arrays, or None on failure.
    """
    if logger is None:
        logger = logging.getLogger('tecplot')
    
    try:
        varnames = header_meta.get('varnames', [])
        N = header_meta.get('N')
        E = header_meta.get('E')
        nodal_entries = header_meta.get('nodal_entries', 0)
        cellcentered_entries = header_meta.get('cellcentered_entries', 0)

        if N is None or E is None:
            logger.error('Header metadata missing N or E')
            return None

        try:
            N = int(N)
            E = int(E)
            nodal_entries = int(nodal_entries)
            cellcentered_entries = int(cellcentered_entries)
        except (ValueError, TypeError) as e:
            logger.error(f'Cannot convert N/E/entries to int: {e}')
            return None

        total_vars = len(varnames)
        if total_vars != nodal_entries + cellcentered_entries:
            logger.error(
                f'Variable count mismatch: {total_vars} vars != '
                f'{nodal_entries} nodal + {cellcentered_entries} cell-centered'
            )
            return None

        data_tokens = np.array([float(token) for token in ' '.join(data_lines).split()])

        nodal_length = N * nodal_entries
        cellcentered_length = E * cellcentered_entries
        expected_length = nodal_length + cellcentered_length

        if data_tokens.size != expected_length:
            logger.error(
                f'Data length mismatch: expected {expected_length}, got {data_tokens.size}'
            )
            return None

        result: Dict[str, np.ndarray] = {}
        index = 0

        # Extract nodal variables
        for varname in varnames[:nodal_entries]:
            count = N
            result[varname] = data_tokens[index:index + count].copy()
            index += count

        # Extract cell-centered variables
        for varname in varnames[nodal_entries:]:
            count = E
            result[varname] = data_tokens[index:index + count].copy()
            index += count

        logger.debug(f'Parsed {len(result)} variables')
        return result

    except Exception as e:
        logger.error(f'Error parsing data: {e}')
        return None


# ═════════════════════════════════════════════════════════════════════════════
# GRID MAPPING
# ═════════════════════════════════════════════════════════════════════════════

def make_col_to_grid_map(
    N: int,
    E: int,
    flowwise_points: int,
    inner_layers: int,
    outer_layers: int,
    logger: Optional[logging.Logger] = None
) -> Optional[Tuple[np.ndarray, int]]:
    """
    Create mapping from column data to 2D grid for 2-layer structure.
    
    Returns:
        (map_to_grid, jmax) or (None, None) on failure
    """
    if logger is None:
        logger = logging.getLogger('tecplot')
    
    try:
        # Validate inputs
        if any(x <= 0 for x in [inner_layers, outer_layers, flowwise_points]):
            logger.error(
                f'Invalid layer counts: inner={inner_layers}, '
                f'outer={outer_layers}, flowwise={flowwise_points}'
            )
            return None, None

        jmax = inner_layers + outer_layers - (NUM_REGIONS - 1)

        if jmax <= 0:
            logger.error(f'Computed jmax={jmax} is invalid (non-positive)')
            return None, None

        map_to_grid = np.zeros((N, 2), dtype=int)
        row = 0

        # Inner layer perimeter (wall to shock)
        for i in range(flowwise_points):
            map_to_grid[row, :] = (flowwise_points - i - 1, 0)
            row += 1

        for i in range(inner_layers - 2):
            map_to_grid[row, :] = (0, 1 + i)
            row += 1

        for i in range(flowwise_points):
            map_to_grid[row, :] = (i, inner_layers - 1)
            row += 1

        for i in range(inner_layers - 2):
            map_to_grid[row, :] = (flowwise_points - 1, inner_layers - 2 - i)
            row += 1

        # Inner layer interior
        for j in range(inner_layers - 2):
            for i in range(flowwise_points - 2):
                map_to_grid[row, :] = (flowwise_points - 2 - i, 1 + j)
                row += 1

        # Outer layer perimeter (shock to domain boundary)
        for i in range(outer_layers - 2):
            map_to_grid[row, :] = (0, inner_layers + i)
            row += 1

        for i in range(flowwise_points):
            map_to_grid[row, :] = (i, inner_layers - 1 + outer_layers - 1)
            row += 1

        for i in range(outer_layers - 2):
            map_to_grid[row, :] = (flowwise_points - 1, inner_layers - 1 + outer_layers - 2 - i)
            row += 1

        # Outer layer interior
        for j in range(outer_layers - 2):
            for i in range(flowwise_points - 2):
                map_to_grid[row, :] = (flowwise_points - 2 - i, inner_layers + j)
                row += 1

        if row != N:
            logger.error(f'Row count mismatch: mapped {row} rows but N={N}')
            return None, None

        logger.debug(f'Grid map created: {N} nodes → ({flowwise_points}, {jmax})')
        return map_to_grid, jmax

    except Exception as e:
        logger.error(f'Error creating grid map: {e}')
        return None, None


def make_col_to_cellcenter_map(
    N: int,
    E: int,
    flowwise_points: int,
    inner_layers: int,
    outer_layers: int,
    logger: Optional[logging.Logger] = None
) -> Optional[Tuple[np.ndarray, int]]:
    """
    Create mapping from column data to 2D cell-centered grid for 2-layer structure.
    
    Cell-centered grids are (flowwise_points - 1) × (jmax_nodal - 1).
    
    Returns:
        (map_to_grid, jmax) or (None, None) on failure
    """
    if logger is None:
        logger = logging.getLogger('tecplot')
    
    try:
        # Validate inputs
        if any(x <= 0 for x in [inner_layers, outer_layers, flowwise_points]):
            logger.error(
                f'Invalid layer counts: inner={inner_layers}, '
                f'outer={outer_layers}, flowwise={flowwise_points}'
            )
            return None, None

        # Nodal jmax
        jmax_nodal = inner_layers + outer_layers - (NUM_REGIONS - 1)
        
        # Cell-centered jmax = jmax_nodal - 1
        jmax = jmax_nodal - 1

        if jmax <= 0:
            logger.error(f'Computed jmax={jmax} is invalid (non-positive)')
            return None, None

        map_to_grid = np.zeros((E, 2), dtype=int)
        row = 0

        # Map cells: (flowwise_points - 1) × (jmax_nodal - 1)
        for j in range(jmax):
            for i in range(flowwise_points - 1):
                map_to_grid[row, :] = (i, j)
                row += 1

        if row != E:
            logger.error(f'Row count mismatch: mapped {row} rows but E={E}')
            return None, None

        logger.debug(f'Cell-centered map created: {E} cells → ({flowwise_points - 1}, {jmax})')
        return map_to_grid, jmax

    except Exception as e:
        logger.error(f'Error creating cell-centered map: {e}')
        return None, None


# ═════════════════════════════════════════════════════════════════════════════
# NODAL GRID MAPPING
# ═════════════════════════════════════════════════════════════════════════════

def map_nodal_vars_to_grid(
    data_dict: Dict[str, np.ndarray],
    header_meta: Dict[str, Optional[object]],
    flowwise_points: int,
    inner_layers: int,
    outer_layers: int,
    x_name: Optional[str] = None,
    y_name: Optional[str] = None,
    z_name: Optional[str] = None,
    half_split: Optional[int] = None,
    logger: Optional[logging.Logger] = None
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Build 2D x, y, z grids from parsed nodal arrays using the column->grid mapping for 2-layer structure.
    
    Assumptions:
      - First half_split entries (or N//2 if not specified) correspond to z=0 layer
      - This assumption is specific to 3D grids where z=0 is the mirror plane
    
    Args:
        data_dict: Parsed variable data
        header_meta: Header metadata
        flowwise_points: Grid flowwise dimension
        inner_layers: Inner layer count
        outer_layers: Outer layer count
        x_name: Override x variable name
        y_name: Override y variable name
        z_name: Override z variable name
        half_split: Override N//2 split (default uses N//2)
        logger: Logger instance

    Returns:
        Tuple of (x_grid, y_grid, z_grid) or (None, None, None) on failure
    """
    if logger is None:
        logger = logging.getLogger('tecplot')
    
    try:
        N = header_meta.get('N')
        nodal_entries = header_meta.get('nodal_entries', 0)

        try:
            N = int(N) if N is not None else None
            nodal_entries = int(nodal_entries)
        except (ValueError, TypeError) as e:
            logger.error(f'Cannot convert N/nodal_entries to int: {e}')
            return None, None, None

        if N is None or N <= 0:
            logger.error(f'Invalid N={N}')
            return None, None, None

        if N % 2 != 0:
            logger.error(f'N={N} is odd; cannot split into two equal halves for z=0 layer')
            return None, None, None

        # Pick x, y, z variable names
        varnames = header_meta.get('varnames', [])[:nodal_entries]
        lname = [v.lower() for v in varnames]

        def pick(name, default_idx):
            if name in lname:
                return varnames[lname.index(name)]
            if default_idx < len(varnames):
                return varnames[default_idx]
            return None

        x_name_final = x_name or pick('x', 0)
        y_name_final = y_name or pick('y', 1)
        z_name_final = z_name or pick('z', 2)

        if x_name_final is None or y_name_final is None:
            logger.error(f'Could not determine x/y variable names; x={x_name_final}, y={y_name_final}')
            return None, None, None

        if x_name_final not in data_dict or y_name_final not in data_dict:
            logger.error(f'Variables {x_name_final} or {y_name_final} not in data dict')
            return None, None, None

        x_flat = data_dict[x_name_final]
        y_flat = data_dict[y_name_final]
        z_flat = data_dict[z_name_final] if (z_name_final and z_name_final in data_dict) else np.full(x_flat.shape, np.nan)

        # Use half_split parameter or default to N//2 (for z=0 layer in 3D grids)
        half = half_split if half_split is not None else N // 2
        
        try:
            map_to_grid, jmax = make_col_to_grid_map(
                half, int(header_meta.get('E', 0)), flowwise_points, inner_layers, outer_layers, logger
            )
            if map_to_grid is None:
                return None, None, None
        except Exception as e:
            logger.error(f'Error making grid map: {e}')
            return None, None, None

        x_grid = np.full((flowwise_points, jmax), np.nan)
        y_grid = np.full((flowwise_points, jmax), np.nan)
        z_grid = np.full((flowwise_points, jmax), np.nan)

        if half <= 0 or half > N:
            logger.error(f'Invalid half_split={half} for N={N}')
            return None, None, None

        if x_flat.size < half or y_flat.size < half:
            logger.error(f'Data arrays too short: x.size={x_flat.size}, y.size={y_flat.size}, need {half}')
            return None, None, None

        for k in range(half):
            i, j = int(map_to_grid[k, 0]), int(map_to_grid[k, 1])
            if 0 <= i < flowwise_points and 0 <= j < jmax:
                x_grid[i, j] = x_flat[k]
                y_grid[i, j] = y_flat[k]
                z_grid[i, j] = z_flat[k] if k < z_flat.size else np.nan
            else:
                logger.warning(f'Index out of bounds: ({i}, {j}) for grid shape ({flowwise_points}, {jmax})')

        # Validate output grids
        if not _validate_grid_shape(x_grid, (flowwise_points, jmax), 'x_grid', logger):
            return None, None, None
        if not _validate_grid_shape(y_grid, (flowwise_points, jmax), 'y_grid', logger):
            return None, None, None

        logger.info(f'Mapped nodal grids: shape=({flowwise_points}, {jmax})')
        return x_grid, y_grid, z_grid

    except Exception as e:
        logger.error(f'Error mapping nodal vars: {e}')
        return None, None, None


# ═════════════════════════════════════════════════════════════════════════════
# CELL-CENTERED COMPUTATIONS
# ═════════════════════════════════════════════════════════════════════════════

def compute_cell_centers(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    z_grid: np.ndarray,
    logger: Optional[logging.Logger] = None
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Compute cell-centered x,y,z arrays by averaging the 4 z=0 corner nodes for each cell.

    Leaves NaN if any corner is NaN.
    Returns arrays shaped (ni, nj) where ni = n_i - 1, nj = n_j - 1.
    
    Returns:
        (x_cc, y_cc, z_cc) or (None, None, None) on failure
    """
    if logger is None:
        logger = logging.getLogger('tecplot')
    
    try:
        n_i, n_j = x_grid.shape
        if n_i < 2 or n_j < 2:
            logger.error(f'Grid too small: {n_i} × {n_j}')
            return None, None, None

        ni = n_i - 1
        nj = n_j - 1
        x_cc = np.full((ni, nj), np.nan)
        y_cc = np.full((ni, nj), np.nan)
        z_cc = np.full((ni, nj), np.nan)

        for i in range(ni):
            for j in range(nj):
                xs = np.array([x_grid[i, j], x_grid[i + 1, j], x_grid[i, j + 1], x_grid[i + 1, j + 1]])
                ys = np.array([y_grid[i, j], y_grid[i + 1, j], y_grid[i, j + 1], y_grid[i + 1, j + 1]])
                zs = np.array([z_grid[i, j], z_grid[i + 1, j], z_grid[i, j + 1], z_grid[i + 1, j + 1]])

                if np.all(np.isfinite(xs)):
                    x_cc[i, j] = xs.mean()

                if np.all(np.isfinite(ys)):
                    y_cc[i, j] = ys.mean()

                if np.all(np.isfinite(zs)):
                    z_cc[i, j] = zs.mean()

        logger.debug(f'Computed cell centers: shape=({ni}, {nj})')
        return x_cc, y_cc, z_cc

    except Exception as e:
        logger.error(f'Error computing cell centers: {e}')
        return None, None, None


# ═════════════════════════════════════════════════════════════════════════════
# CELL MAPPING
# ═════════════════════════════════════════════════════════════════════════════

def apply_cell_map(
    map_to_cells: np.ndarray,
    E_array: np.ndarray,
    grid_shape: Tuple[int, int],
    logger: Optional[logging.Logger] = None
) -> Optional[np.ndarray]:
    """
    Apply a cell-center mapping to an E-length flat array, returning a 2D grid.

    - `map_to_cells` is an array shape (E,2) mapping flat index -> (i,j)
    - `E_array` is the flat array of length >= E
    - `grid_shape` is (ni, nj) target shape for cell-centered grid
    
    Returns:
        Grid or None on failure
    """
    if logger is None:
        logger = logging.getLogger('tecplot')
    
    try:
        E = map_to_cells.shape[0]
        grid = np.full(grid_shape, np.nan)
        
        if E_array.size < E:
            logger.error(f'Cell data too short: {E_array.size} < {E}')
            return None

        for k in range(E):
            i, j = int(map_to_cells[k, 0]), int(map_to_cells[k, 1])
            if 0 <= i < grid_shape[0] and 0 <= j < grid_shape[1]:
                val = E_array[k]
                grid[i, j] = val

        return grid

    except Exception as e:
        logger.error(f'Error applying cell map: {e}')
        return None


# ═════════════════════════════════════════════════════════════════════════════
# MAIN CLI
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Parse Tecplot ASCII file and export grids to Excel'
    )
    parser.add_argument('fvs_path', help='Path to fvs.dat file')
    parser.add_argument('--case-seed', help='Path to case_seed.yaml', required=True)
    parser.add_argument('--output-dir', default='.', help='Output directory for Excel files')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Setup logging
    logger = setup_logger('tecplot', verbose=args.verbose)
    
    logger.info(f'Tecplot Reader - Standalone Mode')
    logger.info(f'FVS file: {args.fvs_path}')
    logger.info(f'Case seed: {args.case_seed}')
    logger.info(f'Output dir: {args.output_dir}')
    
    # Import reader classes from integration
    try:
        from readers import TecplotGridReader, TecplotExcelExporter
    except ImportError:
        logger.error('Failed to import reader classes from readers.py')
        logger.error('Make sure readers.py is in the same directory')
        sys.exit(1)
    
    # Read grids
    logger.info('Reading FVS file and extracting grids...')
    reader = TecplotGridReader(args.fvs_path, args.case_seed, verbose=args.verbose)
    grids = reader.read_grids()
    
    if not grids:
        logger.error('Failed to read grids from FVS file')
        sys.exit(1)
    
    logger.info(f'Grids extracted: {grids["x_grid"].shape}')
    
    # Export to Excel
    logger.info('Exporting grids to Excel...')
    exporter = TecplotExcelExporter(Path(args.output_dir), verbose=args.verbose)
    success = exporter.export_grids(grids, Path(args.case_seed), cell_variables=None)
    
    if success:
        output_file = Path(args.output_dir) / 'fvs_grids.xlsx'
        logger.info(f'Excel export successful: {output_file}')
        print(f'\n✓ Complete! File written to: {output_file}')
        sys.exit(0)
    else:
        logger.error('Excel export failed')
        sys.exit(1)
