"""
unified_tecplot_reader.py

Unified, consolidated reader for all tecplot data (wvars.dat + fvs.dat).

This single module contains:
  1. Low-level tecplot ASCII BLOCK format parsing utilities
  2. Header extraction and validation
  3. Data reshaping and grid mapping for structured grids
  4. High-level reader orchestration (UnifiedTecplotReader)
  5. Excel export functionality

No external tecplot dependencies - fully self-contained.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple, List
import logging
import re
import numpy as np
import pandas as pd

from data_structures import (
    NodalData, CellCenteredData, WallVariablesContainer, FVSContainer,
    AllTecplotData, StatisticsSummary
)


# ═════════════════════════════════════════════════════════════════════════════
# MODULE CONSTANTS - GRID STRUCTURE
# ═════════════════════════════════════════════════════════════════════════════

# Grid structure: 2-layer system (inner: wall-to-shock, outer: shock-to-domain-boundary)
LAYER_REGIONS = ['inner', 'outer']
NUM_REGIONS = len(LAYER_REGIONS)
LAYER_OVERLAP = 1  # Nodes overlap between consecutive layers


# ═════════════════════════════════════════════════════════════════════════════
# LOGGING SETUP
# ═════════════════════════════════════════════════════════════════════════════

def _setup_logger(name: str, verbose: bool = False) -> logging.Logger:
    """Configure logger for tecplot parsing."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        level = logging.DEBUG if verbose else logging.WARNING
        logger.setLevel(level)
        formatter = logging.Formatter(fmt='%(levelname)s: %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


# ═════════════════════════════════════════════════════════════════════════════
# FLOAT PARSING UTILITIES
# ═════════════════════════════════════════════════════════════════════════════

def _safe_float(token: str) -> float:
    """
    Parse float with automatic correction for malformed scientific notation.
    
    Handles cases where tecplot output produces malformed strings like:
      '9.99154846-100' instead of '9.99154846e-100'
    
    Args:
        token: String token to parse
        
    Returns:
        float: Parsed value
        
    Raises:
        ValueError: If token cannot be parsed as float
    """
    token = token.strip()
    
    # If token contains +/- but no 'e'/'E', it might be a missing exponent marker
    # Check: must have +/- somewhere, no 'e' already, and exactly one '-' (or one '+')
    if ('e' not in token.lower() and 
        ('+' in token or '-' in token)):
        
        # Count - and + signs; first char can be negative
        minus_count = token.count('-')
        plus_count = token.count('+')
        
        # If only one minus and it's not at start, or one plus anywhere, 
        # it's likely a missing exponent operator
        if ((minus_count == 1 and token[0] != '-') or 
            (minus_count == 1 and plus_count == 0 and token[0] == '-') or
            (plus_count == 1)):
            
            # Find first +/- that's NOT at position 0
            for i in range(1, len(token)):
                if token[i] in '+-':
                    token = token[:i] + 'e' + token[i:]
                    break
    
    return float(token)


# ═════════════════════════════════════════════════════════════════════════════
# HEADER PARSING
# ═════════════════════════════════════════════════════════════════════════════

def _parse_varlist(rhs: str) -> List[str]:
    """Parse VARIABLES line into list of variable names."""
    raw = rhs.strip()
    if raw.startswith('='):
        raw = raw[1:]
    raw = raw.strip()
    return [v.strip().strip('"').strip("'") for v in raw.split(',') if v.strip()]


def _parse_zone_attributes(text: str) -> Dict[str, Optional[object]]:
    """Extract N, E, ZONETYPE, DATAPACKING, VARLOCATION from ZONE line."""
    result = {
        'N': None,
        'E': None,
        'ZONETYPE': None,
        'DATAPACKING': None,
        'VARLOCATION': None,
    }
    
    n_match = re.search(r'\bN\s*=\s*(\d+)', text, re.IGNORECASE)
    if n_match:
        result['N'] = int(n_match.group(1))
    
    e_match = re.search(r'\bE\s*=\s*(\d+)', text, re.IGNORECASE)
    if e_match:
        result['E'] = int(e_match.group(1))
    
    ztype_match = re.search(r'\bZONETYPE\s*=\s*([A-Za-z0-9_"]+)', text, re.IGNORECASE)
    if ztype_match:
        result['ZONETYPE'] = ztype_match.group(1).strip('"').strip("'")
    
    dp_match = re.search(r'\bDATAPACKING\s*=\s*([A-Za-z0-9_"]+)', text, re.IGNORECASE)
    if dp_match:
        result['DATAPACKING'] = dp_match.group(1).strip('"').strip("'")
    
    vloc_match = re.search(r'\bVARLOCATION\s*=\s*\((.+)\)', text, re.IGNORECASE)
    if vloc_match:
        result['VARLOCATION'] = vloc_match.group(1).strip()
    
    return result


def _parse_varlocation(vloc_text: str) -> Tuple[int, int]:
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
    return nodal, cell


def parse_tecplot_header(
    lines: List[str],
    logger: Optional[logging.Logger] = None
) -> Optional[Dict[str, Optional[object]]]:
    """
    Parse Tecplot ASCII file header (lines 0-3).
    
    Header format (each on separate line):
      Line 0: VARIABLES=x,y,z,rho,...
      Line 1: ZONE N=5440, E=2607, T=..., VARLOCATION=([1-3]=NODAL,[4-11]=CELLCENTERED)
      Line 2: ZONETYPE=FEBRICK, DATAPACKING=BLOCK
      Line 3: SOLUTIONTIME=...
    
    Returns dict with keys: varnames, N, E, ZONETYPE, DATAPACKING, VARLOCATION,
    nodal_entries, cellcentered_entries.
    
    Returns None if required fields not found.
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
    }
    
    try:
        # Parse only the first 4-5 lines (standard header)
        for i, raw in enumerate(lines):
            if i > 5:  # Don't look beyond first 5 lines
                break
            
            line = raw.strip()
            upper = line.upper()
            
            if not line:
                continue
            
            # VARIABLES line: extract variable names
            if upper.startswith('VARIABLES'):
                rhs = line.split('=', 1)[1] if '=' in line else ''
                varnames = _parse_varlist(rhs)
                logger.debug(f'Parsed {len(varnames)} variables: {varnames[:3]}...')
            
            # ZONETYPE line: separate line with ZONETYPE and DATAPACKING
            # CHECK THIS BEFORE 'ZONE' since ZONETYPE also starts with Z but different keyword
            elif upper.startswith('ZONETYPE'):
                # May be on same line as DATAPACKING
                ztype_match = re.search(r'ZONETYPE\s*=\s*([A-Za-z0-9_]+)', line, re.IGNORECASE)
                if ztype_match:
                    zone_meta['ZONETYPE'] = ztype_match.group(1).strip('"').strip("'")
                
                dp_match = re.search(r'DATAPACKING\s*=\s*([A-Za-z0-9_]+)', line, re.IGNORECASE)
                if dp_match:
                    zone_meta['DATAPACKING'] = dp_match.group(1).strip('"').strip("'")
            
            # ZONE line: can have N, E, VARLOCATION, T= attributes
            elif upper.startswith('ZONE '):  # Changed to 'ZONE ' to avoid matching ZONETYPE
                zone_attrs = _parse_zone_attributes(line)
                zone_meta.update(zone_attrs)
                logger.debug(f'Parsed ZONE attributes: N={zone_meta["N"]}, E={zone_meta["E"]}')
                
                # Extract VARLOCATION from ZONE line if present
                if 'VARLOCATION' in line.upper():
                    vloc_match = re.search(r'VARLOCATION\s*=\s*\((.+)\)', line, re.IGNORECASE)
                    if vloc_match:
                        vloc_text = vloc_match.group(1)
                        nodal, cell = _parse_varlocation(vloc_text)
                        zone_meta['nodal_entries'] = nodal
                        zone_meta['cellcentered_entries'] = cell
                        logger.debug(f'Parsed VARLOCATION: {nodal} nodal, {cell} cell-centered')
            
            # DATAPACKING standalone line
            elif upper.startswith('DATAPACKING'):
                dp = line.split('=', 1)[1].strip()
                zone_meta['DATAPACKING'] = dp.strip('"').strip("'")
            
            # Stop at SOLUTIONTIME (marks end of header)
            elif upper.startswith('SOLUTIONTIME'):
                logger.debug('Found SOLUTIONTIME; header parsing complete')
                break
        
        # Fallback if no VARLOCATION found
        if varnames and zone_meta['nodal_entries'] == 0 and zone_meta['cellcentered_entries'] == 0:
            zone_meta['nodal_entries'] = min(3, len(varnames))
            zone_meta['cellcentered_entries'] = max(0, len(varnames) - zone_meta['nodal_entries'])
            logger.debug(
                f'No VARLOCATION found; assuming first {zone_meta["nodal_entries"]} '
                f'vars nodal, remaining {zone_meta["cellcentered_entries"]} cell-centered'
            )
        
    except Exception as e:
        logger.error(f'Exception during header parsing: {e}')
        return None
    
    # Validate required fields
    if not varnames:
        logger.error('Header parsing: no variable names found')
        return None
    if zone_meta['N'] is None or zone_meta['E'] is None:
        logger.error(f'Header parsing: N or E not found (N={zone_meta["N"]}, E={zone_meta["E"]})')
        return None
    if zone_meta['nodal_entries'] == 0 and zone_meta['cellcentered_entries'] == 0:
        logger.error('Header parsing: nodal/cellcentered entry counts not determined')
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
    
    Header is always lines 0-3 (standard Tecplot ASCII format):
      Line 0: VARIABLES=...
      Line 1: ZONE N=..., E=..., ...
      Line 2: ZONETYPE=..., DATAPACKING=...
      Line 3: SOLUTIONTIME=...
    Data starts at line 4.
    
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
        
        if len(lines) < 5:
            logger.error(f'File must contain at least 5 lines (header + data), got {len(lines)}')
            return None
        
        # Standard header: lines 0-3
        header_lines = lines[:4]
        
        # Parse header to determine data length
        header_meta = parse_tecplot_header(header_lines, logger)
        
        if header_meta is None:
            logger.error('Header validation failed')
            return None
        
        N = header_meta.get('N')
        E = header_meta.get('E')
        nodal_entries = header_meta.get('nodal_entries', 0)
        cellcentered_entries = header_meta.get('cellcentered_entries', 0)
        
        # Validate and convert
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
        
        nodal_length = N * nodal_entries
        cellcentered_length = E * cellcentered_entries
        data_length = nodal_length + cellcentered_length
        
        data_start = 4
        data_end = data_start + data_length
        
        if len(lines) < data_end:
            logger.error(
                f'File appears truncated: expected {data_length} data lines starting at line {data_start}, '
                f'but only found {len(lines)} total lines'
            )
            return None
        
        data_lines = lines[data_start:data_end]
        connectivity_lines = lines[data_end:]
        
        logger.debug(
            f'File split: header lines 0-3, data lines 4-{data_end-1}, '
            f'{len(connectivity_lines)} connectivity lines'
        )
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
        
        # Parse all tokens with robust handling of malformed scientific notation
        data_tokens = np.array([_safe_float(token) for token in ' '.join(data_lines).split()])
        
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
# GRID MAPPING - EXPLICIT PERIMETER-THEN-INTERIOR TRAVERSAL
# ═════════════════════════════════════════════════════════════════════════════

def _make_node_to_grid_map(
    n_flowwise: int,
    n_inner: int,
    n_outer: int,
    logger: Optional[logging.Logger] = None
) -> Optional[Tuple[np.ndarray, int]]:
    """
    Create mapping from column data to 2D grid for 2-layer structure.
    
    Maps flat nodal entries to (i, j) grid coordinates using perimeter-then-interior
    traversal pattern. This handles how structured grids are actually generated:
    boundary nodes first, then interior.
    
    Args:
        n_flowwise: Flowwise dimension (number of points along flow direction)
        n_inner: Inner layer node count (wall-to-shock)
        n_outer: Outer layer node count (shock-to-domain-boundary)
        logger: Logger instance
    
    Returns:
        Tuple of (map_to_grid, jmax) where:
        - map_to_grid is (N, 2) int array mapping flat index k → (i, j) grid position
        - jmax is total perpendicular nodes (n_inner + n_outer - LAYER_OVERLAP)
        - Returns (None, None) on failure
    """
    if logger is None:
        logger = logging.getLogger('tecplot')
    
    try:
        # Validate inputs
        if any(x <= 0 for x in [n_inner, n_outer, n_flowwise]):
            logger.error(
                f'Invalid layer counts: inner={n_inner}, outer={n_outer}, flowwise={n_flowwise}'
            )
            return None, None
        
        jmax = n_inner + n_outer - LAYER_OVERLAP
        
        if jmax <= 0:
            logger.error(f'Computed jmax={jmax} is invalid (non-positive)')
            return None, None
        
        # Total nodes for perimeter-then-interior traversal
        # (will validate against actual N from file)
        N_expected = (
            2 * n_flowwise +  # Inner layer: bottom + top walls
            2 * (n_inner - 2) +  # Inner layer: left + right sides
            (n_inner - 2) * (n_flowwise - 2) +  # Inner layer: interior
            2 * (n_outer - 2) +  # Outer layer: left + right sides
            n_flowwise +  # Outer layer: outer boundary
            (n_outer - 2) * (n_flowwise - 2)  # Outer layer: interior
        )
        
        map_to_grid = np.zeros((N_expected, 2), dtype=int)
        row = 0
        
        # ─────────────────────────────────────────────────────────────────────
        # INNER LAYER PERIMETER (wall-to-shock)
        # ─────────────────────────────────────────────────────────────────────
        
        # Bottom wall: flowwise points (reversed order)
        for i in range(n_flowwise):
            map_to_grid[row, :] = (n_flowwise - i - 1, 0)
            row += 1
        
        # Left side: from j=1 to j=n_inner-2
        for i in range(n_inner - 2):
            map_to_grid[row, :] = (0, 1 + i)
            row += 1
        
        # Top shock: flowwise points
        for i in range(n_flowwise):
            map_to_grid[row, :] = (i, n_inner - 1)
            row += 1
        
        # Right side: from j=n_inner-2 down to j=1 (reversed)
        for i in range(n_inner - 2):
            map_to_grid[row, :] = (n_flowwise - 1, n_inner - 2 - i)
            row += 1
        
        # Inner layer interior: row by row
        for j in range(n_inner - 2):
            for i in range(n_flowwise - 2):
                map_to_grid[row, :] = (n_flowwise - 2 - i, 1 + j)
                row += 1
        
        # ─────────────────────────────────────────────────────────────────────
        # OUTER LAYER PERIMETER (shock-to-domain-boundary)
        # ─────────────────────────────────────────────────────────────────────
        
        # Left side: from j=n_inner to j=n_inner+n_outer-3
        for i in range(n_outer - 2):
            map_to_grid[row, :] = (0, n_inner + i)
            row += 1
        
        # Outer boundary: flowwise points
        for i in range(n_flowwise):
            map_to_grid[row, :] = (i, n_inner - 1 + n_outer - 1)
            row += 1
        
        # Right side: from j=n_inner+n_outer-3 down to j=n_inner (reversed)
        for i in range(n_outer - 2):
            map_to_grid[row, :] = (n_flowwise - 1, n_inner - 1 + n_outer - 2 - i)
            row += 1
        
        # Outer layer interior: row by row
        for j in range(n_outer - 2):
            for i in range(n_flowwise - 2):
                map_to_grid[row, :] = (n_flowwise - 2 - i, n_inner + j)
                row += 1
        
        if row != N_expected:
            logger.error(f'Row count mismatch: mapped {row} rows but expected {N_expected}')
            return None, None
        
        logger.debug(f'Node-to-grid map created: {N_expected} nodes → ({n_flowwise}, {jmax})')
        return map_to_grid, jmax
    
    except Exception as e:
        logger.error(f'Error creating node-to-grid map: {e}')
        return None, None


def _make_cell_to_grid_map(
    n_flowwise: int,
    n_inner: int,
    n_outer: int,
    logger: Optional[logging.Logger] = None
) -> Optional[Tuple[np.ndarray, int]]:
    """
    Create mapping from column data to 2D cell-centered grid for 2-layer structure.
    
    Cell-centered grids have dimensions (n_flowwise - 1) × (jmax_nodal - 1).
    
    Args:
        n_flowwise: Flowwise dimension
        n_inner: Inner layer node count
        n_outer: Outer layer node count
        logger: Logger instance
    
    Returns:
        Tuple of (map_to_cells, jmax) where:
        - map_to_cells is (E, 2) int array mapping flat cell index → (i, j) cell position
        - jmax is cell-centered perpendicular count (jmax_nodal - 1)
        - Returns (None, None) on failure
    """
    if logger is None:
        logger = logging.getLogger('tecplot')
    
    try:
        # Validate inputs
        if any(x <= 0 for x in [n_inner, n_outer, n_flowwise]):
            logger.error(
                f'Invalid layer counts: inner={n_inner}, outer={n_outer}, flowwise={n_flowwise}'
            )
            return None, None
        
        # Nodal jmax
        jmax_nodal = n_inner + n_outer - LAYER_OVERLAP
        
        # Cell-centered jmax = jmax_nodal - 1
        jmax = jmax_nodal - 1
        
        if jmax <= 0:
            logger.error(f'Computed jmax={jmax} is invalid (non-positive)')
            return None, None
        
        # Total cells: (n_flowwise - 1) × (jmax_nodal - 1)
        n_cells_flowwise = n_flowwise - 1
        E_expected = n_cells_flowwise * jmax
        
        map_to_cells = np.zeros((E_expected, 2), dtype=int)
        row = 0
        
        # Sequential mapping: j-loop outer, i-loop inner
        for j in range(jmax):
            for i in range(n_cells_flowwise):
                map_to_cells[row, :] = (i, j)
                row += 1
        
        if row != E_expected:
            logger.error(f'Row count mismatch: mapped {row} rows but expected {E_expected}')
            return None, None
        
        logger.debug(f'Cell-to-grid map created: {E_expected} cells → ({n_cells_flowwise}, {jmax})')
        return map_to_cells, jmax
    
    except Exception as e:
        logger.error(f'Error creating cell-to-grid map: {e}')
        return None, None


# ═════════════════════════════════════════════════════════════════════════════
# GRID RESHAPING FOR STRUCTURED GRIDS
# ═════════════════════════════════════════════════════════════════════════════

def reshape_nodal_to_grid(
    x_flat: np.ndarray, y_flat: np.ndarray, z_flat: np.ndarray,
    n_x: int, n_y: int,
    n_y_inner: Optional[int] = None,
    n_y_outer: Optional[int] = None,
    logger: Optional[logging.Logger] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Reshape flat nodal arrays to 2D structured grid (n_x, n_y).
    
    Uses explicit perimeter-then-interior mapping if layer info is provided,
    otherwise falls back to simple reshape (for backward compatibility).
    
    Grid dimensions MUST come from case_seed. If actual data doesn't match
    expected dimensions, this is a critical error (data mismatch, wrong file, etc).
    
    Args:
        x_flat, y_flat, z_flat: 1D coordinate arrays
        n_x: Flowwise dimension (grid width)
        n_y: Perpendicular dimension (grid height) = n_y_inner + n_y_outer - 1
        n_y_inner: Inner layer count (optional, enables explicit mapping)
        n_y_outer: Outer layer count (optional, enables explicit mapping)
        logger: Logger instance
    
    Returns:
        (x_grid, y_grid, z_grid) each with shape (n_x, n_y)
    """
    if logger is None:
        logger = logging.getLogger('tecplot')
    
    try:
        expected_size = n_x * n_y
        actual_size = x_flat.size
        
        # STRICT check: dimensions MUST match. No auto-calculation.
        if actual_size != expected_size:
            logger.error(
                f'CRITICAL: Array size mismatch! Expected {expected_size} nodes '
                f'({n_x} × {n_y}), but got {actual_size} nodes from file. '
                f'This indicates: wrong file, corrupted data, or incorrect dimensions. '
                f'Verify grid dimensions are correct.'
            )
            return np.array([]), np.array([]), np.array([])
        
        if y_flat.size != expected_size or z_flat.size != expected_size:
            logger.error(
                f'Array sizes mismatch: x={x_flat.size}, y={y_flat.size}, z={z_flat.size}, '
                f'expected {expected_size} for grid ({n_x}, {n_y})'
            )
            return np.array([]), np.array([]), np.array([])
        
        # If layer info provided, use explicit mapping; otherwise simple reshape
        if n_y_inner is not None and n_y_outer is not None:
            logger.debug('Using explicit perimeter-then-interior mapping')
            
            # Create grid mapping
            map_to_grid, jmax = _make_node_to_grid_map(n_x, n_y_inner, n_y_outer, logger)
            if map_to_grid is None:
                logger.error('Failed to create node-to-grid map')
                return np.array([]), np.array([]), np.array([])
            
            # Verify map size matches data size
            if map_to_grid.shape[0] != actual_size:
                logger.error(
                    f'Map size mismatch: map expects {map_to_grid.shape[0]} nodes '
                    f'but data has {actual_size}'
                )
                return np.array([]), np.array([]), np.array([])
            
            # Apply mapping
            x_grid = np.full((n_x, n_y), np.nan)
            y_grid = np.full((n_x, n_y), np.nan)
            z_grid = np.full((n_x, n_y), np.nan)
            
            for k in range(actual_size):
                i, j = int(map_to_grid[k, 0]), int(map_to_grid[k, 1])
                if 0 <= i < n_x and 0 <= j < n_y:
                    x_grid[i, j] = x_flat[k]
                    y_grid[i, j] = y_flat[k]
                    z_grid[i, j] = z_flat[k]
                else:
                    logger.warning(f'Mapped index out of bounds: ({i}, {j}) for grid shape ({n_x}, {n_y})')
            
            logger.debug(f'Reshaped nodal grids using explicit mapping to ({n_x}, {n_y})')
            return x_grid, y_grid, z_grid
        
        else:
            # Fallback: simple reshape (for backward compatibility)
            logger.debug('Using simple reshape (no layer info provided)')
            x_grid = x_flat.reshape((n_x, n_y))
            y_grid = y_flat.reshape((n_x, n_y))
            z_grid = z_flat.reshape((n_x, n_y))
            
            logger.debug(f'Reshaped nodal grids to ({n_x}, {n_y})')
            return x_grid, y_grid, z_grid
    
    except Exception as e:
        logger.error(f'Error reshaping grids: {e}')
        return np.array([]), np.array([]), np.array([])


def reshape_cell_centered_to_grid(
    cell_flat: np.ndarray,
    n_x: int, n_y: int,
    n_y_inner: Optional[int] = None,
    n_y_outer: Optional[int] = None,
    logger: Optional[logging.Logger] = None
) -> np.ndarray:
    """
    Reshape flat cell-centered array to 2D grid (n_x-1, n_y-1).
    
    Uses explicit mapping if layer info is provided, otherwise simple reshape.
    
    Args:
        cell_flat: 1D cell data array
        n_x: Flowwise dimension (nodal)
        n_y: Perpendicular dimension (nodal)
        n_y_inner: Inner layer count (optional, enables explicit mapping)
        n_y_outer: Outer layer count (optional, enables explicit mapping)
        logger: Logger instance
    
    Returns:
        Grid with shape (n_x-1, n_y-1)
    """
    if logger is None:
        logger = logging.getLogger('tecplot')
    
    try:
        n_cells_x = n_x - 1
        n_cells_y = n_y - 1
        expected_size = n_cells_x * n_cells_y
        
        if cell_flat.size != expected_size:
            logger.error(
                f'Cell array size mismatch: got {cell_flat.size}, expected {expected_size} '
                f'for cell grid ({n_cells_x}, {n_cells_y})'
            )
            return np.array([])
        
        # If layer info provided, use explicit mapping; otherwise simple reshape
        if n_y_inner is not None and n_y_outer is not None:
            logger.debug('Using explicit mapping for cell-centered data')
            
            # Create cell mapping
            map_to_cells, jmax = _make_cell_to_grid_map(n_x, n_y_inner, n_y_outer, logger)
            if map_to_cells is None:
                logger.error('Failed to create cell-to-grid map')
                return np.array([])
            
            # Verify map size matches data size
            if map_to_cells.shape[0] != cell_flat.size:
                logger.error(
                    f'Cell map size mismatch: map expects {map_to_cells.shape[0]} cells '
                    f'but data has {cell_flat.size}'
                )
                return np.array([])
            
            # Apply mapping
            cell_grid = np.full((n_cells_x, n_cells_y), np.nan)
            
            for k in range(cell_flat.size):
                i, j = int(map_to_cells[k, 0]), int(map_to_cells[k, 1])
                if 0 <= i < n_cells_x and 0 <= j < n_cells_y:
                    cell_grid[i, j] = cell_flat[k]
                else:
                    logger.warning(f'Cell index out of bounds: ({i}, {j}) for grid shape ({n_cells_x}, {n_cells_y})')
            
            logger.debug(f'Reshaped cell-centered grid using explicit mapping to ({n_cells_x}, {n_cells_y})')
            return cell_grid
        
        else:
            # Fallback: simple reshape
            logger.debug('Using simple reshape for cell-centered data')
            cell_grid = cell_flat.reshape((n_cells_x, n_cells_y))
            return cell_grid
    
    except Exception as e:
        logger.error(f'Error reshaping cell-centered grid: {e}')
        return np.array([])


def compute_cell_centers_2d(
    x_grid: np.ndarray, y_grid: np.ndarray, z_grid: np.ndarray,
    logger: Optional[logging.Logger] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute cell-centered x,y,z arrays by averaging 4 corner nodes for each cell.
    
    Returns:
        (x_cc, y_cc, z_cc) each with shape (n_i-1, n_j-1)
    """
    if logger is None:
        logger = logging.getLogger('tecplot')
    
    try:
        n_i, n_j = x_grid.shape
        if n_i < 2 or n_j < 2:
            logger.error(f'Grid too small: {n_i} × {n_j}')
            return np.array([]), np.array([]), np.array([])
        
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
        return np.array([]), np.array([]), np.array([])


# ═════════════════════════════════════════════════════════════════════════════
# MAIN READER: UnifiedTecplotReader
# ═════════════════════════════════════════════════════════════════════════════

class UnifiedTecplotReader:
    """
    Single reader for all tecplot data (wvars + fvs).
    
    Parses both files ONCE, returns typed AllTecplotData container.
    Grid dimensions passed as explicit parameters for clarity.
    """
    
    def __init__(self, wvars_path: Path, fvs_path: Path,
                 n_x: int, n_y_inner: int, n_y_outer: int,
                 verbose: bool = False):
        """
        Initialize reader.
        
        Parameters:
            wvars_path: Path to wvars.dat (wall variables)
            fvs_path: Path to fvs.dat (structured grid solution)
            n_x: Flowwise points (from CaseSeedReader, e.g., lengthwise_dim=80)
            n_y_inner: Inner boundary layer layers (from case_seed, e.g., inner_dim=20)
            n_y_outer: Outer domain layers (from case_seed, e.g., outer_dim=15)
            verbose: Enable debug logging
        
        Grid dimensions for fvs.dat:
            - Flowwise (x-direction): n_x nodes (80)
            - Perpendicular (y-direction): n_y_inner + n_y_outer - 1 nodes (20+15-1=34, layers overlap at 1 node)
            - Width (z-direction): 2 layers (z=0 plane and one cell wide in z)
            - Total nodal count: n_x * (n_y_inner + n_y_outer - 1) * 2 = 80 * 34 * 2 = 5440
        
        Grid dimensions for wvars.dat:
            - 1D wall-aligned data: N nodes along wall
        """
        self.wvars_path = Path(wvars_path)
        self.fvs_path = Path(fvs_path)
        self.n_x = n_x
        self.n_y_inner = n_y_inner
        self.n_y_outer = n_y_outer
        
        # Validate grid dimensions
        if not all([n_x, n_y_inner, n_y_outer]):
            raise ValueError(
                f'Invalid grid dimensions: n_x={n_x}, n_y_inner={n_y_inner}, '
                f'n_y_outer={n_y_outer}. All must be > 0.'
            )
        
        # Grid layers overlap at 1 node, so total perpendicular nodes = inner + outer - 1
        self.n_y_total = n_y_inner + n_y_outer - 1
        # For 3D grid with 2 z-layers, multiply by 2
        self.n_z_total = 2
        # Total nodal count for fvs.dat: n_x * n_y_total * n_z_total
        self.n_nodal_fvs = self.n_x * self.n_y_total * self.n_z_total
        self.verbose = verbose
        self.logger = _setup_logger('UnifiedTecplotReader', verbose)
        
        # Log grid dimensions for debugging
        self.logger.debug(
            f'Grid dimensions: n_x={self.n_x}, n_y_inner={self.n_y_inner}, '
            f'n_y_outer={self.n_y_outer}, n_y_total={self.n_y_total}, '
            f'n_z_total={self.n_z_total}, expected n_nodal_fvs={self.n_nodal_fvs}'
        )
    
    def read_all(self) -> AllTecplotData:
        """
        Parse BOTH wvars.dat and fvs.dat ONCE.
        
        Returns:
            AllTecplotData with wvars, fvs, distance_from_wall, field_statistics, metadata
        """
        self.logger.info("Unified tecplot read starting...")
        
        # 1. Parse wvars.dat
        self.logger.info("Parsing wvars.dat...")
        wvars_container = self._read_wvars()
        
        # 2. Parse fvs.dat
        self.logger.info("Parsing fvs.dat...")
        fvs_container = self._read_fvs()
        
        # 3. Extract distance_from_wall
        self.logger.info("Extracting distance_from_wall...")
        distance_from_wall = self._extract_distance_from_wall(fvs_container)
        
        # 4. Compute field statistics
        self.logger.info("Computing field statistics...")
        field_stats = self._compute_field_statistics(fvs_container)
        
        # 5. Aggregate variable names
        all_varnames = self._collect_variable_names(wvars_container, fvs_container)
        
        # 6. Return unified container
        result = AllTecplotData(
            wvars=wvars_container,
            fvs=fvs_container,
            variable_names=all_varnames,
            num_nodal_variables=3,  # x, y, z
            num_cell_centered_variables=self._count_cell_centered_variables(wvars_container, fvs_container),
            distance_from_wall=distance_from_wall,
            field_statistics=field_stats,
            inner_layers_mask=None
        )
        
        self.logger.info("✓ Unified tecplot read complete")
        return result
    
    def _read_wvars(self) -> WallVariablesContainer:
        """
        Parse wvars.dat (wall variables, 1D wall-aligned data).
        
        Returns:
            WallVariablesContainer with nodal (n_x,) and cell_centered (n_x-1,) data
        """
        if not self.wvars_path.exists():
            self.logger.error(f"wvars.dat not found: {self.wvars_path}")
            # Return empty but valid container
            return WallVariablesContainer(
                nodal=NodalData(x=np.array([]), y=np.array([]), z=np.array([])),
                cell_centered=CellCenteredData(x=np.array([]), y=np.array([]), z=np.array([]), variables={})
            )
        
        try:
            self.logger.debug("Reading wvars.dat...")
            
            # Split file
            result = split_tecplot_file(self.wvars_path, self.logger)
            if result is None:
                self.logger.error("Failed to split wvars.dat")
                return WallVariablesContainer(
                    nodal=NodalData(x=np.array([]), y=np.array([]), z=np.array([])),
                    cell_centered=CellCenteredData(x=np.array([]), y=np.array([]), z=np.array([]), variables={})
                )
            
            header_lines, data_lines, _ = result
            
            # Parse header
            header_meta = parse_tecplot_header(header_lines, self.logger)
            if header_meta is None:
                self.logger.error("Failed to parse wvars.dat header")
                return WallVariablesContainer(
                    nodal=NodalData(x=np.array([]), y=np.array([]), z=np.array([])),
                    cell_centered=CellCenteredData(x=np.array([]), y=np.array([]), z=np.array([]), variables={})
                )
            
            # Parse data
            data_dict = parse_tecplot_data(data_lines, header_meta, self.logger)
            if data_dict is None:
                self.logger.error("Failed to parse wvars.dat data")
                return WallVariablesContainer(
                    nodal=NodalData(x=np.array([]), y=np.array([]), z=np.array([])),
                    cell_centered=CellCenteredData(x=np.array([]), y=np.array([]), z=np.array([]), variables={})
                )
            
            # Extract coordinates
            x_coords = data_dict.get('x', np.array([]))
            y_coords = data_dict.get('y', np.array([]))
            z_coords = data_dict.get('z', np.array([]))
            
            # Create nodal data
            nodal = NodalData(x=x_coords, y=y_coords, z=z_coords)
            
            # For wvars (1D wall data): use actual cell count from header metadata
            # wvars has N nodal points (e.g., 640 for 320 flowwise × 2 z-layers)
            # and E cell-centered values (e.g., 319 for 320 flowwise - 1)
            # Use cell centers computed by averaging adjacent nodal pairs
            n_cells = header_meta.get('E')
            
            if n_cells is None or n_cells <= 0:
                self.logger.warning(f'Invalid cell count from header: E={n_cells}, falling back to N-1')
                n_cells = len(x_coords) - 1
            
            # Compute cell center coordinates by averaging adjacent nodal pairs
            # For 640 nodes → 319 cell centers (average nodes 0-1, 2-3, etc.)
            cell_x = np.array([(x_coords[i] + x_coords[i+1]) / 2.0 for i in range(min(n_cells, len(x_coords)-1))])
            cell_y = np.array([(y_coords[i] + y_coords[i+1]) / 2.0 for i in range(min(n_cells, len(y_coords)-1))])
            cell_z = np.array([(z_coords[i] + z_coords[i+1]) / 2.0 for i in range(min(n_cells, len(z_coords)-1))])
            
            # Extract cell-centered variables (all except x, y, z)
            cell_vars = {k: v for k, v in data_dict.items() if k not in ['x', 'y', 'z']}
            
            # Create cell-centered data
            cell_centered = CellCenteredData(x=cell_x, y=cell_y, z=cell_z, variables=cell_vars)
            
            self.logger.info(f"✓ wvars.dat read: {len(nodal.x)} nodal, {len(cell_x)} cells, {len(cell_vars)} variables")
            
            return WallVariablesContainer(nodal=nodal, cell_centered=cell_centered)
        
        except Exception as e:
            self.logger.error(f"Failed to read wvars.dat: {e}")
            return WallVariablesContainer()
    
    def _read_fvs(self) -> FVSContainer:
        """
        Parse fvs.dat (structured grid solution, 2D grid).
        
        Returns:
            FVSContainer with nodal (n_x, n_y) and cell_centered (n_x-1, n_y-1) data
        """
        if not self.fvs_path.exists():
            self.logger.error(f"fvs.dat not found: {self.fvs_path}")
            return FVSContainer(
                nodal=NodalData(x=np.array([]), y=np.array([]), z=np.array([])),
                cell_centered=CellCenteredData(x=np.array([]), y=np.array([]), z=np.array([]), variables={})
            )
        
        try:
            self.logger.debug("Reading fvs.dat...")
            
            # Split file
            result = split_tecplot_file(self.fvs_path, self.logger)
            if result is None:
                self.logger.error("Failed to split fvs.dat")
                return FVSContainer(
                    nodal=NodalData(x=np.array([]), y=np.array([]), z=np.array([])),
                    cell_centered=CellCenteredData(x=np.array([]), y=np.array([]), z=np.array([]), variables={})
                )
            
            header_lines, data_lines, _ = result
            
            # Parse header
            header_meta = parse_tecplot_header(header_lines, self.logger)
            if header_meta is None:
                self.logger.error("Failed to parse fvs.dat header")
                return FVSContainer(
                    nodal=NodalData(x=np.array([]), y=np.array([]), z=np.array([])),
                    cell_centered=CellCenteredData(x=np.array([]), y=np.array([]), z=np.array([]), variables={})
                )
            
            # Parse data
            data_dict = parse_tecplot_data(data_lines, header_meta, self.logger)
            if data_dict is None:
                self.logger.error("Failed to parse fvs.dat data")
                return FVSContainer(
                    nodal=NodalData(x=np.array([]), y=np.array([]), z=np.array([])),
                    cell_centered=CellCenteredData(x=np.array([]), y=np.array([]), z=np.array([]), variables={})
                )
            
            # Extract and reshape coordinates to 2D
            # Data is stored as [z=0 layer (80*34), z≠0 layer (80*34), ...]
            # We extract just the z=0 layer (first half)
            x_flat = data_dict.get('x', np.array([]))
            y_flat = data_dict.get('y', np.array([]))
            z_flat = data_dict.get('z', np.array([]))
            
            # Verify we have the 3D grid (2 z-layers)
            if x_flat.size != self.n_nodal_fvs:
                self.logger.error(
                    f'CRITICAL: Expected {self.n_nodal_fvs} nodal points '
                    f'({self.n_x} × {self.n_y_total} × {self.n_z_total}), '
                    f'but got {x_flat.size} from fvs.dat. Grid dimensions from case_seed may be incorrect.'
                )
                return FVSContainer(
                    nodal=NodalData(x=np.array([]), y=np.array([]), z=np.array([])),
                    cell_centered=CellCenteredData(x=np.array([]), y=np.array([]), z=np.array([]), variables={})
                )
            
            # Extract z=0 layer (first n_x * n_y_total nodes)
            n_per_layer = self.n_x * self.n_y_total
            x_z0 = x_flat[:n_per_layer]
            y_z0 = y_flat[:n_per_layer]
            z_z0 = z_flat[:n_per_layer]
            
            self.logger.debug(f'Extracted z=0 layer: {len(x_z0)} nodes')
            
            x_grid, y_grid, z_grid = reshape_nodal_to_grid(
                x_z0, y_z0, z_z0, self.n_x, self.n_y_total,
                n_y_inner=self.n_y_inner, n_y_outer=self.n_y_outer, logger=self.logger
            )
            
            if x_grid.size == 0:
                self.logger.error("Failed to reshape fvs.dat nodal grids")
                return FVSContainer(
                    nodal=NodalData(x=np.array([]), y=np.array([]), z=np.array([])),
                    cell_centered=CellCenteredData(x=np.array([]), y=np.array([]), z=np.array([]), variables={})
                )
            
            # Create nodal data
            nodal = NodalData(x=x_grid, y=y_grid, z=z_grid)
            
            # Compute cell-centered coordinates
            x_cc, y_cc, z_cc = compute_cell_centers_2d(x_grid, y_grid, z_grid, self.logger)
            
            # Extract cell-centered variables
            n_nodal_entries = header_meta.get('nodal_entries', 0)
            varnames = header_meta.get('varnames', [])
            E_z0 = (self.n_x - 1) * (self.n_y_total - 1)
            
            cell_vars = {}
            for idx, varname in enumerate(varnames):
                if idx >= n_nodal_entries:  # Skip first 3 (x, y, z) which are nodal
                    var_data = data_dict.get(varname, np.array([]))
                    if var_data.size > 0:
                        # For single-cell-wide grids, cell-centered data is NOT doubled
                        # It's stored once since there's only 1 cell in z-direction
                        if var_data.size != E_z0:
                            self.logger.warning(
                                f'Cell-centered variable "{varname}" has {var_data.size} values, '
                                f'expected {E_z0}; skipping'
                            )
                            continue
                        
                        # Reshape cell-centered variable using case_seed dimensions
                        cell_grid = reshape_cell_centered_to_grid(
                            var_data, self.n_x, self.n_y_total,
                            n_y_inner=self.n_y_inner, n_y_outer=self.n_y_outer, logger=self.logger
                        )
                        if cell_grid.size > 0:
                            cell_vars[varname] = cell_grid
            
            # Create cell-centered data
            cell_centered = CellCenteredData(x=x_cc, y=y_cc, z=z_cc, variables=cell_vars)
            
            self.logger.info(
                f"✓ fvs.dat read: {x_grid.shape} nodal grid, "
                f"{x_cc.shape if x_cc.size > 0 else 'N/A'} cell-centered, {len(cell_vars)} variables"
            )
            
            return FVSContainer(nodal=nodal, cell_centered=cell_centered)
        
        except Exception as e:
            self.logger.error(f"Failed to read fvs.dat: {e}")
            return FVSContainer(
                nodal=NodalData(x=np.array([]), y=np.array([]), z=np.array([])),
                cell_centered=CellCenteredData(x=np.array([]), y=np.array([]), z=np.array([]), variables={})
            )
    
    def _extract_distance_from_wall(self, fvs: FVSContainer) -> Optional[np.ndarray]:
        """
        Compute 2D Euclidean distance from wall for each nodal point.
        
        The wall is defined as the leftmost column (i=0) of the FVS grid.
        For each point at (i, j), distance = sqrt((x[i,j] - x[0,j])^2 + (y[i,j] - y[0,j])^2)
        
        Returns:
            (n_x, n_y) array of distances from wall, or None if not available
        """
        try:
            if fvs.nodal.x.size == 0 or fvs.nodal.y.size == 0:
                self.logger.warning("FVS nodal x or y coordinates not available")
                return None
            
            x_grid = fvs.nodal.x  # Shape: (n_x, n_y)
            y_grid = fvs.nodal.y  # Shape: (n_x, n_y)
            
            if x_grid.shape != y_grid.shape:
                self.logger.error(f"Grid shape mismatch: x={x_grid.shape}, y={y_grid.shape}")
                return None
            
            n_x, n_y = x_grid.shape
            distance = np.zeros((n_x, n_y))
            
            # Wall is at leftmost column (i=0)
            x_wall = x_grid[0, :]  # (n_y,)
            y_wall = y_grid[0, :]  # (n_y,)
            
            # For each row i and column j, compute distance to wall at same row j
            for i in range(n_x):
                for j in range(n_y):
                    dx = x_grid[i, j] - x_wall[j]
                    dy = y_grid[i, j] - y_wall[j]
                    distance[i, j] = np.sqrt(dx**2 + dy**2)
            
            self.logger.debug(f"Distance from wall computed: shape={distance.shape}, range=[{distance.min():.3e}, {distance.max():.3e}]")
            return distance
        
        except Exception as e:
            self.logger.warning(f"Could not extract distance_from_wall: {e}")
            return None
    
    def _compute_field_statistics(self, fvs: FVSContainer) -> Dict[str, StatisticsSummary]:
        """
        Compute min/max/mean for all field variables.
        
        Returns:
            Dict[varname, StatisticsSummary]
        """
        stats = {}
        
        for varname, var_data in fvs.cell_centered.variables.items():
            if var_data.size > 0:
                stats[varname] = StatisticsSummary(
                    min=float(np.nanmin(var_data)),
                    max=float(np.nanmax(var_data)),
                    mean=float(np.nanmean(var_data))
                )
        
        return stats
    
    def _collect_variable_names(self, wvars: WallVariablesContainer, 
                               fvs: FVSContainer) -> List[str]:
        """Collect all unique variable names from both containers."""
        varnames = set()
        varnames.update(wvars.cell_centered.variables.keys())
        varnames.update(fvs.cell_centered.variables.keys())
        return sorted(list(varnames))
    
    def _count_cell_centered_variables(self, wvars: WallVariablesContainer,
                                      fvs: FVSContainer) -> int:
        """Count unique cell-centered variables."""
        return len(self._collect_variable_names(wvars, fvs))
    
    # ──────────────────────────────────────────────────────────────────────────
    # EXCEL EXPORT (integrated method)
    # ──────────────────────────────────────────────────────────────────────────
    
    def export_to_excel(self, tecplot_data: AllTecplotData, output_dir: Path) -> Path:
        """
        Export tecplot data to multi-sheet Excel workbook.
        
        Creates sheets:
        - wvars_nodal_coords (x, y, z coordinates)
        - wvars_cell_centers (x, y, z cell centers + all variables)
        - fvs_nodal_x/y/z (coordinate grids)
        - fvs_cell_x/y/z (cell-centered coordinates)
        - fvs_<variable> (each cell-centered variable)
        
        Returns:
            Path to output Excel file
        """
        try:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            output_file = output_dir / 'tecplot_export.xlsx'
            
            self.logger.info(f"Writing Excel to: {output_file}")
            
            with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
                self._export_wvars_sheets(tecplot_data.wvars, writer)
                self._export_fvs_sheets(tecplot_data.fvs, writer)
            
            self.logger.info("✓ Excel export successful")
            return output_file
        
        except Exception as e:
            self.logger.error(f"Excel export failed: {e}")
            raise
    
    def _export_wvars_sheets(self, wvars: WallVariablesContainer, writer) -> None:
        """Export wvars to 2 sheets."""
        # Sheet 1: Nodal coordinates
        nodal_df = pd.DataFrame({
            'x': wvars.nodal.x,
            'y': wvars.nodal.y,
            'z': wvars.nodal.z,
        })
        nodal_df.to_excel(writer, sheet_name='wvars_nodal_coords', index=False)
        self.logger.info("  ✓ Sheet: wvars_nodal_coords")
        
        # Sheet 2: Cell-centered data + calculated centers
        cell_df = pd.DataFrame({
            'x_center': wvars.cell_centered.x,
            'y_center': wvars.cell_centered.y,
            'z_center': wvars.cell_centered.z,
            **wvars.cell_centered.variables
        })
        cell_df.to_excel(writer, sheet_name='wvars_cell_centers', index=False)
        self.logger.info("  ✓ Sheet: wvars_cell_centers")
    
    def _export_fvs_sheets(self, fvs: FVSContainer, writer) -> None:
        """Export fvs to 6+ sheets (nodal coords + cell centers + field variables)."""
        # Nodal coordinate sheets (2D tables)
        pd.DataFrame(fvs.nodal.x).to_excel(writer, sheet_name='nodal_x', index=False)
        self.logger.info("  ✓ Sheet: nodal_x")
        
        pd.DataFrame(fvs.nodal.y).to_excel(writer, sheet_name='nodal_y', index=False)
        self.logger.info("  ✓ Sheet: nodal_y")
        
        pd.DataFrame(fvs.nodal.z).to_excel(writer, sheet_name='nodal_z', index=False)
        self.logger.info("  ✓ Sheet: nodal_z")
        
        # Cell-center coordinate sheets (calculated)
        pd.DataFrame(fvs.cell_centered.x).to_excel(writer, sheet_name='cell_x', index=False)
        self.logger.info("  ✓ Sheet: cell_x")
        
        pd.DataFrame(fvs.cell_centered.y).to_excel(writer, sheet_name='cell_y', index=False)
        self.logger.info("  ✓ Sheet: cell_y")
        
        pd.DataFrame(fvs.cell_centered.z).to_excel(writer, sheet_name='cell_z', index=False)
        self.logger.info("  ✓ Sheet: cell_z")
        
        # Field variable sheets (one per variable)
        for varname, var_data in fvs.cell_centered.variables.items():
            sheet_name = f"{varname}"[:31]  # Excel sheet name limit: 31 chars
            pd.DataFrame(var_data).to_excel(writer, sheet_name=sheet_name, index=False)
            self.logger.info(f"  ✓ Sheet: {sheet_name}")
