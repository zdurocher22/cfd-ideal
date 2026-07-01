# scripts/gridgen/boundary_layer/wvars_reader.py

"""
Parse US3D wall variable output (wvars.dat).

Format: Tecplot BLOCK format ASCII
Reads nodal and cell-centered variables from structured 2D mesh.
"""

import sys
import re
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, Set, Optional


class WvarsReader:
    """
    Parse US3D wvars.dat (Tecplot BLOCK format).
    
    This reader:
      1. Parses TECPLOT header (VARIABLES, ZONE, VARLOCATION)
      2. Reads BLOCK data (all values of var1, then var2, etc.)
      3. Extracts FEQUADRILATERAL connectivity
      4. Computes cell centroids
      5. Sorts by x coordinate
      6. Returns as dictionary
    
    Usage:
    ------
    reader = WvarsReader("wvars.dat")
    data = reader.read_and_sort()
    
    # Access variables
    x = data['x']
    pressure = data['p']
    temperature = data['t']
    """
    
    def __init__(self, filepath: Path, verbose: bool = True):
        """
        Initialize reader.
        
        Parameters
        ----------
        filepath : Path
            Path to wvars.dat file
        verbose : bool
            Print diagnostics during reading
        """
        self.filepath = Path(filepath)
        self.verbose = verbose
        
        if not self.filepath.exists():
            raise FileNotFoundError(f"wvars.dat not found: {self.filepath}")
    
    def _parse_header(self, lines) -> Tuple[list, int, int, list, list, int]:
        """
        Parse TECPLOT header.
        
        Extracts:
          - VARIABLES: variable names
          - ZONE: N (nodes), E (elements)
          - VARLOCATION: which variables are nodal vs cell-centered
        
        Returns:
        --------
        varnames : list of str
            Variable names
        n_nodes : int
            Number of nodes
        n_elems : int
            Number of elements
        nodal_idx : list of int
            0-based variable indices that are nodal
        cell_idx : list of int
            0-based variable indices that are cell-centered
        hdr_end : int
            Line index where header ends
        """
        varnames = []
        n_nodes = n_elems = 0
        nodal_set = set()
        cell_set = set()
        hdr_end = 0
        
        for i, raw in enumerate(lines):
            s = raw.strip()
            su = s.upper()
            
            # Parse VARIABLES line
            if su.startswith('VARIABLES'):
                rhs = s.split('=', 1)[1]
                varnames = [v.strip().strip('"').strip("'")
                           for v in rhs.split(',') if v.strip()]
            
            # Parse ZONE line
            if su.startswith('ZONE'):
                m = re.search(r'\bN\s*=\s*(\d+)', s, re.IGNORECASE)
                if m:
                    n_nodes = int(m.group(1))
                m = re.search(r'\bE\s*=\s*(\d+)', s, re.IGNORECASE)
                if m:
                    n_elems = int(m.group(1))
            
            # Parse VARLOCATION (which variables are nodal vs cell-centered)
            if 'VARLOCATION' in su:
                for m in re.finditer(r'\[(\d+)(?:-(\d+))?\]\s*=\s*(\w+)',
                                     s, re.IGNORECASE):
                    lo = int(m.group(1)) - 1  # Convert 1-based to 0-based
                    hi = (int(m.group(2)) - 1) if m.group(2) else lo
                    dest = (nodal_set if 'NODAL' in m.group(3).upper()
                            else cell_set)
                    dest.update(range(lo, hi + 1))
            
            # End of header
            if su.startswith('SOLUTIONTIME'):
                hdr_end = i + 1
                break
        
        # Default: all variables are nodal if not specified
        if not nodal_set and not cell_set:
            nodal_set = set(range(len(varnames)))
        
        return (varnames, n_nodes, n_elems,
                sorted(nodal_set), sorted(cell_set), hdr_end)
    
    def _read_block(self, lines, hdr_end, n_nodes, n_elems,
                   nodal_idx, cell_idx) -> Tuple[np.ndarray, np.ndarray]:
        """
        Parse BLOCK-format data and FEQUADRILATERAL connectivity.
        
        In BLOCK format:
          - All values of variable 1 come first (nodal, then cell)
          - Then all values of variable 2, etc.
          - Then element connectivity (1-based node indices)
        
        Returns:
        --------
        data_arr : np.ndarray
            Flat array of all data values
        conn : np.ndarray
            Shape (n_elems, 4), 0-based node indices
        """
        # Count how many floating-point values we expect
        n_float = len(nodal_idx) * n_nodes + len(cell_idx) * n_elems
        n_conn_int = n_elems * 4  # FEQUADRILATERAL: 4 nodes per element
        
        # Flatten and tokenize data
        tokens = ' '.join(lines[hdr_end:]).split()
        
        # Parse floats
        data_arr = np.array([float(t) for t in tokens[:n_float]])
        
        # Parse connectivity (convert 1-based to 0-based)
        conn = (np.array([int(t) for t in tokens[n_float:n_float + n_conn_int]])
                .reshape(n_elems, 4) - 1)
        
        return data_arr, conn
    
    def _split_variables(self, data_arr, varnames, n_nodes, n_elems,
                        nodal_idx, cell_idx) -> Dict[str, np.ndarray]:
        """
        Split flat data array into per-variable dictionary.
        
        Variables appear in order 0, 1, 2, ... in the BLOCK data.
        Each variable is stored as either nodal or cell-centered.
        
        Returns:
        --------
        data : dict
            Keys are variable names, values are 1D numpy arrays
        """
        nodal_set = set(nodal_idx)
        result = {}
        offset = 0
        
        for idx in sorted(nodal_idx + cell_idx):
            var_count = n_nodes if idx in nodal_set else n_elems
            result[varnames[idx]] = data_arr[offset:offset + var_count]
            offset += var_count
        
        return result
    
    def read_and_sort(self) -> Dict[str, np.ndarray]:
        """
        Read wvars.dat and return sorted data dictionary.
        
        Processing:
          1. Parse header
          2. Read BLOCK data
          3. Split into per-variable arrays
          4. Compute cell centroids (x, y, z at z=0 plane)
          5. Sort by ascending x
          6. Return as dictionary with keys: x, y, z, p, t, rho, etc.
        
        Returns:
        --------
        data_sorted : dict
            Cell-centered variables sorted by x coordinate.
            Includes synthetic 'x', 'y' keys computed from element centroids.
        
        Raises:
        -------
        ValueError
            If file format is invalid or reading fails
        """
        if self.verbose:
            print(f"Reading: {self.filepath}")
        
        with open(self.filepath) as f:
            lines = f.readlines()
        
        # Parse header
        varnames, n_nodes, n_elems, nodal_idx, cell_idx, hdr_end = \
            self._parse_header(lines)
        
        if self.verbose:
            print(f"  Variables ({len(varnames)}): {varnames}")
            print(f"  Nodes: {n_nodes}, Elements: {n_elems}")
        
        # Read data
        try:
            data_arr, conn = self._read_block(lines, hdr_end, n_nodes, n_elems,
                                             nodal_idx, cell_idx)
        except (ValueError, IndexError) as e:
            raise ValueError(f"Failed to parse BLOCK data: {e}")
        
        # Split into per-variable arrays
        data = self._split_variables(data_arr, varnames, n_nodes, n_elems,
                                     nodal_idx, cell_idx)
        
        # Compute cell centroids
        # conn[e, :] holds 4 node indices for element e
        # For 1-cell-wide 2D mesh: x_cell = mean of all 4 nodes' x
        x_cell = data['x'][conn].mean(axis=1)
        
        # For 2D mesh at z≈0: y_cell = mean of first and last node's y
        # (nodes 0,3 have z≈0, nodes 1,2 have z>0)
        y_cell = (data['y'][conn[:, 0]] + data['y'][conn[:, 3]]) / 2.0
        
        # Sort by ascending x
        order = np.argsort(x_cell)
        x_plot = x_cell[order]
        y_plot = y_cell[order]
        
        # Build output dictionary
        cell_names = [varnames[i] for i in cell_idx]
        data_sorted = {name: data[name][order] for name in cell_names if name in data}
        data_sorted['x'] = x_plot
        data_sorted['y'] = y_plot
        
        # Print diagnostics
        if self.verbose:
            print(f"\n  {'Variable':<16}  {'min':>12}  {'max':>12}")
            print('  ' + '-' * 44)
            for name in sorted(data_sorted.keys()):
                arr = data_sorted[name]
                print(f'  {name:<16}  {arr.min():>12.4g}  {arr.max():>12.4g}')
        
        return data_sorted
    
    def to_dataframe(self) -> Optional[pd.DataFrame]:
        """
        Read and return as pandas DataFrame.
        
        Returns:
        --------
        df : pd.DataFrame or None
            Data sorted by x coordinate, or None if read_and_sort failed
        """
        try:
            data = self.read_and_sort()
            return pd.DataFrame(data)
        except Exception as e:
            if self.verbose:
                print(f"Failed to convert to DataFrame: {e}")
            return None