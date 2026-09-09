# scripts/gridgen/shock/extractor.py

import os
import sys
from pathlib import Path
import tecplot as tp
from tecplot.exception import *
from tecplot.constant import *
import numpy as np
import json
from typing import Tuple, Optional
import re
import logging

# ═════════════════════════════════════════════════════════════════════════════
# VARIABLE INDEX LOOKUP
# ═════════════════════════════════════════════════════════════════════════════

def _parse_tecplot_variables(fvs_path: Path) -> dict:
    """
    Parse VARIABLES line from tecplot file header to extract variable names.
    
    Returns dict mapping variable names to 0-based indices.
    Returns empty dict on failure.
    """
    try:
        fvs_path = Path(fvs_path)
        if not fvs_path.exists():
            return {}
        
        with open(fvs_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                if line.upper().startswith('VARIABLES'):
                    # Extract variable list: "x","y","z","rho",...
                    vars_str = line.split('=', 1)[1].strip()
                    # Try quoted format first
                    var_names = re.findall(r'"([^"]+)"', vars_str)
                    if not var_names:
                        # Fallback: unquoted, comma-separated
                        var_names = [v.strip() for v in vars_str.split(',')]
                    # Create index mapping
                    return {name: idx for idx, name in enumerate(var_names)}
    except Exception as e:
        print(f"WARNING: Could not parse variables from {fvs_path}: {e}")
    
    return {}


def get_variable_index(fvs_path: Path, var_name: str, default: Optional[int] = None) -> Optional[int]:
    """
    Dynamically determine variable index from tecplot header.
    
    Args:
        fvs_path: Path to fvs.dat file
        var_name: Variable name to find (e.g., 'Mach', 'rho')
        default: Default index if variable not found
    
    Returns:
        0-based variable index, or default if not found
    """
    try:
        var_map = _parse_tecplot_variables(fvs_path)
        
        # Search for variable (case-insensitive)
        var_lower = var_name.lower()
        for name, idx in var_map.items():
            if name.lower() == var_lower:
                print(f"  Variable '{var_name}' found at index {idx}")
                return idx
        
        # Variable not found
        available = list(var_map.keys())
        print(f"WARNING: Variable '{var_name}' not found in {fvs_path}.")
        print(f"         Available variables: {available}")
        return default
    
    except Exception as e:
        print(f"WARNING: Error determining variable index for '{var_name}': {e}")
        return default


class MachIsosurfaceExtractor:
    """
    Extract Mach isosurface from US3D fvs.dat using Tecplot.
    
    Usage:
        extractor = MachIsosurfaceExtractor(
            fvs_path="us3d_outputs/fvs.dat",
            output_dir=Path("grid/"),
            mach_value=14.0
        )
        extractor.extract()
    """
    
    def __init__(self, fvs_path: Path, output_dir: Path, mach_value: float):
        self.fvs_path = Path(fvs_path)
        self.output_dir = Path(output_dir)
        self.mach_value = mach_value
        self.output_file = self.output_dir / "mach_isosurf.dat"
        
        if not self.fvs_path.exists():
            raise FileNotFoundError(f"fvs.dat not found: {self.fvs_path}")
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def extract(self) -> Path:
        """
        Extract isosurface and save to mach_isosurf.dat
        
        Returns:
            Path to output file
        """
        # uncomment to connect to interactive tecplot gui session
        # tp.session.connect()

        print(f"Loading {self.fvs_path}...")
        tp.data.load_tecplot(
            str(self.fvs_path),
            read_data_option=ReadDataOption.Replace,
            reset_style=True
        )
        
        # Configure Tecplot for isosurface extraction
        frame = tp.active_frame()
        plot = frame.plot()
        
        # Dynamically determine Mach index (was hard-coded to 10, fails for reacting flow)
        mach_idx = get_variable_index(self.fvs_path, 'm')
        print(f"Setting contour variable to index {mach_idx}")
        plot.contour(0).variable_index = mach_idx
        
        # Configure isosurface
        isosurface = plot.isosurface(0)
        isosurface.definition_contour_group_index = 0
        isosurface.isosurface_values[0] = self.mach_value
        
        # Enable isosurface display
        plot.show_isosurfaces = True
        
        print(f"Extracting Mach={self.mach_value} isosurface...")
        isosurface.extract(mode=ExtractMode.SingleZone)
        
        # Save extracted surface
        tp.data.save_tecplot_ascii(
            str(self.output_file),
            zones=[1],
            variables=[0, 1, 2],  # x, y, z
            include_text=False,
            precision=9,
            include_geom=False,
            include_data_share_linkage=True
        )
        
        print(f"✓ Saved isosurface → {self.output_file.name}")
        return self.output_file