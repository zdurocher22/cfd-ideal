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
        
        # Set Mach (variable index 10) as contour variable
        plot.contour(0).variable_index = 10
        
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