# scripts/gridgen/boundary_layer/bl_solver.py

"""
Orchestrates boundary layer computation pipeline.

Workflow:
    wvars.dat → WvarsReader → BLEdgeData → integrate_bl → BLResult
"""

from pathlib import Path
import numpy as np
import json
from typing import Dict, Optional
import pandas as pd

from .wvars_reader import WvarsReader
from .compressible_bl import integrate_bl, BLEdgeData, BLResult


class BoundaryLayerSolver:
    """
    Full boundary layer computation pipeline.
    
    Takes inviscid CFD output (wvars.dat) and computes laminar BL
    properties (displacement thickness, skin friction, heat transfer).
    
    Usage:
    ------
    solver = BoundaryLayerSolver(
        wvars_path="wvars.dat",
        wall_temperature_k=270.0,
        output_dir=Path("grid/")
    )
    result = solver.solve()
    solver.save_results()
    print(result)
    """
    
    def __init__(self,
                 wvars_path: Path,
                 wall_temperature_k: float = 270.0,
                 output_dir: Path = Path("grid/"),
                 reference_temp_method: str = "wilson",
                 enable_diagnostics: bool = True,
                 verbose: bool = True):
        """
        Initialize solver.
        
        Parameters
        ----------
        wvars_path : Path
            Path to wvars.dat file
        wall_temperature_k : float
            Isothermal wall temperature [K]
        output_dir : Path
            Directory to save results
        reference_temp_method : str
            "wilson" | "eckert"
        enable_diagnostics : bool
            Print summary after solving
        verbose : bool
            Print progress information
        """
        self.wvars_path = Path(wvars_path)
        self.T_wall = wall_temperature_k
        self.output_dir = Path(output_dir)
        self.ref_temp_method = reference_temp_method
        self.enable_diag = enable_diagnostics
        self.verbose = verbose
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.result: Optional[BLResult] = None
        self._data_sorted: Optional[Dict] = None
    
    def solve(self) -> BLResult:
        """
        Execute full boundary layer computation.
        
        Steps:
            1. Read wvars.dat and extract edge conditions
            2. Prepare BLEdgeData
            3. Integrate BL equations
            4. Post-process results
        
        Returns:
        --------
        result : BLResult
            Computed boundary layer properties
        
        Raises:
        -------
        FileNotFoundError
            If wvars.dat not found
        ValueError
            If data validation fails
        RuntimeError
            If ODE integration fails
        """
        if self.verbose:
            print(f"\n{'='*70}")
            print(f"  Boundary Layer Solver")
            print(f"{'='*70}")
            print(f"  Wall Temperature: {self.T_wall} K")
            print(f"  Reference Temp Method: {self.ref_temp_method}")
        
        # Step 1: Read wvars.dat
        if self.verbose:
            print(f"\n  [1/3] Reading wvars.dat...")
        
        reader = WvarsReader(self.wvars_path, verbose=self.verbose)
        self._data_sorted = reader.read_and_sort()
        
        # Step 2: Prepare BL edge data
        if self.verbose:
            print(f"\n  [2/3] Preparing BL edge data...")
        
        # Extract edge conditions
        x = self._data_sorted['x']
        y = self._data_sorted['y']
        
        # Velocity magnitude
        u = self._data_sorted.get('u', np.zeros_like(x))
        v = self._data_sorted.get('v', np.zeros_like(x))
        w = self._data_sorted.get('w', np.zeros_like(x))
        u_mag = np.sqrt(u**2 + v**2 + w**2)
        
        edge_data = BLEdgeData(
            x=x,
            r=y,  # Radial coordinate (y-distance from wall)
            u1=u_mag,
            rho1=self._data_sorted['rho'],
            T1=self._data_sorted['t'],
            p1=self._data_sorted['p']
        )
        
        # Step 3: Integrate BL
        if self.verbose:
            print(f"\n  [3/3] Integrating boundary layer equations...")
        
        try:
            self.result = integrate_bl(
                data=edge_data,
                T_wall=self.T_wall,
                theta0=None,  # Auto-estimate
                gamma=1.4,
                R=287.05,
                rtol=1e-8,
                atol=1e-14
            )
        except Exception as e:
            raise RuntimeError(f"BL integration failed: {e}")
        
        if self.verbose:
            print(f"\n  ✓ BL computation complete")
        
        # Optional: Print summary
        if self.enable_diag:
            print(self.result.summary_string())
        
        return self.result
    
    def save_results(self) -> Dict[str, Path]:
        """
        Save BL results to files.
        
        Outputs:
            - bl_results.json: Numeric data
            - bl_results.csv: CSV format
            - bl_results_summary.txt: Text summary
        
        Returns:
        --------
        output_files : dict
            Keys: 'json', 'csv', 'txt'
            Values: Path objects
        
        Raises:
        -------
        RuntimeError
            If solve() hasn't been called
        """
        if self.result is None:
            raise RuntimeError("Call solve() first")
        
        output_files = {}
        
        # Save as JSON
        json_path = self.output_dir / "bl_results.json"
        json_data = {
            'x': self.result.x.tolist(),
            'theta': self.result.theta.tolist(),
            'delta_star': self.result.delta_star.tolist(),
            'delta': self.result.delta.tolist(),
            'cf': self.result.cf.tolist(),
            'St': self.result.St.tolist(),
            'Re_theta': self.result.Re_theta.tolist(),
            'H': self.result.H.tolist(),
            'T_ratio': self.result.T_ratio.tolist(),
            'metadata': {
                'wall_temperature_k': self.T_wall,
                'reference_temp_method': self.ref_temp_method,
            }
        }
        with open(json_path, 'w') as f:
            json.dump(json_data, f, indent=2)
        output_files['json'] = json_path
        if self.verbose:
            print(f"    ✓ {json_path.name}")
        
        # Save as CSV
        csv_path = self.output_dir / "bl_results.csv"
        df = pd.DataFrame({
            'x': self.result.x,
            'theta': self.result.theta,
            'delta_star': self.result.delta_star,
            'delta': self.result.delta,
            'cf': self.result.cf,
            'St': self.result.St,
            'Re_theta': self.result.Re_theta,
            'H': self.result.H,
            'T_ratio': self.result.T_ratio,
        })
        df.to_csv(csv_path, index=False)
        output_files['csv'] = csv_path
        if self.verbose:
            print(f"    ✓ {csv_path.name}")
        
        # Save text summary
        txt_path = self.output_dir / "bl_results_summary.txt"
        with open(txt_path, 'w') as f:
            f.write(self.result.summary_string())
            f.write(f"\nWall Temperature: {self.T_wall} K\n")
            f.write(f"Reference Temp Method: {self.ref_temp_method}\n")
        output_files['txt'] = txt_path
        if self.verbose:
            print(f"    ✓ {txt_path.name}")
        
        return output_files
    
    def __str__(self) -> str:
        """String representation (prints summary)"""
        if self.result is None:
            return "BoundaryLayerSolver (not yet solved)"
        return self.result.summary_string()