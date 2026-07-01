#!/usr/bin/env python3
# scripts/examples/solve_boundary_layer.py

"""
Example: Compute boundary layer from US3D wvars.dat output.

Usage:
    python solve_boundary_layer.py wvars.dat --wall-temp 270 --output grid/
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from gridgen.boundary_layer import BoundaryLayerSolver, BLDiagnostics


def main():
    parser = argparse.ArgumentParser(
        description="Compute compressible laminar BL from CFD output"
    )
    parser.add_argument("wvars", type=Path, help="Path to wvars.dat")
    parser.add_argument("--wall-temp", type=float, default=270.0,
                       help="Wall temperature [K]")
    parser.add_argument("--output", type=Path, default=Path("grid/"),
                       help="Output directory")
    parser.add_argument("--method", choices=["wilson", "eckert"], default="wilson",
                       help="Reference temperature method")
    parser.add_argument("--plots", action="store_true",
                       help="Generate and display plots")
    parser.add_argument("--save-plots", type=Path, default=None,
                       help="Save plots to directory")
    
    args = parser.parse_args()
    
    # Solve
    print(f"\n{'='*70}")
    print(f"  Boundary Layer Solver")
    print(f"{'='*70}\n")
    
    solver = BoundaryLayerSolver(
        wvars_path=args.wvars,
        wall_temperature_k=args.wall_temp,
        output_dir=args.output,
        reference_temp_method=args.method,
        verbose=True
    )
    
    result = solver.solve()
    
    # Save results
    print(f"\nSaving results...")
    output_files = solver.save_results()
    
    # Optional: Generate plots
    if args.plots or args.save_plots:
        print(f"\nGenerating plots...")
        diag = BLDiagnostics(result)
        diag.generate_all_plots()
        
        if args.save_plots:
            diag.save_plots(args.save_plots)
        
        if args.plots:
            diag.show_all()


if __name__ == "__main__":
    main()