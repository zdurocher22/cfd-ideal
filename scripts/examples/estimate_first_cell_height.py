#!/usr/bin/env python3
# scripts/examples/estimate_first_cell_height.py

"""
Example: Estimate first cell height for a case.

Usage:
    python estimate_first_cell_height.py case_seed.yaml
"""

import sys
from pathlib import Path

# Add scripts to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from core.validators import CaseSeed
from gridgen.grid_sizing.first_cell_height import FirstCellHeightCalculator


def main():
    if len(sys.argv) < 2:
        print("Usage: python estimate_first_cell_height.py <case_seed.yaml>")
        sys.exit(1)
    
    seed_path = Path(sys.argv[1])
    if not seed_path.exists():
        print(f"Error: {seed_path} not found")
        sys.exit(1)
    
    # Load seed
    seed = CaseSeed.parse_file(seed_path)
    
    # Check that freestream properties are set
    if seed.freestream.temperature_k is None:
        print("Error: freestream.temperature_k not set in seed")
        print("  Fill in atmospheric properties and try again")
        sys.exit(1)
    
    if seed.freestream.pressure_pa is None:
        print("Error: freestream.pressure_pa not set in seed")
        sys.exit(1)
    
    # Compute
    print(f"\nComputing first cell height for: {seed.case_name}\n")
    
    calculator = FirstCellHeightCalculator(
        freestream=seed.freestream,
        geometry=seed.geometry,
        yplus_target=0.1,
        wall_temperature_k=seed.boundary_layer.wall_temperature_k,
        method="atay_yapici",
        verbose=True
    )
    
    result = calculator.compute()
    
    # Save to JSON
    import json
    output_file = Path(seed.case_name) / "grid" / "yh_estimate.json"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_file, 'w') as f:
        json.dump(calculator.summary_dict(), f, indent=2)
    
    print(f"\nSaved result → {output_file}")


if __name__ == "__main__":
    main()