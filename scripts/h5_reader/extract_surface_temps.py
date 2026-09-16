#!/usr/bin/env python3
"""
Extract surface temperatures from slices_solid.h5 and create twall.h5
"""

import h5py
import numpy as np
from pathlib import Path
import sys


def identify_surface_nodes(x, y, z, ien, sentinel_value=-999.0):
    """
    Identify surface nodes from grid data.
    Surface nodes are those on the boundary (have sentinel values in adjacent elements).
    
    Args:
        x, y, z: Coordinate arrays (n_elements, n_nodes_per_elem)
        ien: Element-node connectivity (n_elements, n_nodes_per_elem)
        sentinel_value: Value marking inactive/sentinel nodes
    
    Returns:
        Array of surface node indices
    """
    # Flatten coordinates to get all node data
    x_flat = x.flatten()
    y_flat = y.flatten()
    z_flat = z.flatten()
    
    # Find all valid nodes (not sentinel)
    valid_mask = (x_flat > sentinel_value) & (y_flat > sentinel_value) & (z_flat > sentinel_value)
    valid_nodes = np.where(valid_mask)[0]
    
    # For now, extract all valid nodes as potential surface candidates
    # A more sophisticated approach would identify true boundary nodes
    return valid_nodes


def extract_surface_temperatures(slices_file, twall_file, snapshot_idx=0):
    """
    Extract surface temperatures from slices_solid.h5 and write to twall.h5
    
    Args:
        slices_file: Path to slices_solid.h5
        twall_file: Path to twall.h5 (output)
        snapshot_idx: Which snapshot to extract (default: 0)
    """
    
    with h5py.File(slices_file, 'r') as src:
        # Get grid data
        ien = src['Grid_Data']['ien'][()]
        x = src['Grid_Data']['x-coordinate'][()]
        y = src['Grid_Data']['y-coordinate'][()]
        z = src['Grid_Data']['z-coordinate'][()]
        
        # Get solution data for the specified snapshot
        sol_keys = sorted([k for k in src.keys() if k.startswith('Solution_Data_')])
        if snapshot_idx >= len(sol_keys):
            print(f"ERROR: snapshot_idx {snapshot_idx} out of range. Available: {len(sol_keys)}")
            return False
        
        sol_key = sol_keys[snapshot_idx]
        temp = src[sol_key]['T'][()]
        
        print(f"Source file: {slices_file}")
        print(f"Grid shape: {x.shape}")
        print(f"Connectivity shape: {ien.shape}")
        print(f"Temperature shape: {temp.shape}")
        print(f"Using snapshot: {sol_key}")
        
        # Flatten temperature array
        temp_flat = temp.flatten()
        
        # Filter out sentinel values
        valid_mask = temp_flat > -100  # Use threshold to identify valid temps
        surface_temps = temp_flat[valid_mask]
        
        print(f"Total nodes: {len(temp_flat)}")
        print(f"Valid surface nodes: {len(surface_temps)}")
        print(f"Temperature range: {surface_temps.min():.2f} to {surface_temps.max():.2f} K")
        
        # Write to twall.h5
        with h5py.File(twall_file, 'w') as dst:
            # Reshape to (n, 1) format like the reference
            twall_data = surface_temps.reshape(-1, 1)
            dst.create_dataset('twall', data=twall_data, dtype='float64')
            
            print(f"\nOutput file: {twall_file}")
            print(f"Output shape: {twall_data.shape}")
            print(f"✓ Successfully created {twall_file}")
        
        return True


def main():
    """Command-line interface"""
    if len(sys.argv) < 3:
        print("Usage:")
        print(f"  {sys.argv[0]} <slices_solid.h5> <twall.h5> [snapshot_idx]")
        print()
        print("Example:")
        print(f"  {sys.argv[0]} slices_solid.h5 twall.h5 0")
        sys.exit(1)
    
    slices_file = sys.argv[1]
    twall_file = sys.argv[2]
    snapshot_idx = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    
    try:
        success = extract_surface_temperatures(slices_file, twall_file, snapshot_idx)
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\nERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
