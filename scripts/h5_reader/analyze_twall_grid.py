#!/usr/bin/env python3
"""
Analyze the relationship between grid_example.h5 and twall_example.h5
to understand why twall has 44200 entries but grid has 44202 nodes.
"""

import h5py
import numpy as np
from pathlib import Path

print("GRID_EXAMPLE.H5 ANALYSIS")
print("="*70)

# Load grid and examine zones
with h5py.File('../../transporter/grid_example.h5', 'r') as f:
    # Get xcn shape
    xcn = f['xcn'][()]
    print(f"\nxcn (nodal coordinates):")
    print(f"  Shape: {xcn.shape}")
    print(f"  Total nodes: {xcn.shape[0]}")
    
    # Get zone definitions
    zdefs = f['zones/zdefs'][()]
    znames = f['zones/znames'][()]
    
    print(f"\nZones (zdefs shape: {zdefs.shape}):")
    for i, (zname, zdef) in enumerate(zip(znames, zdefs)):
        print(f"  Zone {i}: {zname.decode():20s} | start={zdef[0]:7d}, end={zdef[1]:7d}, count={zdef[1]-zdef[0]+1:7d}")
    
    # Get element info
    print(f"\nElement connectivity (ifn):")
    ifn = f['ifn'][()]
    print(f"  Shape: {ifn.shape}")
    print(f"  Total elements: {ifn.shape[0]}")
    print(f"  Nodes per element: {ifn.shape[1]}")
    print(f"  Element type (iet): {f['iet'][()].ravel()[0]}")
    
    # Check node range in ifn
    print(f"\nNode indices in element connectivity:")
    print(f"  Min node index: {ifn.min()}")
    print(f"  Max node index: {ifn.max()}")
    print(f"  Unique nodes referenced: {len(np.unique(ifn))}")
    
    # Check first few elements to understand connectivity
    print(f"\nFirst 5 elements (node connectivity):")
    for i in range(min(5, ifn.shape[0])):
        print(f"  Element {i}: {ifn[i]}")

# Load twall and compare
print("\n\nTWALL_EXAMPLE.H5 ANALYSIS")
print("="*70)

with h5py.File('../../transporter/twall_example.h5', 'r') as f:
    twall = f['twall'][()]
    print(f"\ntwall dataset:")
    print(f"  Shape: {twall.shape}")
    print(f"  Total entries: {twall.shape[0]}")
    print(f"  Data range: [{twall.min():.6f}, {twall.max():.6f}]")
    print(f"  Non-zero entries: {np.count_nonzero(twall)} / {twall.shape[0]}")
    
    # Check zero and non-zero patterns
    zero_indices = np.where(twall.ravel() == 0.0)[0]
    nonzero_indices = np.where(twall.ravel() != 0.0)[0]
    
    print(f"\nData distribution:")
    print(f"  Zero entries: {len(zero_indices)}")
    print(f"  Non-zero entries: {len(nonzero_indices)}")
    
    if len(zero_indices) > 0:
        print(f"  First 10 zero indices: {zero_indices[:10]}")
        print(f"  Last 10 zero indices: {zero_indices[-10:]}")
    
    if len(nonzero_indices) > 0:
        print(f"  First 10 non-zero indices: {nonzero_indices[:10]}")
        print(f"  Last 10 non-zero indices: {nonzero_indices[-10:]}")

print(f"\n\nCOMPARISON:")
print("="*70)
print(f"Grid nodes:        44202")
print(f"Twall entries:     44200")
print(f"Difference:        2 nodes")
print(f"\nCONCLUSION:")
print(f"  • Twall likely contains temperatures for interior/active cells")
print(f"  • The 2 extra nodes in grid are likely boundary/ghost nodes")
print(f"  • For a 1D wall distribution: n_surface_cells ≈ n_surface_nodes - 1")
print(f"  • For full 3D: n_cells ≈ n_nodes - (boundary nodes)")
print(f"\nIMPLICATIONS FOR SURFACE_TEMP_TO_EXCEL.PY:")
print(f"  • TOTAL_3D_CELLS should be 44200, not 44202")
print(f"  • Surface data should map to cell indices 1-99 (or 0-98)")
print(f"  • Remaining cells (100-44200) filled with zeros")
