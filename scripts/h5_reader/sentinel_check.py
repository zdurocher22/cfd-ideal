#!/usr/bin/env python3
"""
Investigate spatial location of sentinel values (-999)
"""

import h5py
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def investigate_sentinels(filepath, snapshot_idx=0):
    """Find and visualize where sentinel values are located"""
    
    with h5py.File(filepath, 'r') as f:
        x = f['Grid_Data']['x-coordinate'][()].flatten()
        y = f['Grid_Data']['y-coordinate'][()].flatten()
        z = f['Grid_Data']['z-coordinate'][()].flatten()
        
        sol_key = f'Solution_Data_{snapshot_idx:07d}'
        temp = f[sol_key]['T'][()].flatten()
    
    # Identify sentinels vs valid
    is_sentinel = temp <= -100
    is_valid = temp > -100
    
    n_sentinel = np.sum(is_sentinel)
    n_valid = np.sum(is_valid)
    n_total = len(temp)
    
    print(f"\nSentinel Value Analysis (Snapshot {snapshot_idx}):")
    print("="*60)
    print(f"Total points:      {n_total:6d}")
    print(f"Valid (-999 filter): {n_valid:6d}  ({100*n_valid/n_total:5.1f}%)")
    print(f"Sentinels (-999):  {n_sentinel:6d}  ({100*n_sentinel/n_total:5.1f}%)")
    
    # Spatial bounds
    print(f"\nValid data bounds:")
    print(f"  X: [{x[is_valid].min():.4e}, {x[is_valid].max():.4e}]")
    print(f"  Y: [{y[is_valid].min():.4e}, {y[is_valid].max():.4e}]")
    print(f"  Z: [{z[is_valid].min():.4e}, {z[is_valid].max():.4e}]")
    
    if n_sentinel > 0:
        print(f"\nSentinel data bounds:")
        print(f"  X: [{x[is_sentinel].min():.4e}, {x[is_sentinel].max():.4e}]")
        print(f"  Y: [{y[is_sentinel].min():.4e}, {y[is_sentinel].max():.4e}]")
        print(f"  Z: [{z[is_sentinel].min():.4e}, {z[is_sentinel].max():.4e}]")
    
    # Plot: sentinels vs valid spatially
    if n_sentinel > 0:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # XY plane
        axes[0].scatter(x[is_valid], y[is_valid], c=temp[is_valid], cmap='hot', 
                       s=20, alpha=0.7, label='Valid')
        axes[0].scatter(x[is_sentinel], y[is_sentinel], c='cyan', s=50, marker='x', 
                       linewidth=2, label='Sentinel (-999)')
        axes[0].set_xlabel('X')
        axes[0].set_ylabel('Y')
        axes[0].set_title('XY Plane: Sentinel Locations')
        axes[0].legend()
        axes[0].grid(True, alpha=0.2)
        axes[0].set_aspect('equal')
        
        # XZ plane
        axes[1].scatter(x[is_valid], z[is_valid], c=temp[is_valid], cmap='hot', 
                       s=20, alpha=0.7, label='Valid')
        axes[1].scatter(x[is_sentinel], z[is_sentinel], c='cyan', s=50, marker='x', 
                       linewidth=2, label='Sentinel (-999)')
        axes[1].set_xlabel('X')
        axes[1].set_ylabel('Z')
        axes[1].set_title('XZ Plane: Sentinel Locations')
        axes[1].legend()
        axes[1].grid(True, alpha=0.2)
        axes[1].set_aspect('equal')
        
        plt.tight_layout()
        plt.savefig('sentinel_locations.png', dpi=150, bbox_inches='tight')
        print(f"\n✓ Saved spatial plot: sentinel_locations.png")
        plt.show()
    else:
        print(f"\n✓ No sentinels found—all data valid!")


if __name__ == '__main__':
    investigate_sentinels('slices_solid.h5', snapshot_idx=0)