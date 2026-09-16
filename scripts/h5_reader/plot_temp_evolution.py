#!/usr/bin/env python3
"""
Plot temperature evolution from CHT slices_solid.h5
Option 1: T_max and T_min vs trajectory point
"""

import h5py
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys


def plot_temp_evolution(filepath, output_file='temp_evolution.png'):
    """Extract and plot temperature extrema across all trajectory points"""
    
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")
    
    print(f"Reading: {filepath}")
    
    times = []
    t_max_list = []
    t_min_list = []
    t_mean_list = []
    n_valid_list = []
    n_total_list = []
    
    with h5py.File(filepath, 'r') as f:
        # Find all Solution_Data groups
        solution_keys = sorted([k for k in f.keys() if k.startswith('Solution_Data_')])
        
        print(f"Found {len(solution_keys)} trajectory points\n")
        
        for i, sol_key in enumerate(solution_keys):
            # Read temperature
            temp = f[sol_key]['T'][()]
            
            # Filter sentinel values
            temp_valid = temp[temp > -100]
            
            n_valid = len(temp_valid)
            n_total = temp.size
            
            if n_valid > 0:
                t_max = np.max(temp_valid)
                t_min = np.min(temp_valid)
                t_mean = np.mean(temp_valid)
            else:
                t_max = np.nan
                t_min = np.nan
                t_mean = np.nan
            
            times.append(i)
            t_max_list.append(t_max)
            t_min_list.append(t_min)
            t_mean_list.append(t_mean)
            n_valid_list.append(n_valid)
            n_total_list.append(n_total)
            
            # Print status
            pct_valid = 100 * n_valid / n_total if n_total > 0 else 0
            print(f"{sol_key}:")
            print(f"  Valid nodes:  {n_valid:5d} / {n_total:5d} ({pct_valid:5.1f}%)")
            print(f"  T_max:        {t_max:8.2f} K")
            print(f"  T_min:        {t_min:8.2f} K")
            print(f"  T_mean:       {t_mean:8.2f} K")
            print()
    
    times = np.array(times)
    t_max_list = np.array(t_max_list)
    t_min_list = np.array(t_min_list)
    t_mean_list = np.array(t_mean_list)
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # Plot 1: T_max and T_min
    ax1.plot(times, t_max_list, 'ro-', label='T_max', linewidth=2.5, markersize=8)
    ax1.plot(times, t_min_list, 'bo-', label='T_min', linewidth=2.5, markersize=8)
    ax1.plot(times, t_mean_list, 'go--', label='T_mean', linewidth=2, markersize=6, alpha=0.7)
    ax1.set_xlabel('Trajectory Point (Solid Solve #)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Temperature (K)', fontsize=12, fontweight='bold')
    ax1.set_title('Solid Temperature Evolution', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=11, loc='best')
    ax1.set_xticks(times)
    
    # Plot 2: Data validity
    ax2.bar(times, n_valid_list, width=0.6, alpha=0.7, color='green', label='Valid values')
    ax2.bar(times, np.array(n_total_list) - np.array(n_valid_list), 
            width=0.6, bottom=n_valid_list, alpha=0.7, color='red', label='Sentinel/Invalid')
    ax2.set_xlabel('Trajectory Point (Solid Solve #)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Number of Values', fontsize=12, fontweight='bold')
    ax2.set_title('Data Validity Check (Should be all green)', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.set_xticks(times)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✓ Saved plot: {output_file}")
    plt.show()
    
    return times, t_max_list, t_min_list, t_mean_list


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <slices_solid.h5> [output_file.png]")
        sys.exit(1)
    
    filepath = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else 'temp_evolution.png'
    
    try:
        plot_temp_evolution(filepath, output_file)
    except Exception as e:
        print(f"\nERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)