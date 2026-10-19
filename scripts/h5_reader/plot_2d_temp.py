#!/usr/bin/env python3
"""
2D colormap visualization of CHT solid temperature
Creates spatial temperature plots for all trajectory points
"""

import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from pathlib import Path
import sys


class CHT_2DPlotter:
    """Plot 2D temperature distributions from CHT slices_solid.h5"""
    
    def __init__(self, filepath, max_snapshots=5):
        self.filepath = Path(filepath)
        if not self.filepath.exists():
            raise FileNotFoundError(f"File not found: {filepath}")
        
        self.file = h5py.File(filepath, 'r')
        all_keys = sorted([k for k in self.file.keys() 
                          if k.startswith('Solution_Data_')])
        
        # Limit to max_snapshots evenly distributed across the full range
        if len(all_keys) > max_snapshots:
            indices = np.linspace(0, len(all_keys) - 1, max_snapshots, dtype=int)
            self.solution_keys = [all_keys[i] for i in indices]
        else:
            self.solution_keys = all_keys
    
    def extract_2d_data(self, snapshot_idx):
        """Extract x, y, temperature for a snapshot (flatten element-node structure)"""
        sol_key = self.solution_keys[snapshot_idx]
        
        x = self.file['Grid_Data']['x-coordinate'][()]
        y = self.file['Grid_Data']['y-coordinate'][()]
        z = self.file['Grid_Data']['z-coordinate'][()]
        temp = self.file[sol_key]['T'][()]
        
        # Flatten all arrays
        x_flat = x.flatten()
        y_flat = y.flatten()
        z_flat = z.flatten()
        temp_flat = temp.flatten()
        
        # Filter sentinel values
        valid = temp_flat > -100
        x_valid = x_flat[valid]
        y_valid = y_flat[valid]
        z_valid = z_flat[valid]
        temp_valid = temp_flat[valid]
        
        return x_valid, y_valid, z_valid, temp_valid
    
    def plot_single_snapshot(self, snapshot_idx, projection='xy', output_file=None):
        """Create a single 2D colormap plot for one snapshot
        
        Args:
            snapshot_idx: which snapshot (0-6)
            projection: 'xy', 'xz', or 'yz'
            output_file: save to file if specified
        """
        x, y, z, temp = self.extract_2d_data(snapshot_idx)
        
        # Select projection
        if projection == 'xy':
            coord1, coord2, label1, label2 = x, y, 'X', 'Y'
        elif projection == 'xz':
            coord1, coord2, label1, label2 = x, z, 'X', 'Z'
        elif projection == 'yz':
            coord1, coord2, label1, label2 = y, z, 'Y', 'Z'
        else:
            raise ValueError(f"projection must be 'xy', 'xz', or 'yz', got '{projection}'")
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 9))
        
        # Scatter plot with colormap
        scatter = ax.scatter(coord1, coord2, c=temp, cmap='hot', s=100, alpha=0.8, edgecolors='none')
        
        # Colorbar (vertical)
        cbar = plt.colorbar(scatter, ax=ax, label='Temperature (K)', pad=0.02)
        cbar.set_label('Temperature (K)', fontsize=12, fontweight='bold')
        
        # Labels and title
        ax.set_xlabel(f'{label1} coordinate [m]', fontsize=12, fontweight='bold')
        ax.set_ylabel(f'{label2} coordinate [m]', fontsize=12, fontweight='bold')
        sol_key = self.solution_keys[snapshot_idx]
        ax.set_title(f'Solid Temperature Distribution - {sol_key}\n({projection.upper()} Plane)', 
                     fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.2)
        ax.set_aspect('equal')
        
        # Statistics box
        stats_text = f'T_max = {temp.max():.2f} K\nT_min = {temp.min():.2f} K\nT_mean = {temp.mean():.2f} K\nN = {len(temp)}'
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=11,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
                family='monospace')
        
        plt.tight_layout()
        
        if output_file:
            plt.savefig(output_file, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {output_file}")
        
        plt.show()
        return fig, ax
    
    def plot_all_snapshots_grid(self, projection='xy', output_file=None):
        """Create a grid of subplots showing all snapshots
        
        Args:
            projection: 'xy', 'xz', or 'yz'
            output_file: save to file if specified
        """
        n_snapshots = len(self.solution_keys)
        n_cols = 3
        n_rows = int(np.ceil(n_snapshots / n_cols))
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 5*n_rows))
        axes = axes.flatten()  # Flatten for easy iteration
        
        # Global temperature range for consistent colorbar
        temp_all = []
        for i in range(n_snapshots):
            _, _, _, temp = self.extract_2d_data(i)
            temp_all.extend(temp)
        temp_all = np.array(temp_all)
        v_min, v_max = temp_all.min(), temp_all.max()
        
        # Create subplots
        for i in range(n_snapshots):
            ax = axes[i]
            x, y, z, temp = self.extract_2d_data(i)
            
            # Select projection
            if projection == 'xy':
                coord1, coord2, label1, label2 = x, y, 'X', 'Y'
            elif projection == 'xz':
                coord1, coord2, label1, label2 = x, z, 'X', 'Z'
            elif projection == 'yz':
                coord1, coord2, label1, label2 = y, z, 'Y', 'Z'
            
            scatter = ax.scatter(coord1, coord2, c=temp, cmap='hot', s=50, alpha=0.8,
                                edgecolors='none', vmin=v_min, vmax=v_max)
            
            ax.set_xlabel(f'{label1} [m]', fontsize=10)
            ax.set_ylabel(f'{label2} [m]', fontsize=10)
            sol_key = self.solution_keys[i]
            ax.set_title(f'{sol_key}\nT: {temp.min():.0f}—{temp.max():.0f} K', fontsize=11)
            ax.grid(True, alpha=0.2)
            ax.set_aspect('equal')
        
        # Hide unused subplots
        for i in range(n_snapshots, len(axes)):
            axes[i].axis('off')
        
        # Global colorbar (vertical)
        sm = ScalarMappable(norm=Normalize(vmin=v_min, vmax=v_max), cmap='hot')
        cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        cbar = fig.colorbar(sm, cax=cbar_ax)
        cbar.set_label('Temperature (K)', fontsize=12, fontweight='bold')
        
        fig.suptitle(f'Solid Temperature Evolution - {projection.upper()} Plane', 
                     fontsize=16, fontweight='bold', y=0.995)
        
        plt.tight_layout(rect=[0, 0, 0.9, 0.99])
        
        if output_file:
            plt.savefig(output_file, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {output_file}")
        
        plt.show()
        return fig, axes
    
    def plot_cross_sections(self, snapshot_idx, output_file=None):
        """Create a 2x2 grid showing XY, XZ, YZ projections
        
        Args:
            snapshot_idx: which snapshot to plot
            output_file: save to file if specified
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        axes = axes.flatten()
        
        projections = ['xy', 'xz', 'yz']
        labels = ['XY Plane', 'XZ Plane', 'YZ Plane']
        
        x, y, z, temp = self.extract_2d_data(snapshot_idx)
        
        # First three: projections
        for ax_idx, (proj, label) in enumerate(zip(projections, labels)):
            ax = axes[ax_idx]
            
            if proj == 'xy':
                coord1, coord2, l1, l2 = x, y, 'X', 'Y'
            elif proj == 'xz':
                coord1, coord2, l1, l2 = x, z, 'X', 'Z'
            elif proj == 'yz':
                coord1, coord2, l1, l2 = y, z, 'Y', 'Z'
            
            scatter = ax.scatter(coord1, coord2, c=temp, cmap='hot', s=80, alpha=0.8, edgecolors='none')
            ax.set_xlabel(f'{l1} [m]', fontsize=11)
            ax.set_ylabel(f'{l2} [m]', fontsize=11)
            ax.set_title(label, fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.2)
            ax.set_aspect('equal')
        
        # Fourth: temperature distribution histogram
        ax = axes[3]
        ax.hist(temp, bins=50, color='crimson', alpha=0.7, edgecolor='black')
        ax.set_xlabel('Temperature (K)', fontsize=11)
        ax.set_ylabel('Frequency', fontsize=11)
        ax.set_title('Temperature Distribution', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.2, axis='y')
        
        sol_key = self.solution_keys[snapshot_idx]
        fig.suptitle(f'Multi-Projection View - {sol_key}', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if output_file:
            plt.savefig(output_file, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {output_file}")
        
        plt.show()
        return fig, axes
    
    def close(self):
        """Close HDF5 file"""
        if self.file:
            self.file.close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, *args):
        self.close()


def main():
    """Command-line interface"""
    if len(sys.argv) < 2:
        print("Usage:")
        print(f"  {sys.argv[0]} <slices_solid.h5> single [snapshot_idx] [projection] [--max-snapshots N]")
        print(f"  {sys.argv[0]} <slices_solid.h5> grid [projection] [--max-snapshots N]")
        print(f"  {sys.argv[0]} <slices_solid.h5> cross [snapshot_idx] [--max-snapshots N]")
        print()
        print("Examples:")
        print(f"  {sys.argv[0]} slices_solid.h5 single 0 xy --max-snapshots 5")
        print(f"  {sys.argv[0]} slices_solid.h5 grid xy --max-snapshots 4")
        print(f"  {sys.argv[0]} slices_solid.h5 cross 1 --max-snapshots 5")
        print()
        print("Default: max_snapshots=5")
        sys.exit(1)
    
    filepath = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else 'grid'
    
    # Parse max_snapshots from arguments
    max_snapshots = 5
    if '--max-snapshots' in sys.argv:
        idx = sys.argv.index('--max-snapshots')
        if idx + 1 < len(sys.argv):
            max_snapshots = int(sys.argv[idx + 1])
    
    try:
        with CHT_2DPlotter(filepath, max_snapshots=max_snapshots) as plotter:
            
            if mode == 'single':
                snapshot_idx = int(sys.argv[3]) if len(sys.argv) > 3 else 0
                projection = sys.argv[4] if len(sys.argv) > 4 else 'xy'
                output_file = f'temp_snapshot_{snapshot_idx}_{projection}.png'
                plotter.plot_single_snapshot(snapshot_idx, projection, output_file)
            
            elif mode == 'grid':
                projection = sys.argv[3] if len(sys.argv) > 3 else 'xy'
                output_file = f'temp_all_snapshots_{projection}.png'
                plotter.plot_all_snapshots_grid(projection, output_file)
            
            elif mode == 'cross':
                snapshot_idx = int(sys.argv[3]) if len(sys.argv) > 3 else 0
                output_file = f'temp_cross_snapshot_{snapshot_idx}.png'
                plotter.plot_cross_sections(snapshot_idx, output_file)
            
            else:
                print(f"ERROR: Unknown mode '{mode}'. Use 'single', 'grid', or 'cross'")
                sys.exit(1)
    
    except Exception as e:
        print(f"\nERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()