#!/usr/bin/env python3
"""
Map surface temperatures from solid grid (slices_solid.h5) to fluid grid (twall.h5)

Workflow:
1. Read surface temperatures from slices_solid.h5 (solid grid data at interface)
2. Extract surface coordinates from slices_solid.h5 grid
3. Extract surface coordinates from fluid grid (grid.h5)
4. Use spatial matching to map temperatures from solid surface to fluid surface
5. Write mapped temperatures to twall.h5 (fluid grid format)
"""

import h5py
import numpy as np
from scipy.spatial import cKDTree
from pathlib import Path
import sys


class SolidToFluidMapper:
    """Map surface temperatures from solid grid to fluid grid"""
    
    def __init__(self, grid77_file, conn77_file, slices_solid_file, fluid_grid_file, fluid_conn_file):
        """
        Args:
            grid77_file: Solid grid coordinates (grid77.h5)
            conn77_file: Solid grid connectivity (conn77.h5)
            slices_solid_file: Solid solution data (slices_solid.h5)
            fluid_grid_file: Fluid grid coordinates (grid.h5)
            fluid_conn_file: Fluid grid connectivity (conn.h5)
        """
        self.grid77_file = Path(grid77_file)
        self.conn77_file = Path(conn77_file)
        self.slices_solid_file = Path(slices_solid_file)
        self.fluid_grid_file = Path(fluid_grid_file)
        self.fluid_conn_file = Path(fluid_conn_file)
        
        # Verify all files exist
        for f in [self.grid77_file, self.conn77_file, self.slices_solid_file, 
                  self.fluid_grid_file, self.fluid_conn_file]:
            if not f.exists():
                raise FileNotFoundError(f"File not found: {f}")
    
    def extract_surface_nodes_from_slices(self, snapshot_idx=0):
        """
        Extract surface node coordinates and temperatures from slices_solid.h5
        
        Returns:
            surface_coords: (n_surface_nodes, 3) array of x,y,z coordinates
            surface_temps: (n_surface_nodes,) array of temperatures
        """
        with h5py.File(self.slices_solid_file, 'r') as f:
            # Get coordinates from slices_solid
            x = f['Grid_Data']['x-coordinate'][()]
            y = f['Grid_Data']['y-coordinate'][()]
            z = f['Grid_Data']['z-coordinate'][()]
            
            # Get temperature data
            sol_keys = sorted([k for k in f.keys() if k.startswith('Solution_Data_')])
            sol_key = sol_keys[snapshot_idx]
            temp = f[sol_key]['T'][()]
            
            print(f"Solid grid shapes: x={x.shape}, y={y.shape}, z={z.shape}, T={temp.shape}")
            
            # Flatten all arrays
            x_flat = x.flatten()
            y_flat = y.flatten()
            z_flat = z.flatten()
            temp_flat = temp.flatten()
            
            # Identify surface nodes (valid coordinates with valid temperatures)
            # Sentinel value is typically -999
            valid_mask = (x_flat > -100) & (y_flat > -100) & (z_flat > -100) & (temp_flat > -100)
            
            surface_indices = np.where(valid_mask)[0]
            surface_coords = np.column_stack([
                x_flat[surface_indices],
                y_flat[surface_indices],
                z_flat[surface_indices]
            ])
            surface_temps = temp_flat[surface_indices]
            
            print(f"Extracted {len(surface_temps)} surface nodes from solid grid")
            print(f"Temperature range: {surface_temps.min():.2f} to {surface_temps.max():.2f} K")
            
            return surface_coords, surface_temps
    
    def extract_fluid_surface_nodes(self):
        """
        Extract surface node coordinates from fluid grid (grid.h5)
        
        Uses face data (ifn) to identify boundary nodes (nodes that appear in faces).
        Only these boundary nodes are mapped to twall.
        
        Returns:
            fluid_coords: (n_surface_nodes, 3) array of x,y,z coordinates
            surface_node_indices: indices of surface nodes in full grid
        """
        with h5py.File(self.fluid_grid_file, 'r') as f:
            # Get fluid grid coordinates
            xcn = f['xcn'][()]  # Should be (n_nodes, 3)
            
            # Get face data to identify boundary nodes
            ifn = f['ifn'][()]  # Face node connectivity
            
            print(f"Fluid grid shape: {xcn.shape}")
            print(f"Fluid grid has {xcn.shape[0]} nodes")
            print(f"Fluid grid has {ifn.shape[0]} faces")
            
            # Extract unique node indices that appear in faces
            # These are the boundary/surface nodes
            # Note: face indices are 1-based in many formats, convert to 0-based
            surface_node_indices = np.unique(ifn.flatten())
            surface_node_indices = surface_node_indices[(surface_node_indices > 0) & (surface_node_indices <= xcn.shape[0])]
            surface_node_indices = surface_node_indices - 1  # Convert to 0-based indexing
            
            surface_coords = xcn[surface_node_indices]
            
            print(f"Fluid surface has {len(surface_node_indices)} boundary nodes")
            
            return surface_coords, surface_node_indices
    
    def map_surface_temperatures(self, snapshot_idx=0, method='nearest'):
        """
        Map temperatures from solid surface to fluid surface using spatial proximity
        
        Args:
            snapshot_idx: Which snapshot to extract from slices_solid
            method: 'nearest' for nearest neighbor, 'interpolate' for inverse distance weighting
        
        Returns:
            twall_data: (n_all_fluid_nodes,) array with temperatures on surface, 0 elsewhere
            surface_node_indices: indices of surface nodes (for validation)
        """
        # Extract solid surface data
        solid_coords, solid_temps = self.extract_surface_nodes_from_slices(snapshot_idx)
        
        # Extract fluid surface nodes only
        fluid_coords, surface_indices = self.extract_fluid_surface_nodes()
        
        print(f"\nMapping {len(solid_temps)} solid surface nodes to {len(fluid_coords)} fluid surface nodes...")
        
        if method == 'nearest':
            # Build KD-tree for fast spatial lookup
            tree = cKDTree(solid_coords)
            distances, indices = tree.query(fluid_coords, k=1)
            
            # Get temperatures at nearest neighbors
            surface_temps = solid_temps[indices]
            
            print(f"Nearest neighbor distances - Min: {distances.min():.6f}, Max: {distances.max():.6f}, Mean: {distances.mean():.6f}")
            
        elif method == 'interpolate':
            # Inverse distance weighted interpolation using k nearest neighbors
            tree = cKDTree(solid_coords)
            k = 4  # Use 4 nearest neighbors
            distances, indices = tree.query(fluid_coords, k=k)
            
            # Handle zero distances (exact match)
            weights = np.zeros_like(distances)
            for i in range(k):
                d = distances[:, i]
                zero_mask = d == 0
                weights[zero_mask, i] = 1.0
                nonzero_mask = d > 0
                weights[nonzero_mask, i] = 1.0 / (d[nonzero_mask] + 1e-10)
            
            weights_sum = weights.sum(axis=1, keepdims=True)
            weights /= weights_sum
            
            surface_temps = np.sum(solid_temps[indices] * weights, axis=1)
        
        else:
            raise ValueError(f"Unknown method: {method}")
        
        print(f"Mapped temperature range: {surface_temps.min():.2f} to {surface_temps.max():.2f} K")
        
        return surface_temps, surface_indices
    
    def write_twall(self, output_file, surface_temps, surface_node_indices, total_nodes):
        """
        Write mapped temperatures to twall.h5 file
        
        Creates array with temperatures only at surface nodes, zeros elsewhere.
        
        Args:
            output_file: Path to output twall.h5
            surface_temps: (n_surface_nodes,) array of temperatures at surface
            surface_node_indices: indices of surface nodes in the full grid
            total_nodes: total number of nodes in fluid grid
        """
        # Create array with zeros everywhere, then fill surface values
        twall_full = np.zeros((total_nodes,), dtype='float64')
        twall_full[surface_node_indices] = surface_temps
        
        # Reshape to (n, 1) format to match reference twall.h5
        twall_data = twall_full.reshape(-1, 1)
        
        with h5py.File(output_file, 'w') as f:
            f.create_dataset('twall', data=twall_data, dtype='float64')
        
        print(f"✓ Created {output_file}")
        print(f"  Shape: {twall_data.shape}")
        print(f"  Surface nodes with data: {(twall_data != 0).sum()}")
        print(f"  Temperature range: {twall_data[twall_data != 0].min():.2f} to {twall_data[twall_data != 0].max():.2f} K")


def main():
    if len(sys.argv) < 2:
        print("Usage:")
        print(f"  {sys.argv[0]} <output_twall.h5> [snapshot_idx] [method]")
        print()
        print("Assumes files in current directory:")
        print("  - grid77.h5, conn77.h5 (solid grid)")
        print("  - slices_solid.h5 (solid solution)")
        print("  - grid.h5, conn.h5 (fluid grid)")
        print()
        print("Example:")
        print(f"  {sys.argv[0]} twall.h5 0 nearest")
        sys.exit(1)
    
    output_file = sys.argv[1]
    snapshot_idx = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    method = sys.argv[3] if len(sys.argv) > 3 else 'nearest'
    
    try:
        mapper = SolidToFluidMapper(
            'grid77.h5',
            'conn77.h5',
            'slices_solid.h5',
            'grid.h5',
            'conn.h5'
        )
        
        surface_temps, surface_indices = mapper.map_surface_temperatures(snapshot_idx, method)
        
        # Get total number of nodes in fluid grid
        with h5py.File('grid.h5', 'r') as f:
            total_nodes = f['xcn'].shape[0]
        
        mapper.write_twall(output_file, surface_temps, surface_indices, total_nodes)
        
        print("\n✓ Success!")
        
    except Exception as e:
        print(f"\nERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
