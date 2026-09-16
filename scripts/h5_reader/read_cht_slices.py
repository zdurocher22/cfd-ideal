#!/usr/bin/env python3
"""
US3D CHT slices_solid.h5 reader - handles trajectory format
"""

import h5py
import numpy as np
from pathlib import Path
import sys


class CHT_SliceReader_Traj:
    """Read US3D CHT trajectory-based slices_solid.h5 files"""
    
    def __init__(self, filepath):
        self.filepath = Path(filepath)
        if not self.filepath.exists():
            raise FileNotFoundError(f"File not found: {filepath}")
        
        self.file = h5py.File(self.filepath, 'r')
        self.solution_keys = sorted([k for k in self.file.keys() 
                                     if k.startswith('Solution_Data_')])
    
    def print_summary(self):
        """Print comprehensive summary"""
        print("\n" + "="*70)
        print(f"US3D CHT Solid Solution File (Trajectory Format)")
        print("="*70)
        print(f"File:              {self.filepath.name}")
        print(f"Size:              {self.filepath.stat().st_size / 1e6:.2f} MB")
        print(f"Trajectory points: {len(self.solution_keys)}")
        
        print("\n" + "-"*70)
        print("FILE STRUCTURE")
        print("-"*70)
        self._print_root_structure()
        
        print("\n" + "-"*70)
        print("GRID DATA (Static Mesh)")
        print("-"*70)
        self._print_grid_data()
        
        print("\n" + "-"*70)
        print("HEADER (Metadata)")
        print("-"*70)
        self._print_header()
        
        print("\n" + "-"*70)
        print("SOLUTION DATA (Temperature Evolution)")
        print("-"*70)
        self._print_solution_evolution()
        
        print("\n" + "="*70 + "\n")
    
    def _print_root_structure(self):
        """List root-level groups"""
        root_groups = list(self.file.keys())
        for group_name in sorted(root_groups):
            group = self.file[group_name]
            n_items = len(group)
            print(f"  📁 {group_name:30s} ({n_items:2d} items)")
    
    def _print_grid_data(self):
        """Analyze mesh information"""
        if 'Grid_Data' not in self.file:
            print("(Grid_Data not found)")
            return
        
        grid = self.file['Grid_Data']
        print(f"Grid_Data contents:")
        
        for key in sorted(grid.keys()):
            obj = grid[key]
            if isinstance(obj, h5py.Dataset):
                shape_str = "x".join([str(s) for s in obj.shape])
                dtype = str(obj.dtype)
                print(f"  📊 {key:25s} | shape=({shape_str:20s}) | dtype={dtype}")
                
                # Provide interpretation
                if key.lower() in ['nodes', 'coordinates', 'coords']:
                    n_nodes = obj.shape[0]
                    data = obj[()]
                    print(f"       → {n_nodes} solid nodes")
                    print(f"       → X: [{data[:, 0].min():.4e}, {data[:, 0].max():.4e}]")
                    print(f"       → Y: [{data[:, 1].min():.4e}, {data[:, 1].max():.4e}]")
                    print(f"       → Z: [{data[:, 2].min():.4e}, {data[:, 2].max():.4e}]")
                
                elif key.lower() in ['connectivity', 'elements', 'cells']:
                    n_elems = obj.shape[0]
                    print(f"       → {n_elems} solid elements")
                
                elif key.lower() in ['material', 'zone', 'material_id']:
                    data = obj[()]
                    unique_mats = np.unique(data)
                    print(f"       → {len(unique_mats)} unique materials: {unique_mats}")
    
    def _print_header(self):
        """Analyze metadata"""
        if 'Header' not in self.file:
            print("(Header not found)")
            return
        
        header = self.file['Header']
        
        # Print datasets
        for key in sorted(header.keys()):
            obj = header[key]
            if isinstance(obj, h5py.Dataset):
                dtype = str(obj.dtype)
                shape_str = "x".join([str(s) for s in obj.shape]) if obj.shape else "scalar"
                
                if obj.shape == ():  # scalar
                    val = obj[()]
                    print(f"  {key:30s} = {val} ({dtype})")
                else:
                    print(f"  {key:30s} | shape=({shape_str:15s}) | dtype={dtype}")
        
        # Print attributes
        if header.attrs:
            print(f"\n  Header attributes:")
            for attr_key, attr_val in header.attrs.items():
                print(f"    {attr_key:28s} = {attr_val}")
    
    def _print_solution_evolution(self):
        """Analyze temperature over trajectory"""
        if not self.solution_keys:
            print("(No solution data found)")
            return
        
        times = []
        t_max_list = []
        t_min_list = []
        t_mean_list = []
        
        for sol_key in self.solution_keys:
            sol_group = self.file[sol_key]
            
            # Get time if available
            if 'time' in sol_group:
                times.append(float(sol_group['time'][()]))
            elif 'Time' in sol_group:
                times.append(float(sol_group['Time'][()]))
            else:
                times.append(None)
            
            # Get temperature
            temp_keys = [k for k in sol_group.keys() 
                        if 'temp' in k.lower() or k.lower() == 't']
            
            if temp_keys:
                temp = sol_group[temp_keys[0]][()]
                if temp.size > 0:
                    t_max_list.append(np.max(temp))
                    t_min_list.append(np.min(temp))
                    t_mean_list.append(np.mean(temp))
        
        times = np.array(times)
        t_max_list = np.array(t_max_list)
        t_min_list = np.array(t_min_list)
        t_mean_list = np.array(t_mean_list)
        
        print(f"Total trajectory points: {len(self.solution_keys)}")
        
        if len(times) > 0 and times[0] is not None:
            print(f"Time range:              {times[0]:.6e} s → {times[-1]:.6e} s")
            dt_mean = np.mean(np.diff(times[times != None]))
            print(f"Avg time step:           {dt_mean:.6e} s")
        else:
            print("(Time data not available)")
        
        if len(t_max_list) > 0:
            print(f"\nTemperature at first snapshot:")
            print(f"  T_max   = {t_max_list[0]:8.2f} K")
            print(f"  T_min   = {t_min_list[0]:8.2f} K")
            print(f"  T_mean  = {t_mean_list[0]:8.2f} K")
            
            print(f"\nTemperature at last snapshot:")
            print(f"  T_max   = {t_max_list[-1]:8.2f} K")
            print(f"  T_min   = {t_min_list[-1]:8.2f} K")
            print(f"  T_mean  = {t_mean_list[-1]:8.2f} K")
            
            # Change
            dT_max = t_max_list[-1] - t_max_list[0]
            dT_mean = t_mean_list[-1] - t_mean_list[0]
            print(f"\nTotal temperature change:")
            print(f"  ΔT_max  = {dT_max:+8.2f} K")
            print(f"  ΔT_mean = {dT_mean:+8.2f} K")
        
        # Inspect first solution structure
        print(f"\nFirst solution snapshot ({self.solution_keys[0]}) contains:")
        first_sol = self.file[self.solution_keys[0]]
        for key in sorted(first_sol.keys()):
            obj = first_sol[key]
            if isinstance(obj, h5py.Dataset):
                shape_str = "x".join([str(s) for s in obj.shape]) if obj.shape else "scalar"
                dtype = str(obj.dtype)
                print(f"  📊 {key:25s} | shape=({shape_str:20s}) | dtype={dtype}")
    
    def close(self):
        """Close file"""
        if self.file:
            self.file.close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, *args):
        self.close()


def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <slices_solid.h5>")
        sys.exit(1)
    
    filepath = sys.argv[1]
    
    try:
        with CHT_SliceReader_Traj(filepath) as reader:
            reader.print_summary()
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()