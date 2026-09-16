#!/usr/bin/env python3
"""
Inspect the structure of twall.h5 HDF5 file
"""

import h5py
import numpy as np

def inspect_hdf5(filepath):
    """Recursively print HDF5 structure with dimensions and dtypes"""
    
    def print_attrs(name, obj):
        """Print structure and attributes"""
        indent = "  " * (name.count('/') + 1)
        if isinstance(obj, h5py.Dataset):
            print(f"{indent}📊 {name}")
            print(f"{indent}   Shape: {obj.shape}, dtype: {obj.dtype}")
            # Print sample values for small arrays
            if obj.size <= 10:
                print(f"{indent}   Data: {obj[()]}")
            else:
                data = obj[()]
                print(f"{indent}   Min: {data.min():.6f}, Max: {data.max():.6f}, Mean: {data.mean():.6f}")
        elif isinstance(obj, h5py.Group):
            print(f"{indent}📁 {name}/")
    
    with h5py.File(filepath, 'r') as f:
        print(f"📋 File: {filepath}")
        print(f"Root keys: {list(f.keys())}\n")
        
        # Recursively print all structure
        f.visititems(print_attrs)
        
        # Print summary
        print("\n" + "="*60)
        print("SUMMARY:")
        print("="*60)
        for key in f.keys():
            obj = f[key]
            if isinstance(obj, h5py.Dataset):
                print(f"Dataset: {key} | Shape: {obj.shape} | dtype: {obj.dtype}")
            elif isinstance(obj, h5py.Group):
                print(f"Group: {key}/ | Contains: {list(obj.keys())}")

if __name__ == '__main__':
    import sys
    filepath = sys.argv[1] if len(sys.argv) > 1 else 'twall.h5'
    try:
        inspect_hdf5(filepath)
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()