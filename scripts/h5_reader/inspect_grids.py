import h5py

def inspect_hdf5(filename):
    with h5py.File(filename, 'r') as f:
        def print_structure(name, obj):
            indent = '  ' * (name.count('/'))
            if isinstance(obj, h5py.Dataset):
                print(f'{indent}{name}: shape={obj.shape}, dtype={obj.dtype}')
            elif isinstance(obj, h5py.Group):
                print(f'{indent}{name}/')
        f.visititems(print_structure)

print('=== GRID.H5 ===')
inspect_hdf5('grid.h5')

print('\n=== CONN.H5 ===')
inspect_hdf5('conn.h5')

print('\n=== Key Dimensions ===')
with h5py.File('grid.h5', 'r') as f:
    print(f'xcn (coordinates): {f["xcn"].shape}')
    xcn_nodes = f['xcn'].shape[0]
    print(f'  -> {xcn_nodes} nodes')
    print(f'iet (elements): {f["iet"].shape}')
    print(f'ifn (faces): {f["ifn"].shape}')
