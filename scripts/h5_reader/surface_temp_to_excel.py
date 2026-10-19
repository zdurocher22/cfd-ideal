#!/usr/bin/env python3
"""
Extract surface temperatures from CHT solid data and write to Excel.
Uses hardcoded logic specific to slices_solid.h5 structure:
- Most recent data in leftmost column of each Solution_Data sheet
- First 199 entries are surface data (tail to nose)
- Extracts surface coordinates from grid_solid.h5
- Extracts fluid wall coordinates from grid.h5
- Interpolates solid surface temps onto fluid grid
- Formats as: Solid X/Y, Fluid X/Y, Position, Snapshot1 Temp, ...

Usage:
    python surface_temp_to_excel.py <slices_solid.h5> [grid_solid.h5] [grid.h5] [output_excel_file]
"""

import h5py
import numpy as np
import sys
from pathlib import Path
import openpyxl
from openpyxl.utils import get_column_letter
from scipy.interpolate import interp1d
from datetime import datetime
import time
import gc


# ============================================================================
# CONFIGURATION
# ============================================================================
# TOTAL_3D_CELLS is calculated dynamically from grid.h5:
# - Grid stores xcn with n_nodes rows (nodal coordinates)
# - twall.h5 stores cell-centered data with n_nodes - 2 rows
# - The 2 extra nodes represent boundary/ghost nodes excluded from cell data
# - Example: grid_example.h5 has 44,202 nodes → twall has 44,200 cells
TOTAL_3D_CELLS = None  # Set dynamically by reading grid file
# ============================================================================


def get_total_3d_cells(grid_file):
    """
    Determine total number of 3D cells from grid.h5.
    
    Logic:
    - Read xcn dataset to get number of nodes
    - Total cells = nodes - 2 (boundary/ghost nodes excluded)
    
    Args:
        grid_file: Path to grid.h5 file
    
    Returns:
        Number of cells (int)
    """
    with h5py.File(grid_file, 'r') as f:
        if 'xcn' not in f.keys():
            raise ValueError(f"xcn dataset not found in {grid_file}. Available keys: {list(f.keys())}")
        
        xcn = f['xcn'][()]
        n_nodes = xcn.shape[0]
        n_cells = n_nodes - 2
        
        print(f"Grid xcn has {n_nodes} nodes → {n_cells} cells (boundary nodes excluded)")
        return n_cells


def extract_fluid_wall_coordinates(grid_file):
    """
    Extract fluid wall boundary coordinates from grid.h5.
    
    Logic:
    - Reads xcn dataset from grid.h5
    - First 120 entries, first 2 columns: x and y coordinates
    - Average between consecutive nodes to get 119 face-centered values
    
    Args:
        grid_file: Path to grid.h5 file
    
    Returns:
        Tuple of (x_coords, y_coords) with 119 face-centered values each
    """
    with h5py.File(grid_file, 'r') as f:
        if 'xcn' not in f.keys():
            raise ValueError(f"xcn dataset not found in {grid_file}. Available keys: {list(f.keys())}")
        
        xcn = f['xcn'][()]
        
        # Extract first 120 entries from first 2 columns
        x_nodal = xcn[:120, 0]  # x coordinates
        y_nodal = xcn[:120, 1]  # y coordinates
        
        # Average between consecutive nodes to get face-centered values (119 values)
        x_face_centered = (x_nodal[:-1] + x_nodal[1:]) / 2
        y_face_centered = (y_nodal[:-1] + y_nodal[1:]) / 2
        
        print(f"Extracted {len(x_face_centered)} fluid wall face-centered coordinates")
        
        return x_face_centered, y_face_centered


def interpolate_to_fluid_grid(solid_x, solid_y, solid_temps, fluid_x, fluid_y):
    """
    Interpolate solid surface temperatures onto fluid grid.
    
    Uses 1D interpolation along the wall surface (x-coordinate based).
    Assumes both grids are ordered from tail (x_min) to nose (x_max).
    
    Args:
        solid_x: Array of 199 solid wall face-centered x coordinates
        solid_y: Array of 199 solid wall face-centered y coordinates
        solid_temps: Array of shape (199, n_snapshots) with solid surface temps
        fluid_x: Array of 119 fluid wall face-centered x coordinates
        fluid_y: Array of 119 fluid wall face-centered y coordinates
    
    Returns:
        Array of shape (119, n_snapshots) with interpolated temperatures
    """
    n_snapshots = solid_temps.shape[1]
    fluid_temps = np.zeros((len(fluid_x), n_snapshots))
    
    # Create parameterization based on arc length or just use x-coordinates
    # Assuming x increases monotonically from tail to nose
    solid_param = np.arange(len(solid_x))
    fluid_param = np.arange(len(fluid_x))
    
    # Scale fluid_param to match solid_param range
    fluid_param_scaled = fluid_param * (len(solid_x) - 1) / (len(fluid_x) - 1)
    
    # Interpolate each snapshot
    for snap_idx in range(n_snapshots):
        # Create interpolation function for this snapshot
        # Use bounds_error=False to allow extrapolation at edges
        interp_func = interp1d(solid_param, solid_temps[:, snap_idx], 
                               kind='cubic', bounds_error=False, fill_value='extrapolate')
        
        # Evaluate at fluid grid points
        fluid_temps[:, snap_idx] = interp_func(fluid_param_scaled)
    
    print(f"Interpolated temperatures from {len(solid_x)} solid points to {len(fluid_x)} fluid points")
    
    return fluid_temps


def extract_surface_coordinates(grid_file):
    """
    Extract surface coordinates from grid_solid.h5.
    
    Logic:
    - Reads nodal coordinates from the grid file
    - First 200 entries are surface nodes (tail to nose)
    - Average between consecutive nodes to get 199 face-centered values
    
    Supports multiple formats:
    - grid.h5 / grid_solid.h5: xcn dataset directly
    - grid77.h5: Grid_Data group with coordinate datasets
    
    Args:
        grid_file: Path to grid file (grid_solid.h5, grid.h5, or grid77.h5)
    
    Returns:
        Tuple of (x_coords, y_coords) with 199 face-centered values each
    """
    with h5py.File(grid_file, 'r') as f:
        # Determine which format the grid file uses
        if 'xcn' in f.keys():
            # Format: grid.h5 or grid_solid.h5
            xcn = f['xcn'][()]
            x_nodal = xcn[:200, 0]  # x coordinates
            y_nodal = xcn[:200, 1]  # y coordinates
        elif 'Grid_Data' in f.keys():
            # Format: grid77.h5 or similar
            x_nodal = f['Grid_Data']['x-coordinate'][()].flatten()[:200]
            y_nodal = f['Grid_Data']['y-coordinate'][()].flatten()[:200]
        else:
            raise ValueError(f"Grid file format not recognized. Available keys: {list(f.keys())}")
        
        # Average between consecutive nodes to get face-centered values (199 values)
        x_face_centered = (x_nodal[:-1] + x_nodal[1:]) / 2
        y_face_centered = (y_nodal[:-1] + y_nodal[1:]) / 2
        
        print(f"Extracted {len(x_face_centered)} face-centered surface coordinates")
        
        return x_face_centered, y_face_centered


def extract_surface_temperatures(h5_file):
    """
    Extract surface temperatures from solution data sheets.
    
    Logic:
    - Each Solution_Data_* group contains temperature data
    - Leftmost column (column 0) has the most recent data
    - First 199 entries in that column are surface data (tail to nose)
    
    Args:
        h5_file: Path to slices_solid.h5 file
    
    Returns:
        Tuple of (surface_temps, solution_keys)
        surface_temps: Array of shape (199, n_snapshots) with temps
        solution_keys: List of solution snapshot names
    """
    with h5py.File(h5_file, 'r') as f:
        # Get all solution keys (snapshots)
        solution_keys = sorted([k for k in f.keys() if k.startswith('Solution_Data_')])
        
        if not solution_keys:
            raise ValueError("No Solution_Data_ keys found in HDF5 file")
        
        print(f"Found {len(solution_keys)} snapshots")
        
        n_surface_points = 199
        surface_temps = np.zeros((n_surface_points, len(solution_keys)))
        
        # Extract surface data from each snapshot
        for col_idx, sol_key in enumerate(solution_keys):
            print(f"Processing {sol_key} ({col_idx+1}/{len(solution_keys)})...")
            
            # Get the T dataset from this solution
            T_data = f[sol_key]['T'][()]
            
            # T_data shape is (n_elements, n_nodes_per_elem)
            # Leftmost column (column 0) has most recent data
            leftmost_col = T_data[:, 0]
            
            # First 199 entries are surface data
            surface_temps[:, col_idx] = leftmost_col[:n_surface_points]
        
        return surface_temps, solution_keys


def write_twall_excel(fluid_temps, solution_keys, output_file, total_cells):
    """
    Write extended twall temperature data to Excel file.
    
    Creates a table where:
    - Each column is a snapshot/solution
    - Each row is a grid cell (extended to total_cells with zeros)
    - First rows (1 to total_cells-99) are filled with zeros (padding)
    - Last 99 rows contain the interpolated surface temperatures
    
    Args:
        fluid_temps: Array of shape (99, n_snapshots) with interpolated temps
        solution_keys: List of solution snapshot names
        output_file: Path to output Excel file
        total_cells: Total number of cells in 3D grid
    """
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "twall"
    
    n_snapshots = fluid_temps.shape[1]
    n_padding = total_cells - fluid_temps.shape[0]
    
    # Write header row with snapshot names
    for col_idx, sol_key in enumerate(solution_keys, start=1):
        col_letter = get_column_letter(col_idx)
        ws[f'{col_letter}1'] = sol_key
        cell = ws[f'{col_letter}1']
        cell.font = openpyxl.styles.Font(bold=True, color="FFFFFF")
        cell.fill = openpyxl.styles.PatternFill(start_color="366092", end_color="366092", fill_type="solid")
    
    # Write temperature data - extended to total_cells
    for row_idx in range(total_cells):
        for col_idx in range(n_snapshots):
            col_letter = get_column_letter(col_idx + 1)
            
            if row_idx < n_padding:
                # Padding with zeros at the beginning
                temp_value = 0.0
            else:
                # Temperature data at the end (from the fluid_temps array)
                fluid_idx = row_idx - n_padding
                temp_value = fluid_temps[fluid_idx, col_idx]
            
            ws[f'{col_letter}{row_idx + 2}'] = float(temp_value)
    
    # Adjust column widths
    for col_idx in range(1, n_snapshots + 1):
        col_letter = get_column_letter(col_idx)
        ws.column_dimensions[col_letter].width = 12
    
    # Save workbook
    wb.save(output_file)
    print(f"[OK] twall file: {total_cells} rows × {n_snapshots} columns")
    print(f"[OK] Padding (zeros): rows 1-{n_padding}, Surface data: rows {n_padding+1}-{total_cells}")
    print(f"[OK] Output file: {output_file}")


def write_twall_hdf5(fluid_temps, solution_keys, output_file, total_cells):
    """
    Write twall temperature data to HDF5 file(s).
    
    For each snapshot, creates a separate HDF5 file with a single 'twall' dataset.
    Dataset shape: (total_cells, 1) matching standard twall.h5 format
    
    Layout: Zeros first (rows 1 to total_cells-99), then temperature data (last 99 rows)
    
    File naming: {base}_twall_Solution_Data_{index:03d}.h5
    
    Args:
        fluid_temps: Array of shape (99, n_snapshots) with interpolated temps
        solution_keys: List of solution snapshot names (e.g., 'Solution_Data_0')
        output_file: Base output file path (used for directory and naming)
        total_cells: Total number of cells in 3D grid
    """
    output_path = Path(output_file)
    output_dir = output_path.parent
    base_name = output_path.stem.replace('_twall', '')  # Remove _twall suffix if present
    
    n_snapshots = fluid_temps.shape[1]
    n_padding = total_cells - fluid_temps.shape[0]
    
    print(f"\nWriting HDF5 files:")
    
    for col_idx in range(n_snapshots):
        # Extract snapshot index from solution key (e.g., 'Solution_Data_5' -> '005')
        sol_key = solution_keys[col_idx]
        try:
            snap_idx = int(sol_key.split('_')[-1])
            snap_idx_str = f"{snap_idx:03d}"
        except (ValueError, IndexError):
            snap_idx_str = f"{col_idx:03d}"
        
        # Create output filename
        h5_filename = f"{base_name}_twall_Solution_Data_{snap_idx_str}.h5"
        h5_filepath = output_dir / h5_filename
        
        # Create padded column data - zeros first, then temperature data
        padded_column = np.zeros((total_cells, 1), dtype=np.float64)
        padded_column[n_padding:, 0] = fluid_temps[:, col_idx]
        
        # Write to HDF5 file with retry logic
        max_retries = 5
        retry_count = 0
        written = False
        
        while retry_count < max_retries and not written:
            try:
                with h5py.File(str(h5_filepath), 'w') as f:
                    f.create_dataset('twall', data=padded_column, dtype=np.float64)
                    
                    # Add metadata attributes
                    f.attrs['description'] = f'Interpolated surface temperatures extended to full 3D grid'
                    f.attrs['source_solution'] = sol_key
                    f.attrs['creation_time'] = datetime.now().isoformat()
                    f.attrs['total_cells'] = total_cells
                    f.attrs['surface_points'] = fluid_temps.shape[0]
                    f.attrs['columns'] = 1
                    f.attrs['padding_rows'] = n_padding
                
                written = True
                print(f"  [OK] {h5_filename}: shape {padded_column.shape}, padding={n_padding}, surface={fluid_temps.shape[0]}")
            except OSError as e:
                retry_count += 1
                if retry_count < max_retries:
                    sleep_time = 0.2 * (2 ** (retry_count - 1))  # Exponential backoff: 0.2, 0.4, 0.8, 1.6, 3.2s
                    print(f"  [RETRY] {h5_filename}: write attempt {retry_count} failed, retrying in {sleep_time:.1f}s...")
                    time.sleep(sleep_time)
                    gc.collect()  # Force garbage collection on retry
                else:
                    print(f"  [FAIL] {h5_filename}: failed after {max_retries} attempts")
                    # Don't raise, just skip this file and continue


def write_to_excel(solid_x, solid_y, fluid_x, fluid_y, solid_temps, fluid_temps, solution_keys, output_file):
    """
    Write surface temperature data to Excel file.
    
    Format:
    - Column A: Solid X coordinate (face-centered)
    - Column B: Solid Y coordinate (face-centered)
    - Column C: Fluid X coordinate (face-centered)
    - Column D: Fluid Y coordinate (face-centered)
    - Column E: Position (1-99 for fluid grid)
    - Columns F+: Temperature for each snapshot (interpolated to fluid grid)
    
    Args:
        solid_x: Array of 199 solid wall face-centered x coordinates
        solid_y: Array of 199 solid wall face-centered y coordinates
        fluid_x: Array of 99 fluid wall face-centered x coordinates
        fluid_y: Array of 99 fluid wall face-centered y coordinates
        solid_temps: Array of shape (199, n_snapshots)
        fluid_temps: Array of shape (99, n_snapshots) with interpolated temps
        solution_keys: List of solution snapshot names
        output_file: Path to output Excel file
    """
    wb = openpyxl.Workbook()
    
    # Sheet 1: Fluid grid with interpolated temperatures
    ws_fluid = wb.active
    ws_fluid.title = "Interpolated_Fluid"
    
    # Write header row
    ws_fluid['A1'] = "Solid X"
    ws_fluid['B1'] = "Solid Y"
    ws_fluid['C1'] = "Fluid X"
    ws_fluid['D1'] = "Fluid Y"
    ws_fluid['E1'] = "Position"
    
    for col_idx, sol_key in enumerate(solution_keys, start=6):
        col_letter = get_column_letter(col_idx)
        ws_fluid[f'{col_letter}1'] = f"{sol_key} (Interp)"
    
    # Format header row
    for col in range(1, len(solution_keys) + 6):
        col_letter = get_column_letter(col)
        cell = ws_fluid[f'{col_letter}1']
        cell.font = openpyxl.styles.Font(bold=True, color="FFFFFF")
        cell.fill = openpyxl.styles.PatternFill(start_color="366092", end_color="366092", fill_type="solid")
    
    # Write data rows - use fluid grid (119 points)
    for row_idx in range(fluid_temps.shape[0]):
        # Map fluid grid point to closest solid grid point for solid coordinates
        solid_idx = int(round(row_idx * (len(solid_x) - 1) / (len(fluid_x) - 1)))
        solid_idx = min(solid_idx, len(solid_x) - 1)
        
        ws_fluid[f'A{row_idx + 2}'] = float(solid_x[solid_idx])
        ws_fluid[f'B{row_idx + 2}'] = float(solid_y[solid_idx])
        ws_fluid[f'C{row_idx + 2}'] = float(fluid_x[row_idx])
        ws_fluid[f'D{row_idx + 2}'] = float(fluid_y[row_idx])
        ws_fluid[f'E{row_idx + 2}'] = row_idx + 1
        
        # Interpolated temperature for each snapshot
        for col_idx in range(len(solution_keys)):
            col_letter = get_column_letter(col_idx + 6)
            temp_value = fluid_temps[row_idx, col_idx]
            ws_fluid[f'{col_letter}{row_idx + 2}'] = float(temp_value)
    
    # Sheet 2: Solid grid original data
    ws_solid = wb.create_sheet(title="Solid_Original")
    
    # Write header row
    ws_solid['A1'] = "Solid X"
    ws_solid['B1'] = "Solid Y"
    ws_solid['C1'] = "Position"
    
    for col_idx, sol_key in enumerate(solution_keys, start=4):
        col_letter = get_column_letter(col_idx)
        ws_solid[f'{col_letter}1'] = sol_key
    
    # Format header row
    for col in range(1, len(solution_keys) + 4):
        col_letter = get_column_letter(col)
        cell = ws_solid[f'{col_letter}1']
        cell.font = openpyxl.styles.Font(bold=True, color="FFFFFF")
        cell.fill = openpyxl.styles.PatternFill(start_color="70AD47", end_color="70AD47", fill_type="solid")
    
    # Write data rows
    for row_idx in range(solid_temps.shape[0]):
        ws_solid[f'A{row_idx + 2}'] = float(solid_x[row_idx])
        ws_solid[f'B{row_idx + 2}'] = float(solid_y[row_idx])
        ws_solid[f'C{row_idx + 2}'] = row_idx + 1
        
        # Temperature for each snapshot
        for col_idx in range(len(solution_keys)):
            col_letter = get_column_letter(col_idx + 4)
            temp_value = solid_temps[row_idx, col_idx]
            ws_solid[f'{col_letter}{row_idx + 2}'] = float(temp_value)
    
    # Adjust column widths for both sheets
    for ws in [ws_fluid, ws_solid]:
        ws.column_dimensions['A'].width = 12
        ws.column_dimensions['B'].width = 12
        ws.column_dimensions['C'].width = 12
        if ws == ws_fluid:
            ws.column_dimensions['D'].width = 12
            ws.column_dimensions['E'].width = 12
            for col_idx in range(6, len(solution_keys) + 6):
                col_letter = get_column_letter(col_idx)
                ws.column_dimensions[col_letter].width = 14
        else:
            ws.column_dimensions['C'].width = 12
            for col_idx in range(4, len(solution_keys) + 4):
                col_letter = get_column_letter(col_idx)
                ws.column_dimensions[col_letter].width = 14
    
    # Save workbook
    wb.save(output_file)
    print(f"\n[OK] Successfully wrote {solid_temps.shape[0]} solid surface points")
    print(f"[OK] Successfully interpolated to {fluid_temps.shape[0]} fluid surface points")
    print(f"[OK] Output file: {output_file}")


def main():
    """Command-line interface"""
    if len(sys.argv) < 2:
        print("Usage: python surface_temp_to_excel.py <slices_solid.h5> [grid_solid.h5] [grid.h5] [output_excel_file]")
        print("\nExample:")
        print("  python surface_temp_to_excel.py slices_solid.h5")
        print("  python surface_temp_to_excel.py slices_solid.h5 grid_solid.h5")
        print("  python surface_temp_to_excel.py slices_solid.h5 grid_solid.h5 grid.h5")
        print("  python surface_temp_to_excel.py slices_solid.h5 grid_solid.h5 grid.h5 output.xlsx")
        sys.exit(1)
    
    h5_file = sys.argv[1]
    grid_solid_file = None
    grid_fluid_file = None
    output_excel = None
    
    # Parse remaining arguments
    if len(sys.argv) >= 3:
        if sys.argv[2].endswith('.h5'):
            grid_solid_file = sys.argv[2]
        else:
            output_excel = sys.argv[2]
    
    if len(sys.argv) >= 4:
        if sys.argv[3].endswith('.h5'):
            if grid_solid_file is None:
                grid_solid_file = sys.argv[3]
            else:
                grid_fluid_file = sys.argv[3]
        else:
            output_excel = sys.argv[3]
    
    if len(sys.argv) >= 5:
        output_excel = sys.argv[4]
    
    # Auto-detect grid files if not specified
    parent_dir = Path(h5_file).parent
    
    if grid_solid_file is None:
        grid_solid_file_path = parent_dir / 'grid_solid.h5'
        if grid_solid_file_path.exists():
            grid_solid_file = str(grid_solid_file_path)
    
    if grid_fluid_file is None:
        grid_fluid_file_path = parent_dir / 'grid.h5'
        if grid_fluid_file_path.exists():
            grid_fluid_file = str(grid_fluid_file_path)
    
    # Verify input files exist
    h5_path = Path(h5_file)
    if not h5_path.exists():
        print(f"Error: File not found: {h5_file}")
        sys.exit(1)
    
    if grid_solid_file and not Path(grid_solid_file).exists():
        print(f"Error: Grid file not found: {grid_solid_file}")
        sys.exit(1)
    
    if grid_fluid_file and not Path(grid_fluid_file).exists():
        print(f"Error: Fluid grid file not found: {grid_fluid_file}")
        sys.exit(1)
    
    if output_excel is None:
        output_excel = str(h5_path.stem) + "_surface_interp.xlsx"
    
    try:
        # Determine total cells from grid.h5
        total_cells = None
        if grid_fluid_file:
            print(f"Reading fluid grid file: {grid_fluid_file}\n")
            total_cells = get_total_3d_cells(grid_fluid_file)
        else:
            print("Error: grid.h5 file required to determine total cells")
            sys.exit(1)
        
        print(f"Reading HDF5 file: {h5_file}\n")
        surface_temps, solution_keys = extract_surface_temperatures(h5_file)
        
        # Extract solid surface coordinates
        solid_x = None
        solid_y = None
        if grid_solid_file:
            print(f"Reading solid grid file: {grid_solid_file}\n")
            solid_x, solid_y = extract_surface_coordinates(grid_solid_file)
        else:
            print("Warning: grid_solid.h5 not found - solid coordinates will be zeros")
            solid_x = np.zeros(199)
            solid_y = np.zeros(199)
        
        # Extract fluid wall coordinates and interpolate
        fluid_x = None
        fluid_y = None
        fluid_temps = None
        if grid_fluid_file:
            fluid_x, fluid_y = extract_fluid_wall_coordinates(grid_fluid_file)
            
            print(f"\nInterpolating temperatures...\n")
            fluid_temps = interpolate_to_fluid_grid(solid_x, solid_y, surface_temps, fluid_x, fluid_y)
        else:
            print("Warning: grid.h5 not found - fluid grid interpolation skipped")
            fluid_x = np.zeros(99)
            fluid_y = np.zeros(99)
            fluid_temps = np.zeros((99, len(solution_keys)))
        
        print(f"\nWriting to Excel...")
        write_to_excel(solid_x, solid_y, fluid_x, fluid_y, surface_temps, fluid_temps, solution_keys, output_excel)
        
        # Generate twall file with extended grid
        twall_output = str(h5_path.stem) + "_twall.xlsx"
        print(f"\nGenerating twall Excel file...")
        write_twall_excel(fluid_temps, solution_keys, twall_output, total_cells)
        
        # Generate HDF5 files with extended grid (one per snapshot)
        twall_h5_output = str(h5_path.parent / (h5_path.stem + "_twall.h5"))
        print(f"\nGenerating twall HDF5 files...")
        gc.collect()  # Free resources before writing many HDF5 files
        write_twall_hdf5(fluid_temps, solution_keys, twall_h5_output, total_cells)
        
    except Exception as e:
        print(f"\nERROR: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()

