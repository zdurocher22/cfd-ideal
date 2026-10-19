#!/usr/bin/env python3
"""
Read HDF5 file and write data to Excel.
Supports command-line file specification.

Usage:
    python h5_to_excel.py <h5_file> [output_excel_file]

If output_excel_file is not specified, it will be named <h5_file>.xlsx
"""

import h5py
import numpy as np
import sys
from pathlib import Path
import openpyxl
from openpyxl.utils import get_column_letter


def write_dataset_to_sheet(ws, name, dataset, start_row=1):
    """
    Write an HDF5 dataset to an Excel worksheet.
    
    Args:
        ws: openpyxl Worksheet object
        name: Name of the dataset
        dataset: h5py Dataset object
        start_row: Starting row for writing data
    
    Returns:
        Next available row after writing
    """
    data = dataset[()]
    
    # Write dataset title
    ws[f'A{start_row}'] = name
    ws[f'A{start_row}'].font = openpyxl.styles.Font(bold=True, size=11)
    start_row += 1
    
    # Handle different data dimensions
    if data.ndim == 0:
        # Scalar
        ws[f'A{start_row}'] = data.item()
        start_row += 1
    elif data.ndim == 1:
        # 1D array - write as column
        for i, val in enumerate(data):
            ws[f'A{start_row + i}'] = val
        start_row += len(data) + 1
    elif data.ndim == 2:
        # 2D array - write as table
        for i, row in enumerate(data):
            for j, val in enumerate(row):
                ws.cell(row=start_row + i, column=j + 1, value=val)
        start_row += data.shape[0] + 1
    else:
        # Higher dimensional - flatten and write
        flattened = data.flatten()
        for i, val in enumerate(flattened):
            ws[f'A{start_row + i}'] = val
        start_row += len(flattened) + 1
    
    # Add blank row for spacing
    start_row += 1
    return start_row


def h5_to_excel(h5_file, output_excel=None):
    """
    Convert HDF5 file to Excel mirroring file structure.
    
    Args:
        h5_file: Path to HDF5 file
        output_excel: Path to output Excel file (optional)
    """
    h5_path = Path(h5_file)
    
    if not h5_path.exists():
        print(f"Error: File not found: {h5_file}")
        sys.exit(1)
    
    if output_excel is None:
        output_excel = str(h5_path.with_suffix(h5_path.suffix + '.xlsx'))
    
    print(f"Reading HDF5 file: {h5_file}")
    print(f"Output Excel file: {output_excel}")
    
    # Create new workbook
    wb = openpyxl.Workbook()
    wb.remove(wb.active)  # Remove default sheet
    
    sheet_counter = {}  # Track sheet names for uniqueness
    
    with h5py.File(h5_file, 'r') as f:
        print(f"Root keys: {list(f.keys())}\n")
        
        # Helper function to recursively process groups and datasets
        def process_group(group, parent_name=""):
            for key in sorted(group.keys()):
                obj = group[key]
                full_name = f"{parent_name}/{key}" if parent_name else key
                
                if isinstance(obj, h5py.Dataset):
                    print(f"Writing dataset: {full_name}")
                    # Add to current worksheet (parent group's sheet)
                    if len(wb.sheetnames) == 0:
                        # Create a default sheet if none exist
                        ws = wb.create_sheet(title="Root")
                    else:
                        ws = wb.active
                    current_row = 1 if ws.max_row == 1 and ws['A1'].value is None else ws.max_row + 2
                    write_dataset_to_sheet(ws, key, obj, current_row)
                
                elif isinstance(obj, h5py.Group):
                    print(f"Processing group: {full_name}")
                    # Create a new worksheet for this group
                    sheet_name = key
                    # Ensure sheet name is unique and valid (max 31 chars, no invalid chars)
                    if sheet_name in sheet_counter:
                        sheet_counter[sheet_name] += 1
                        sheet_name = f"{key}_{sheet_counter[sheet_name]}"
                    else:
                        sheet_counter[sheet_name] = 1
                    
                    # Sanitize sheet name
                    sheet_name = sheet_name.replace('/', '_').replace('\\', '_')[:31]
                    
                    try:
                        ws = wb.create_sheet(title=sheet_name)
                        wb.active = ws  # Set as active sheet for nested processing
                        # Recursively process subgroup
                        process_group(obj, full_name)
                    except Exception as e:
                        print(f"  ⚠ Could not create worksheet for {key}: {e}")
        
        # Start processing from root
        process_group(f)
    
    # Set all worksheets to have consistent column widths
    for ws in wb.sheetnames:
        sheet = wb[ws]
        sheet.column_dimensions['A'].width = 30
    
    # Save workbook
    wb.save(output_excel)
    print(f"\n✓ Successfully wrote to: {output_excel}")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python h5_to_excel.py <h5_file> [output_excel_file]")
        print("\nExample:")
        print("  python h5_to_excel.py twall.h5")
        print("  python h5_to_excel.py slices_solid.h5 output.xlsx")
        sys.exit(1)
    
    h5_file = sys.argv[1]
    output_excel = sys.argv[2] if len(sys.argv) > 2 else None
    
    try:
        h5_to_excel(h5_file, output_excel)
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
