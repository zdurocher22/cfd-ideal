import re
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def parse_tecplot_header(lines: List[str]) -> Dict[str, Optional[object]]:
    varnames: List[str] = []
    zone_meta: Dict[str, Optional[object]] = {
        'N': None,
        'E': None,
        'ZONETYPE': None,
        'DATAPACKING': None,
        'VARLOCATION': None,
        'nodal_entries': 0,
        'cellcentered_entries': 0,
        'header_end': 0,
    }

    def parse_varlist(rhs: str) -> List[str]:
        raw = rhs.strip()
        if raw.startswith('='):
            raw = raw[1:]
        raw = raw.strip()
        return [v.strip().strip('"').strip("'") for v in raw.split(',') if v.strip()]

    def parse_zone_attributes(text: str) -> None:
        n_match = re.search(r'\bN\s*=\s*(\d+)', text, re.IGNORECASE)
        e_match = re.search(r'\bE\s*=\s*(\d+)', text, re.IGNORECASE)
        if n_match:
            zone_meta['N'] = int(n_match.group(1))
        if e_match:
            zone_meta['E'] = int(e_match.group(1))

        ztype_match = re.search(r'\bZONETYPE\s*=\s*([A-Za-z0-9_"]+)', text, re.IGNORECASE)
        if ztype_match:
            zone_meta['ZONETYPE'] = ztype_match.group(1).strip('"').strip("'")

        dp_match = re.search(r'\bDATAPACKING\s*=\s*([A-Za-z0-9_"]+)', text, re.IGNORECASE)
        if dp_match:
            zone_meta['DATAPACKING'] = dp_match.group(1).strip('"').strip("'")

        vloc_match = re.search(r'\bVARLOCATION\s*=\s*\((.+)\)', text, re.IGNORECASE)
        if vloc_match:
            zone_meta['VARLOCATION'] = vloc_match.group(1).strip()

    def parse_varlocation(vloc_text: str) -> None:
        nodal = 0
        cell = 0
        for m in re.finditer(r'\[(\d+)(?:-(\d+))?\]\s*=\s*([A-Za-z]+)', vloc_text):
            lo = int(m.group(1))
            hi = int(m.group(2)) if m.group(2) else lo
            count = hi - lo + 1
            kind = m.group(3).upper()
            if 'NODAL' in kind:
                nodal += count
            elif 'CELLCENTERED' in kind or 'CELL CENTERED' in kind:
                cell += count
        zone_meta['nodal_entries'] = nodal
        zone_meta['cellcentered_entries'] = cell

    for i, raw in enumerate(lines):
        line = raw.strip()
        upper = line.upper()

        if not line:
            continue

        if upper.startswith('VARIABLES'):
            rhs = line.split('=', 1)[1] if '=' in line else ''
            varnames = parse_varlist(rhs)

        elif upper.startswith('ZONE'):
            parse_zone_attributes(line)
            if 'VARLOCATION' in line.upper():
                vloc_text = re.search(r'VARLOCATION\s*=\s*(.*)', line, re.IGNORECASE)
                if vloc_text:
                    parse_varlocation(vloc_text.group(1))

        elif upper.startswith('ZONETYPE'):
            ztype = line.split('=', 1)[1].strip()
            zone_meta['ZONETYPE'] = ztype.strip('"').strip("'")

        elif upper.startswith('DATAPACKING'):
            dp = line.split('=', 1)[1].strip()
            zone_meta['DATAPACKING'] = dp.strip('"').strip("'")

        elif upper.startswith('VARLOCATION'):
            vloc_text = line.split('=', 1)[1].strip()
            parse_varlocation(vloc_text)

        elif upper.startswith('SOLUTIONTIME'):
            zone_meta['header_end'] = i + 1
            break

    if zone_meta['VARLOCATION'] and zone_meta['nodal_entries'] == 0:
        parse_varlocation(zone_meta['VARLOCATION'])

    if varnames and zone_meta['nodal_entries'] == 0 and zone_meta['cellcentered_entries'] == 0:
        # fallback: assume first 3 are nodal, rest are cell-centered
        zone_meta['nodal_entries'] = min(3, len(varnames))
        zone_meta['cellcentered_entries'] = max(0, len(varnames) - zone_meta['nodal_entries'])

    return {
        'varnames': varnames,
        'N': zone_meta['N'],
        'E': zone_meta['E'],
        'nodal_entries': zone_meta['nodal_entries'],
        'cellcentered_entries': zone_meta['cellcentered_entries'],
        'ZONETYPE': zone_meta['ZONETYPE'],
        'DATAPACKING': zone_meta['DATAPACKING'],
        'VARLOCATION': zone_meta['VARLOCATION'],
        'header_end': zone_meta['header_end'],
    }

def split_tecplot_file(fvs_path: Path) -> Tuple[List[str], List[str], List[str]]:
    """
    Split a Tecplot ASCII file into header, data, and connectivity sections.

    Args:
        fvs_path: Path to the Tecplot file.

    Returns:
        A tuple of (header_lines, data_lines, connectivity_lines).
    """
    fvs_path = Path(fvs_path)
    if not fvs_path.exists():
        raise FileNotFoundError(f'{fvs_path} not found')

    with open(fvs_path, 'r') as f:
        lines = [line.rstrip('\n') for line in f]

    if len(lines) < 4:
        raise ValueError(f'{fvs_path} must contain at least 4 header lines')

    header_lines = lines[:4]
    header_meta = parse_tecplot_header(header_lines)

    N = header_meta.get('N')
    E = header_meta.get('E')
    nodal_entries = header_meta.get('nodal_entries', 0)
    cellcentered_entries = header_meta.get('cellcentered_entries', 0)

    if N is None or E is None:
        raise ValueError('Header must define N and E')
    if nodal_entries is None or cellcentered_entries is None:
        raise ValueError('Header must define nodal and cell-centered entry counts')

    nodal_length = int(N) * int(nodal_entries)
    cellcentered_length = int(E) * int(cellcentered_entries)
    data_length = nodal_length + cellcentered_length

    data_start = 4
    data_end = data_start + data_length

    if len(lines) < data_end:
        raise ValueError(
            f'File appears truncated: expected {data_length} data lines after header, '
            f'but only found {len(lines) - data_start}')

    data_lines = lines[data_start:data_end]
    connectivity_lines = lines[data_end:]

    return header_lines, data_lines, connectivity_lines

def parse_tecplot_data(
    data_lines: List[str],
    header_meta: Dict[str, Optional[object]],
) -> Dict[str, np.ndarray]:
    """
    Parse the Tecplot data block into named variable arrays.

    Args:
        data_lines: lines containing only the numeric data values.
        header_meta: header metadata from parse_tecplot_header.

    Returns:
        Dict mapping variable names to numpy arrays.
    """
    varnames = header_meta.get('varnames', [])
    N = header_meta.get('N')
    E = header_meta.get('E')
    nodal_entries = header_meta.get('nodal_entries', 0)
    cellcentered_entries = header_meta.get('cellcentered_entries', 0)

    if N is None or E is None:
        raise ValueError('Header metadata must include N and E')

    total_vars = len(varnames)
    if total_vars != nodal_entries + cellcentered_entries:
        raise ValueError(
            'Header variable count does not match nodal + cellcentered entries')

    data_tokens = np.array([float(token) for token in ' '.join(data_lines).split()])

    nodal_length = int(N) * int(nodal_entries)
    cellcentered_length = int(E) * int(cellcentered_entries)
    expected_length = nodal_length + cellcentered_length

    if data_tokens.size != expected_length:
        raise ValueError(
            f'Data length mismatch: expected {expected_length} values, got {data_tokens.size}')

    result: Dict[str, np.ndarray] = {}
    index = 0

    # Extract nodal variables
    for varname in varnames[:nodal_entries]:
        count = int(N)
        result[varname] = data_tokens[index:index + count].copy()
        index += count

    # Extract cell-centered variables
    for varname in varnames[nodal_entries:]:
        count = int(E)
        result[varname] = data_tokens[index:index + count].copy()
        index += count

    return result

def make_col_to_grid_map(
    N: int,
    E: int,
    flowwise_points: int,
    bl_layers: int,
    filler_layers: int,
    outer_layers: int,
) -> Tuple[np.ndarray, int]:

    print("BL layers")
    print(bl_layers)
    print("filler layers")
    print(filler_layers)
    print("outer layers")
    print(outer_layers)


    number_of_layers = 3
    jmax = bl_layers + filler_layers + outer_layers - (number_of_layers - 1)  # subtract for layer overlap

    map_to_grid = np.zeros((N,2), dtype=int) # every entry in the column will go to grid[map[0],map[1]]

    row = 0

    # BL perimeter =========================================================
    for i in range(flowwise_points):
        map_to_grid[row,:] = (flowwise_points - i - 1, 0)
        row += 1

    for i in range(bl_layers - 2):
        map_to_grid[row,:] = (0, 1 + i)
        row += 1

    for i in range(flowwise_points):
        map_to_grid[row,:] = (i, bl_layers - 1)
        row += 1

    for i in range(bl_layers - 2):
        map_to_grid[row,:] = (flowwise_points-1, bl_layers - 2 - i)
        row += 1

    print(row)

    # BL interior
    for j in range(bl_layers - 2):
        for i in range(flowwise_points - 2):
            map_to_grid[row,:] = (flowwise_points-2 - i, 1 + j)
            row += 1

    print(row)


    # Filler perimeter =====================================================
    for i in range(filler_layers - 2):
        map_to_grid[row,:] = (0, bl_layers + i)
        row += 1

    for i in range(flowwise_points):
        map_to_grid[row,:] = (i, bl_layers - 1 + filler_layers - 1)
        row += 1

    for i in range(filler_layers - 2):
        map_to_grid[row,:] = (flowwise_points-1, bl_layers - 1 + filler_layers - 2 - i)
        row += 1

    print(row)

    # Filler interior
    for j in range(filler_layers - 2):
        for i in range(flowwise_points - 2):
            map_to_grid[row,:] = (flowwise_points-2 - i, bl_layers + j)
            row += 1

    print(row)


    # Outer perimeter =====================================================
    for i in range(outer_layers - 2):
        map_to_grid[row,:] = (0, bl_layers + filler_layers - 1 + i)
        row += 1

    for i in range(flowwise_points):
        map_to_grid[row,:] = (i, bl_layers - 1 + filler_layers - 1 + outer_layers - 1)
        row += 1

    for i in range(outer_layers - 2):
        map_to_grid[row,:] = (flowwise_points-1, bl_layers - 1 + filler_layers - 1 + outer_layers - 2 - i)
        row += 1

    print(row)

    # Outer interior
    for j in range(outer_layers - 2):
        for i in range(flowwise_points - 2):
            map_to_grid[row,:] = (flowwise_points-2 - i, bl_layers - 1 + filler_layers + j)
            row += 1

    print(row)

    grid = np.empty((flowwise_points,jmax))   # rows = flowwise points.  cols = spanwise points

    return map_to_grid, jmax

def make_col_to_cellcenter_map(
    N: int,
    E: int,
    flowwise_points: int,
    bl_layers: int,
    filler_layers: int,
    outer_layers: int,
) -> Tuple[np.ndarray, int]:      

    print("BL layers")
    print(bl_layers)
    print("filler layers")
    print(filler_layers)
    print("outer layers")
    print(outer_layers)

    number_of_layers = 3
    jmax = bl_layers + filler_layers + outer_layers - (number_of_layers - 1) - 1  # subtract for layer overlap and 1 for cell-centered

    map_to_grid = np.zeros((E,2), dtype=int) # every entry in the column will go to grid[map[0],map[1]]

    row = 0

    for j in range(bl_layers + filler_layers + outer_layers - 1 - 1 - 1):
        for i in range(flowwise_points - 1):
            map_to_grid[row,:] = (i,j)
            row += 1
    grid = np.empty((flowwise_points,jmax))   # rows = flowwise points.  cols = spanwise points

    return map_to_grid, jmax

def map_nodal_vars_to_grid(
    data_dict: Dict[str, np.ndarray],
    header_meta: Dict[str, Optional[object]],
    flowwise_points: int,
    bl_layers: int,
    filler_layers: int,
    outer_layers: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build 2D x, y, z grids from parsed nodal arrays using the column->grid mapping.

    Returns arrays shaped (flowwise_points, jmax) for x, y, z.
    """
    N = int(header_meta.get('N'))
    nodal_entries = int(header_meta.get('nodal_entries', 0))

    # pick x,y,z variable names heuristically
    varnames = header_meta.get('varnames', [])[:nodal_entries]
    lname = [v.lower() for v in varnames]
    def pick(name, default_idx):
        if name in lname:
            return varnames[lname.index(name)]
        if default_idx < len(varnames):
            return varnames[default_idx]
        return None

    x_name = pick('x', 0)
    y_name = pick('y', 1)
    z_name = pick('z', 2)

    if x_name is None or y_name is None:
        raise RuntimeError('Could not determine x/y nodal variable names from header')

    x_flat = data_dict[x_name]
    y_flat = data_dict[y_name]
    z_flat = data_dict[z_name] if (z_name and z_name in data_dict) else np.full(x_flat.shape, np.nan)

    map_to_grid, jmax = make_col_to_grid_map(N, int(header_meta.get('E')), flowwise_points, bl_layers, filler_layers, outer_layers)

    x_grid = np.full((flowwise_points, jmax), np.nan)
    y_grid = np.full((flowwise_points, jmax), np.nan)
    z_grid = np.full((flowwise_points, jmax), np.nan)

    rows = map_to_grid.shape[0]

    # Only use the first N/2 nodal entries (z=0 layer) for x and y mapping
    half = int(N) // 2
    if half <= 0:
        raise RuntimeError('N is too small to extract half for z=0 mapping')

    if x_flat.size < half or y_flat.size < half:
        raise RuntimeError('nodal x/y arrays shorter than expected half-length')

    for k in range(half):
        i, j = map_to_grid[k, 0], map_to_grid[k, 1]
        x_grid[i, j] = x_flat[k]
        y_grid[i, j] = y_flat[k]
        z_grid[i, j] = z_flat[k] if k < z_flat.size else np.nan

    return x_grid, y_grid, z_grid

def compute_cell_centers(
    x_grid: np.ndarray, y_grid: np.ndarray, z_grid: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute cell-centered x,y,z arrays by averaging the 4 z=0 corner nodes for each cell.

    Leaves NaN if any corner is NaN.
    Returns arrays shaped (ni, nj) where ni = n_i - 1, nj = n_j - 1.
    """
    n_i, n_j = x_grid.shape
    if n_i < 2 or n_j < 2:
        return (np.empty((0, 0)), np.empty((0, 0)), np.empty((0, 0)))

    ni = n_i - 1
    nj = n_j - 1
    x_cc = np.full((ni, nj), np.nan)
    y_cc = np.full((ni, nj), np.nan)
    z_cc = np.full((ni, nj), np.nan)

    for i in range(ni):
        for j in range(nj):
            xs = np.array([x_grid[i, j], x_grid[i + 1, j], x_grid[i, j + 1], x_grid[i + 1, j + 1]])
            ys = np.array([y_grid[i, j], y_grid[i + 1, j], y_grid[i, j + 1], y_grid[i + 1, j + 1]])
            zs = np.array([z_grid[i, j], z_grid[i + 1, j], z_grid[i, j + 1], z_grid[i + 1, j + 1]])

            if np.all(np.isfinite(xs)):
                x_cc[i, j] = xs.mean()
            # leave NaN otherwise

            if np.all(np.isfinite(ys)):
                y_cc[i, j] = ys.mean()

            if np.all(np.isfinite(zs)):
                z_cc[i, j] = zs.mean()

    return x_cc, y_cc, z_cc

def apply_cell_map(map_to_cells: np.ndarray, E_array: np.ndarray, grid_shape: Tuple[int, int]) -> np.ndarray:
    """
    Apply a cell-center mapping to an E-length flat array, returning a 2D grid.

    - `map_to_cells` is an array shape (E,2) mapping flat index -> (i,j)
    - `E_array` is the flat array of length >= E
    - `grid_shape` is (ni, nj) target shape for cell-centered grid
    Missing or out-of-range entries are left as NaN.
    """
    E = map_to_cells.shape[0]
    grid = np.full(grid_shape, np.nan)
    if E_array.size < E:
        raise RuntimeError(f'Cell-centered data length {E_array.size} < expected {E}')

    for k in range(E):
        i, j = int(map_to_cells[k, 0]), int(map_to_cells[k, 1])
        if 0 <= i < grid_shape[0] and 0 <= j < grid_shape[1]:
            val = E_array[k]
            # preserve NaN if present in flat array
            grid[i, j] = val

    return grid


if __name__ == '__main__':
    import sys
    from readers import CaseSeedReader

    if len(sys.argv) != 2:
        print('Usage: python new_tecplot_reader.py <path_to_fvs.dat>')
        sys.exit(1)

    path = Path(sys.argv[1])
    header_lines, data_lines, conn_lines = split_tecplot_file(path)
    header_meta = parse_tecplot_header(header_lines)
    data_dict = parse_tecplot_data(data_lines, header_meta)

    print(f'Header  lines: {len(header_lines)}')
    print(f'Data    lines: {len(data_lines)}')
    print(f'Connectivity lines: {len(conn_lines)}')
    print('Parsed variables:')
    for name, array in data_dict.items():
        print(f'  {name}: {array.shape}')

    # Read grid sizing from case_seed.yaml using CaseSeedReader
    try:
        case_dir = path.parent
        case_seed_path = case_dir / 'case_seed.yaml'
        csr = CaseSeedReader(case_seed_path)
        gs = csr.read_grid_sizing()
        flowwise = int(gs.get('flowwise_points'))
        bl_layers = int(gs.get('BL_layers') or gs.get('boundary_layer_dim') or gs.get('inner_layers'))
        filler_layers = int(gs.get('filler_layers') or 0)
        outer_layers = int(gs.get('outer_layers') or gs.get('shock_outer_dim') or 0)
        print(f'Read grid sizing: flowwise={flowwise}, BL={bl_layers}, filler={filler_layers}, outer={outer_layers}')
    except Exception as e:
        raise RuntimeError(f'Could not read case_seed for grid sizing: {e}')

    # Prepare mapping inputs
    N = int(header_meta.get('N'))
    E = int(header_meta.get('E'))
    nodal_entries = int(header_meta.get('nodal_entries', 0))

    nodal_vars = header_meta.get('varnames', [])[:nodal_entries]
    if not nodal_vars:
        print('No nodal variables found in header to map.')
    else:
        try:
            x_grid, y_grid, z_grid = map_nodal_vars_to_grid(
                data_dict, header_meta, flowwise, bl_layers, filler_layers, outer_layers
            )
        except Exception as e:
            print(f'Mapping failed: {e}')
        else:
            print(f'Mapped grids shapes: x={x_grid.shape}, y={y_grid.shape}, z={z_grid.shape}')

            # save simple diagnostic plots
            out_base = path.parent / (path.stem + '_mapped')
            try:
                plt.figure(figsize=(6, 4))
                plt.scatter(np.ravel(x_grid), np.ravel(y_grid), s=2)
                plt.title('Mapped x/y')
                plt.savefig(str(out_base) + '_xy.png', dpi=150)
                plt.close()

                # also save raw nodal scatter if x/y nodal are present
                raw_x = data_dict.get(next((n for n in nodal_vars if n.lower() == 'x'), nodal_vars[0]))
                raw_y = data_dict.get(next((n for n in nodal_vars if n.lower() == 'y'), nodal_vars[1] if len(nodal_vars) > 1 else nodal_vars[0]))
                if raw_x is not None and raw_y is not None:
                    plt.figure(figsize=(6, 4))
                    plt.scatter(raw_x, raw_y, s=2)
                    plt.title('Raw nodal x/y')
                    plt.savefig(str(out_base) + '_raw_xy.png', dpi=150)
                    plt.close()
            except Exception as e:
                print(f'Could not save plots: {e}')

            # Save x, y, z grids to an Excel workbook (three sheets)
            try:
                out_excel = out_base.with_suffix('.xlsx')
                df_x = pd.DataFrame(x_grid)
                df_y = pd.DataFrame(y_grid)
                df_z = pd.DataFrame(z_grid)
                # compute cell-centered grids (2D cells using 4 z=0 corner nodes)
                x_cc, y_cc, z_cc = compute_cell_centers(x_grid, y_grid, z_grid)

                df_xcc = pd.DataFrame(x_cc)
                df_ycc = pd.DataFrame(y_cc)
                df_zcc = pd.DataFrame(z_cc)

                with pd.ExcelWriter(out_excel, engine='openpyxl') as writer:
                    df_x.to_excel(writer, sheet_name='x', index=False)
                    df_y.to_excel(writer, sheet_name='y', index=False)
                    df_z.to_excel(writer, sheet_name='z', index=False)
                    df_xcc.to_excel(writer, sheet_name='x_cc', index=False)
                    df_ycc.to_excel(writer, sheet_name='y_cc', index=False)
                    df_zcc.to_excel(writer, sheet_name='z_cc', index=False)

                    # Map and write any additional cell-centered variables (E-length)
                    cell_vars = header_meta.get('varnames', [])[nodal_entries:]
                    print(cell_vars)
                    try:
                        map_cells, jmax_cells = make_col_to_cellcenter_map(N, E, flowwise, bl_layers, filler_layers, outer_layers)
                    except Exception as e:
                        import traceback
                        print(f'FAILED to generate cell mapping: {e}')
                        traceback.print_exc()
                        map_cells = None
                        jmax_cells = None

                    if map_cells is not None:
                        # target grid shape for cell-centered data: (flowwise_cells, jmax_cells)
                        flowwise_cells = max(0, flowwise - 1)
                        jmax_cells = int(jmax_cells) if 'jmax_cells' in locals() else None
                        if jmax_cells is None:
                            # fallback: use df_xcc columns
                            jmax_cells = df_xcc.shape[1] if df_xcc.size else 0
                        grid_shape = (flowwise_cells, jmax_cells)

                        for var in cell_vars:
                            if var in data_dict:
                                try:
                                    flat = data_dict[var]
                                    grid_cc = apply_cell_map(map_cells, flat, grid_shape)
                                    pd.DataFrame(grid_cc).to_excel(writer, sheet_name=f'{var}_cc', index=False)
                                except Exception as e:
                                    print(f'Could not map/write cell var {var}: {e}')

                print(f'Wrote Excel: {out_excel}')
            except Exception as e:
                print(f'Could not write Excel: {e}')

    