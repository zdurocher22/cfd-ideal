"""
tecplot_runner.py

Run Tecplot in batch mode to generate contour plot PNGs.

Requires PyTecplot and a valid Tecplot license.
"""

from pathlib import Path
from typing import List, Dict, Optional, Any
import re

import numpy as np
import matplotlib.pyplot as plt

from constants import get_ylabel

# Try to import PyTecplot, but don't fail if it's not available
try:
    import tecplot as tp
    from tecplot.constant import *
    TECPLOT_AVAILABLE = True
except ImportError as e:
    TECPLOT_AVAILABLE = False
    TECPLOT_ERROR = str(e)


def extract_leftmost_x(fvs_path: Path) -> float:
    """Infer the leftmost x-coordinate from the first variable block in a Tecplot solution file."""
    fvs_path = Path(fvs_path)
    if not fvs_path.exists():
        raise FileNotFoundError(f'{fvs_path} not found')

    with open(fvs_path, 'r', encoding='utf-8', errors='ignore') as handle:
        lines = handle.readlines()

    n_points = None
    for line in lines:
        if line.lstrip().startswith('ZONE'):
            match = re.search(r'\bN\s*=\s*(\d+)', line, flags=re.IGNORECASE)
            if match:
                n_points = int(match.group(1))
                break

    if n_points is None:
        raise ValueError(f'Could not determine zone point count from {fvs_path}')

    values: List[float] = []
    for line in lines:
        if not line.strip():
            continue
        if line.lstrip().startswith('ZONE'):
            continue
        if 'SOLUTIONTIME' in line.upper() or 'STRANDID' in line.upper():
            continue

        numbers = re.findall(r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?', line)
        if numbers:
            values.extend(float(value) for value in numbers)
            if len(values) >= n_points:
                break

    if len(values) < n_points:
        raise ValueError(f'Could not extract enough values from {fvs_path}')

    return float(min(values[:n_points]))


def read_line_profile_data(line_path: Path) -> Dict[str, np.ndarray]:
    """Read an exported Tecplot line file into a dict of variable arrays."""
    line_path = Path(line_path)
    if not line_path.exists():
        raise FileNotFoundError(f'{line_path} not found')

    with open(line_path, 'r', encoding='utf-8', errors='ignore') as handle:
        lines = [line.rstrip('\n') for line in handle.readlines()]

    variable_names: List[str] = []
    in_variables = False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.upper().startswith('VARIABLES'):
            in_variables = True
            variable_names.extend(re.findall(r'"([^"]+)"', line))
            continue
        if in_variables and stripped.startswith('ZONE'):
            break
        if in_variables:
            variable_names.extend(re.findall(r'"([^"]+)"', line))

    if not variable_names:
        raise ValueError(f'Could not parse variable names from {line_path}')

    rows: List[List[float]] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith('VARIABLES') or stripped.startswith('ZONE') or stripped.startswith('DT='):
            continue
        numbers = re.findall(r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?', line)
        if numbers:
            rows.append([float(value) for value in numbers])

    if not rows:
        raise ValueError(f'No numeric data found in {line_path}')

    data = np.asarray(rows, dtype=float)
    if data.ndim == 1:
        data = data.reshape(1, -1)

    return {name: data[:, idx] for idx, name in enumerate(variable_names)}


def generate_line_profile_figures(
    line_data: Dict[str, np.ndarray],
    output_dir: Path,
) -> Dict[str, Path]:
    """Create simple line-profile figures for the extracted streamline data."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not line_data:
        return {}

    x = line_data.get('x')
    if x is None:
        x = np.arange(len(next(iter(line_data.values()))))

    figures: Dict[str, Path] = {}
    for varname in ['rho', 'u', 'v', 'w', 'vmag', 't', 'p', 'm']:
        if varname not in line_data:
            continue

        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(x, line_data[varname], lw=1.5, color='tab:blue')
        ax.set_xlabel('x (m)')
        ax.set_ylabel(get_ylabel(varname))
        ax.grid(True, alpha=0.3)
        fig.tight_layout()

        output_path = output_dir / f'{varname}_along_streamline.png'
        fig.savefig(output_path, dpi=100, bbox_inches='tight')
        plt.close(fig)
        figures[varname] = output_path

    return figures

def read_streamtrace_data(file_path: Path) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Read multiple streamtrace zones from a Tecplot ASCII POINT format file.
    
    POINT format has one data row per point, with all variables in columns.
    
    Returns:
        Dict with structure:
        {
            'zone_0': {'x': array(...), 'y': array(...), ...},
            'zone_1': {'x': array(...), 'y': array(...), ...},
            ...
        }
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f'{file_path} not found')

    with open(file_path, 'r', encoding='utf-8', errors='ignore') as handle:
        lines = [line.rstrip('\n') for line in handle.readlines()]

    # Parse variable names from VARIABLES section
    variable_names: List[str] = []
    in_variables = False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.upper().startswith('VARIABLES'):
            in_variables = True
            variable_names.extend(re.findall(r'"([^"]+)"', line))
            continue
        if in_variables and stripped.startswith('ZONE'):
            break
        if in_variables:
            variable_names.extend(re.findall(r'"([^"]+)"', line))

    if not variable_names:
        raise ValueError(f'Could not parse variable names from {file_path}')

    n_variables = len(variable_names)
    print(f'Found {n_variables} variables: {variable_names}')

    # Find all ZONE headers
    zone_starts = [i for i, line in enumerate(lines) if line.strip().startswith('ZONE')]
    
    if not zone_starts:
        raise ValueError('No ZONE blocks found in file')

    zone_data = {}

    # Process each zone
    for zone_idx, zone_start in enumerate(zone_starts):
        # I= can be on the same line or next few lines, so search nearby
        n_points = None
        for search_offset in range(5):  # Check up to 5 lines after ZONE
            search_line = lines[zone_start + search_offset].strip()
            i_match = re.search(r'\bI\s*=\s*(\d+)', search_line, flags=re.IGNORECASE)
            if i_match:
                n_points = int(i_match.group(1))
                print(f'Zone {zone_idx}: Found I={n_points}')
                break
        
        if n_points is None:
            print(f'Warning: Could not parse I= from zone {zone_idx}, skipping')
            continue
        
        # Find where data starts (skip metadata lines)
        data_start = zone_start + 1
        while data_start < len(lines) and (
            lines[data_start].strip().startswith('STRANDID') or
            lines[data_start].strip().startswith('DT=') or
            lines[data_start].strip().startswith('DATAPACKING') or
            lines[data_start].strip().startswith('ZONETYPE') or
            lines[data_start].strip().startswith('I=') or
            lines[data_start].strip().startswith('J=') or
            lines[data_start].strip().startswith('K=') or
            lines[data_start].strip().startswith('ZONE') or
            not lines[data_start].strip()
        ):
            data_start += 1
        
        # Find where data ends (next ZONE or EOF)
        data_end = zone_starts[zone_idx + 1] if zone_idx + 1 < len(zone_starts) else len(lines)
        
        # Collect all data rows for this zone
        rows: List[List[float]] = []
        for line_idx in range(data_start, data_end):
            line = lines[line_idx].strip()
            if not line or line.startswith('ZONE'):
                break
            
            # Parse numbers from line
            numbers = re.findall(r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?', line)
            if numbers:
                rows.append([float(v) for v in numbers])
        
        if not rows:
            print(f'Warning: No data rows found for zone {zone_idx}')
            continue
        
        # Convert to numpy array (n_points x n_variables)
        data_array = np.array(rows, dtype=float)
        
        if data_array.shape[1] != n_variables:
            print(f'Warning: Zone {zone_idx} has {data_array.shape[1]} columns, expected {n_variables}')
        
        # Create dict mapping variable names to columns
        zone_dict = {}
        for var_idx, var_name in enumerate(variable_names):
            if var_idx < data_array.shape[1]:
                zone_dict[var_name] = data_array[:, var_idx]
        
        zone_data[f'zone_{zone_idx}'] = zone_dict
        print(f'Zone {zone_idx}: {len(rows)} points')

    if not zone_data:
        raise ValueError('No zones could be parsed from file')

    print(f'Successfully parsed {len(zone_data)} streamline zones')
    return zone_data

def plot_streamtraces(
    streamtrace_file: Path,
    output_dir: Path,
    variables: List[str] = ['y', 'p', 't', 'vmag'],
) -> Dict[str, Path]:
    """
    Create comparison plots of streamtrace data.
    
    Plots specified variables vs. x-coordinate for all streamlines on the same figure.
    
    Args:
        streamtrace_file: Path to streamtraces.dat file
        output_dir: Directory to save figures
        variables: List of variables to plot (should match keys in streamtrace data)
    
    Returns:
        Dict of {variable: output_path}
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Parse all zones
    try:
        all_zones = read_streamtrace_data(streamtrace_file)
    except Exception as e:
        print(f'ERROR reading streamtrace file: {e}')
        return {}

    if not all_zones:
        print('No streamtrace data found')
        return {}

    figures: Dict[str, Path] = {}
    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']

    # Map variable names for better labels
    var_labels = {
        'y': 'y (m)',
        'p': 'Pressure (Pa)',
        't': 'Temperature (K)',
        'vmag': 'Velocity Magnitude (m/s)',
        'rho': 'Density (kg/m³)',
        'u': 'u velocity (m/s)',
        'v': 'v velocity (m/s)',
        'w': 'w velocity (m/s)',
        'm': 'Mach Number',
    }

    for var in variables:
        if var not in next(iter(all_zones.values())):
            print(f'Variable "{var}" not found in streamtrace data')
            continue

        fig, ax = plt.subplots(figsize=(10, 5))

        # Plot each streamline
        for zone_idx, (zone_name, zone_data) in enumerate(all_zones.items()):
            x = zone_data.get('x')
            y = zone_data.get(var)

            if x is None or y is None:
                continue

            ax.plot(
                x, y,
                lw=2.0,
                color=colors[zone_idx % len(colors)],
                label=f'Streamline {zone_idx + 1}',
                marker='o',
                markersize=3,
                markevery=max(1, len(x) // 20)  # Show ~20 markers
            )

        ax.set_xlabel('x (m)', fontsize=11)
        ax.set_ylabel(var_labels.get(var, var), fontsize=11)
        ax.set_title(f'{var_labels.get(var, var)} Along Streamtraces', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.legend(loc='best', fontsize=10)
        fig.tight_layout()

        output_path = output_dir / f'{var}_streamtraces.png'
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        figures[var] = output_path
        print(f'Created: {var}_streamtraces.png')

    return figures

class TecplotBatchRunner:
    """Generate contour plots from Tecplot data files."""
    
    def __init__(self, fvs_path: Path, output_dir: Path):
        """
        Initialize runner.
        
        Args:
            fvs_path: Path to fvs.dat file
            output_dir: Directory to save PNG files
        """
        if not TECPLOT_AVAILABLE:
            raise RuntimeError(
                f'PyTecplot not available: {TECPLOT_ERROR}\n'
                f'Install Tecplot 360 and PyTecplot, then set LD_LIBRARY_PATH'
            )
        
        self.fvs_path = Path(fvs_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def load_solution(self):
        """Load solution file into Tecplot."""
        if not self.fvs_path.exists():
            raise FileNotFoundError(f'{self.fvs_path} not found')
        
        print(f'Loading: {self.fvs_path}')
        try:
            tp.data.load_tecplot(
                str(self.fvs_path),
                read_data_option=ReadDataOption.Replace,
                reset_style=True
            )
        except Exception as e:
            raise RuntimeError(f'Failed to load Tecplot data: {e}')



    def extract_stagnation_line(
        self,
        line_output_path: Optional[Path] = None,
        initial_x: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Extract a stagnation streamline line from the loaded solution and save it to disk."""
        if line_output_path is None:
            line_output_path = self.output_dir / 'line.dat'
        line_output_path = Path(line_output_path).resolve()
        line_output_path.parent.mkdir(parents=True, exist_ok=True)

        if initial_x is None:
            initial_x = extract_leftmost_x(self.fvs_path)

        num_points = 50
        coordinate_sets = [
            # {
            #     'xstart': initial_x,
            #     'ystart': 0.001,
            #     'zstart': 0.00100000004749745,
            #     'xend': 0.0,
            #     'yend': 0.001,
            #     'zend': 0.00100000004749745,
            # },
            {
                'xstart': initial_x,
                'ystart': 0.001,
                'zstart': 0.0,
                'xend': 0.0,
                'yend': 0.001,
                'zend': 0.0,
            },
        ]

        last_error = None
        for coords in coordinate_sets:
            command = (
                f"XSTART = {coords['xstart']} YSTART = {coords['ystart']} ZSTART = {coords['zstart']} "
                f"XEND = {coords['xend']} YEND = {coords['yend']} ZEND = {coords['zend']} NUMPTS = {num_points} "
                f'EXTRACTTHROUGHVOLUME = F EXTRACTTOFILE = T '
                f"EXTRACTFILENAME = '{line_output_path.as_posix()}'"
            )
            try:

                tp.active_frame().plot().contour(0).variable_index = 3
                tp.active_frame().plot().fieldmaps(0).surfaces.surfaces_to_plot = SurfacesToPlot.ExposedCellFaces
                tp.active_frame().plot().show_contour = True

                tp.macro.execute_extended_command(
                    command_processor_id='Extract Precise Line',
                    command=command,
                )
                break
            except Exception as exc:
                last_error = exc
                continue

        if last_error is not None and not line_output_path.exists():
            raise RuntimeError(f'Unable to extract streamline line: {last_error}') from last_error

        line_data = read_line_profile_data(line_output_path)
        figures = generate_line_profile_figures(line_data, self.output_dir)
        return {
            'line_path': line_output_path,
            'data': line_data,
            'figures': figures,
        }
    


    def create_contour_plot(
        self,
        var_index: int,
        colormap_name: str,
        output_filename: str,
        title: Optional[str] = None,
    ):
        """
        Create and export a single contour plot.
        
        Args:
            var_index: Variable index (0-based)
            colormap_name: Tecplot colormap name
            output_filename: Output PNG filename (relative to output_dir)
            title: Optional title override
        """
        output_path = self.output_dir / output_filename
        
        try:
            plot = tp.active_frame().plot()
            
            # Set contour variable
            plot.contour(0).variable_index = var_index
            plot.fieldmaps(0).surfaces.surfaces_to_plot = \
                SurfacesToPlot.ExposedCellFaces
            plot.show_contour = True
            
            # View settings
            plot.view.psi = 0
            plot.view.theta = 0
            plot.view.fit_data(consider_blanking=True)
            tp.active_frame().plot(PlotType.Cartesian3D).use_lighting_effect=False
            tp.active_frame().plot().frame.height=5

            
            # Contour aesthetics
            plot.contour(0).colormap_filter.distribution = \
                ColorMapDistribution.Continuous
            plot.contour(0).colormap_name = colormap_name
            plot.contour(0).legend.vertical = False
            plot.contour(0).labels.step = 3
            plot.contour(0).legend.box.box_type = tp.constant.TextBox.None_
            
            # Position legend and axes
            try:
                frame = tp.active_frame()
                legend = frame.plot().contour(0).legend
                legend.position = (100, 32)
                
                axes = plot.axes.orientation_axis
                axes.position = (10, 60)
            except Exception as e:
                print(f'Warning: Could not position legend/axes: {e}')
            
            # Export PNG
            tp.export.save_png(
                str(output_path),
                width=1793,
                region=ExportRegion.AllFrames,
                supersample=1,
                convert_to_256_colors=False
            )
            
            print(f'Created: {output_filename}')
            return True
        
        except Exception as e:
            print(f'Failed to create {output_filename}: {e}')
            return False
    
    def generate_plots(
        self,
        plots_config: List[Dict],
    ) -> Dict[str, Path]:
        """
        Generate multiple contour plots.
        
        Args:
            plots_config: List of dicts with plot configuration
        
        Returns:
            Dict of {variable_label: output_path}
        """
        results = {}
        
        for config in plots_config:
            var_idx = config.get('variable_index')
            colormap = config.get('colormap', 'Modern')
            filename = config.get('filename')
            label = config.get('label', filename.replace('.png', '') if filename else 'unknown')
            
            if var_idx is None or filename is None:
                print(f'Skipping incomplete config: {config}')
                continue
            
            success = self.create_contour_plot(var_idx, colormap, filename)
            
            if success:
                results[label] = self.output_dir / filename
        
        return results

    def extract_streamtraces(
        self,
        var_index: int,
        output_filename: str = 'streamtraces.dat',
        parse_data: bool = False,
    ) -> Path:
        """
        Extract streamtraces from the loaded solution and save to file.
        
        Args:
            var_index: Contour variable index for visualization
            output_filename: Output filename (relative to output_dir)
            parse_data: If True, parse and return data as dict of arrays
        
        Returns:
            Path to the saved streamtrace file
            (or Dict with 'file_path' and 'data' if parse_data=True)
        """
        output_path = self.output_dir / output_filename
        
        try:
            # Setup visualization
            plot = tp.active_frame().plot()
            plot.contour(0).variable_index = var_index
            plot.fieldmaps(0).surfaces.surfaces_to_plot = SurfacesToPlot.BoundaryFaces
            plot.show_contour = True
            tp.active_frame().plot(PlotType.Cartesian3D).use_lighting_effect = False
            
            # Setup vector field for streamtraces
            tp.active_frame().plot(PlotType.Cartesian3D).vector.u_variable_index = 4
            tp.active_frame().plot(PlotType.Cartesian3D).vector.v_variable_index = 5
            tp.active_frame().plot(PlotType.Cartesian3D).vector.w_variable_index = 6
            
            # Configure streamtraces
            tp.active_frame().plot().streamtraces.timing.reset_delta()
            tp.active_frame().plot().streamtraces.rod_ribbon.width = 0.00625103
            tp.active_frame().plot().show_streamtraces = True
            
            # Add streamtraces with hardcoded seed points
            seed_points = [
                [1.28507, 0.584339, 0],
                [1.28532, 0.501917, 0],
                [1.28558, 0.419496, 0],
                [1.28584, 0.337074, 0],
            ]
            
            for seed_point in seed_points:
                tp.active_frame().plot().streamtraces.add(
                    seed_point=seed_point,
                    stream_type=Streamtrace.SurfaceLine
                )
            
            # Extract and save
            tp.macro.execute_command('$!RedrawAll')
            tp.active_frame().plot().streamtraces.extract()
            tp.data.save_tecplot_ascii(
                str(output_path),
                zones=[1, 2, 3, 4],
                include_text=False,
                precision=9,
                include_geom=False,
                include_data_share_linkage=True,
                use_point_format=True  # Use BLOCK format for easier parsing
            )
            
            print(f'Extracted streamtraces: {output_filename}')
            
            # Optionally parse the data
            if parse_data:
                try:
                    data = read_line_profile_data(output_path)
                    return {
                        'file_path': output_path,
                        'data': data,
                    }
                except Exception as parse_e:
                    print(f'Warning: Could not parse streamtrace data: {parse_e}')
                    return output_path
            
            return output_path
        
        except Exception as e:
            print(f'Failed to extract streamtraces: {e}')
            raise

    def plot_extracted_streamtraces(
        self,
        streamtrace_file: Path,
        variables: List[str] = ['y', 'p', 't', 'vmag'],
    ) -> Dict[str, Path]:
        """
        Plot streamtrace data (must be called after extract_streamtraces).
        
        Args:
            streamtrace_file: Path to streamtraces.dat file
            variables: Variables to plot vs x
        
        Returns:
            Dict of {variable: output_path}
        """
        return plot_streamtraces(streamtrace_file, self.output_dir, variables)


def run_tecplot_batch(
    fvs_path: Path,
    output_dir: Path,
    plots_config: List[Dict],
) -> Dict[str, Path]:
    """
    Convenience function to run Tecplot in batch mode.
    
    Args:
        fvs_path: Path to fvs.dat
        output_dir: Output directory for PNGs
        plots_config: List of plot configurations
        
    Returns:
        Dict of {label: output_path}
    """
    if not TECPLOT_AVAILABLE:
        print(f'WARNING: Tecplot not available. Skipping field contours.')
        return {}
    
    try:
        runner = TecplotBatchRunner(fvs_path, output_dir)
        runner.load_solution()
        results = runner.generate_plots(plots_config)
        return results
    except Exception as e:
        print(f'ERROR running Tecplot: {e}')
        return {}