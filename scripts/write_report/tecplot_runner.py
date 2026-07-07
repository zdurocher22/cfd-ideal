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
            {
                'xstart': initial_x,
                'ystart': 0.000866025444917912,
                'zstart': 0.00100000004749745,
                'xend': 0.0,
                'yend': 0.000866025444917912,
                'zend': 0.00100000004749745,
            },
            {
                'xstart': initial_x,
                'ystart': 0.0,
                'zstart': 0.0,
                'xend': 0.0,
                'yend': 0.0,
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