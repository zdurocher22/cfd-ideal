"""
tecplot_runner.py

Run Tecplot in batch mode to generate contour plot PNGs.

Requires PyTecplot and a valid Tecplot license.
"""

from pathlib import Path
from typing import List, Dict, Optional
import sys

# Try to import PyTecplot, but don't fail if it's not available
try:
    import tecplot as tp
    from tecplot.constant import *
    TECPLOT_AVAILABLE = True
except ImportError as e:
    TECPLOT_AVAILABLE = False
    TECPLOT_ERROR = str(e)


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