"""
notebook_builder.py

Generate Jupyter notebooks from CFD results.

Uses nbformat to create notebook structure programmatically.
"""

from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional
import base64
import nbformat as nbf
import matplotlib.pyplot as plt
import io

from data_structures import CFDRunResults


class NotebookBuilder:
    """Build Jupyter notebooks from CFD results."""
    
    def __init__(self, results: CFDRunResults):
        """
        Initialize builder.
        
        Args:
            results: CFDRunResults object with all data
        """
        self.results = results
        self.notebook = nbf.v4.new_notebook()
    
    def _add_markdown(self, text: str):
        """Add markdown cell."""
        self.notebook.cells.append(nbf.v4.new_markdown_cell(text))
    
    def _add_code(self, code: str):
        """Add code cell."""
        self.notebook.cells.append(nbf.v4.new_code_cell(code))
    
    def _fig_to_png_base64(self, fig: plt.Figure) -> str:
        """
        Convert matplotlib figure to PNG base64 string.
        
        Args:
            fig: Matplotlib figure object
            
        Returns:
            Base64 encoded PNG string
        """
        buffer = io.BytesIO()
        fig.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
        buffer.seek(0)
        png_data = base64.b64encode(buffer.read()).decode('utf-8')
        buffer.close()
        return png_data
    
    def _add_figure(self, fig: plt.Figure, caption: str = '', fig_name: str = ''):
        """
        Save matplotlib figure to disk and embed as markdown link.
        
        Args:
            fig: Matplotlib figure object
            caption: Optional caption
            fig_name: Filename for saving (auto-generated if not provided)
        """
        if not fig_name:
            fig_name = f'figure_{len(self.notebook.cells)}.png'
        
        # Save figure to output directory
        output_dir = self.results.report_output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        fig_path = output_dir / fig_name
        
        fig.savefig(fig_path, dpi=100, bbox_inches='tight')
        plt.close(fig)
        
        # Reference by relative path in markdown
        relative_path = f'./{fig_name}'
        md_text = f'![{caption}]({relative_path})'
        
        if caption:
            md_text = f'**{caption}**\n\n{md_text}'
        
        self.notebook.cells.append(nbf.v4.new_markdown_cell(md_text))
    
    def _add_image_file(self, image_path: Path, caption: str = ''):
        """
        Reference image file in notebook (copies to output dir if needed).
        
        Args:
            image_path: Path to image file
            caption: Optional caption
        """
        if not image_path.exists():
            print(f'Warning: image file not found: {image_path}')
            return
        
        # Use relative path
        relative_path = f'./{image_path.name}'
        md_text = f'![{caption}]({relative_path})'
        
        if caption:
            md_text = f'**{caption}**\n\n{md_text}'
        
        self.notebook.cells.append(nbf.v4.new_markdown_cell(md_text))
    
    def add_title_section(self):
        """Add title and metadata section."""
        self._add_markdown(f'# CFD Report: {self.results.run_name}')
        
        self._add_markdown(f'''
**Generated:** {self.results.timestamp.strftime('%Y-%m-%d %H:%M:%S')}

**Case Directory:** `{self.results.case_dir}`

---
''')
    
    def add_convergence_section(self):
        """Add convergence metrics and plots."""
        conv = self.results.convergence
        
        self._add_markdown('## Convergence Metrics')
        
        # Summary table - FIX: use proper ternary operators OUTSIDE f-strings
        converged_str = "Yes" if conv.converged else "No"
        residual_str = f'{conv.final_residual:.3e}' if conv.final_residual else 'N/A'
        cfl_str = f'{conv.cfl_final:.3e}' if conv.cfl_final else 'N/A'
        
        summary_md = f'''
    | Metric | Value |
    |--------|-------|
    | Converged | {converged_str} |
    | Final Residual | {residual_str} |
    | Iterations | {conv.n_iterations} |
    | Final CFL | {cfl_str} |
    '''
        self._add_markdown(summary_md)
        
        # Final forces/moments
        if conv.forces:
            self._add_markdown('### Final Forces')
            forces_md = '| Axis | Force |\n|------|-------|\n'
            for axis, val in sorted(conv.forces.items()):
                forces_md += f'| {axis} | {val:.3e} |\n'
            self._add_markdown(forces_md)
        
        if conv.moments:
            self._add_markdown('### Final Moments')
            moments_md = '| Axis | Moment |\n|------|--------|\n'
            for axis, val in sorted(conv.moments.items()):
                moments_md += f'| {axis} | {val:.3e} |\n'
            self._add_markdown(moments_md)
        
        # Plots
        if 'residuals_cfl' in conv.figures:
            self._add_figure(conv.figures['residuals_cfl'],
                            'Residual and CFL convergence')
        
        if 'forces' in conv.figures:
            self._add_figure(conv.figures['forces'],
                            'Integrated forces')
        
        if 'moments' in conv.figures:
            self._add_figure(conv.figures['moments'],
                            'Integrated moments')
        
    def add_wall_variables_section(self):
        """Add wall variables and statistics."""
        wall = self.results.wall_quantities
        
        self._add_markdown('## Wall Quantities')
        
        # Statistics table
        if wall.statistics:
            self._add_markdown('### Summary Statistics')
            stats_md = '| Variable | Min | Max | Mean |\n'
            stats_md += '|----------|-----|-----|------|\n'
            
            for varname in sorted(wall.statistics.keys()):
                stat = wall.statistics[varname]
                
                # Format mean - FIX: ternary outside f-string
                mean_str = f'{stat.mean:.3e}' if stat.mean else '-'
                
                stats_md += (f'| {varname} | '
                        f'{stat.min:.3e} | '
                        f'{stat.max:.3e} | '
                        f'{mean_str} |\n')
            
            self._add_markdown(stats_md)
        
        # Plots
        for plot_name, fig in wall.figures.items():
            caption = plot_name.replace('_', ' ').title()
            self._add_figure(fig, caption)
    
    def add_field_contours_section(self):
        """Add field contour plots."""
        field = self.results.field_contours
        
        self._add_markdown('## Field Contours')
        
        # Grid info
        if field.n_cells or field.n_nodes:
            self._add_markdown('### Grid Information')
            grid_md = '| Metric | Value |\n|--------|-------|\n'
            if field.n_cells:
                grid_md += f'| Cells | {field.n_cells} |\n'
            if field.n_nodes:
                grid_md += f'| Nodes | {field.n_nodes} |\n'
            if field.n_dims:
                grid_md += f'| Dimensions | {field.n_dims}D |\n'
            self._add_markdown(grid_md)
        
        # Contour plots
        for plot_config in field.plots:
            self._add_markdown(f'### {plot_config.variable.title()}')
            
            # Statistics
            if plot_config.statistics:
                stat = plot_config.statistics
                self._add_markdown(f'''
- **Min:** {stat.min:.3e}
- **Max:** {stat.max:.3e}
- **Mean:** {stat.mean:.3e if stat.mean else "-"}
- **Colormap:** {plot_config.colormap}
''')
            
            # Image
            if plot_config.image_path:
                self._add_image_file(Path(plot_config.image_path),
                                    f'{plot_config.variable} contours')
    
    def add_summary_section(self):
        """Add summary statistics."""
        self._add_markdown('## Summary')
        
        self._add_markdown(f'''
**Report Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

This report documents the CFD analysis for case **{self.results.run_name}** 
located in `{self.results.case_dir}`.

All source files and processed data are available in the case directory.
''')
    
    def build(self, sections: Optional[List[str]] = None) -> nbf.NotebookNode:
        """
        Build notebook with specified sections.
        
        Args:
            sections: List of section names to include:
                ['title', 'convergence', 'wall_variables', 'field_contours', 'summary']
                If None, includes all sections.
        
        Returns:
            nbformat Notebook object
        """
        if sections is None:
            sections = ['title', 'convergence', 'wall_variables', 'field_contours', 'summary']
        
        section_methods = {
            'title': self.add_title_section,
            'convergence': self.add_convergence_section,
            'wall_variables': self.add_wall_variables_section,
            'field_contours': self.add_field_contours_section,
            'summary': self.add_summary_section,
        }
        
        for section in sections:
            if section in section_methods:
                try:
                    section_methods[section]()
                except Exception as e:
                    print(f'Warning: error building {section} section: {e}')
        
        return self.notebook
    
    def save(self, output_path: Path):
        """
        Save notebook to file.
        
        Args:
            output_path: Where to save .ipynb file
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            nbf.write(self.notebook, f)
        
        print(f'Report saved: {output_path}')