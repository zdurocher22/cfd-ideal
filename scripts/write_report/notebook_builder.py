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
    
    def add_input_file_section(self):
        """Add input file contents."""
        if not self.results.input_file_content:
            return
        
        self._add_markdown('## Input File')
        
        # Wrap in markdown code block (monospace)
        code_block = f'```\n{self.results.input_file_content}\n```'
        self._add_markdown(code_block)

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
        # self._add_markdown(summary_md)
        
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
        
        # Statistics table with compact HTML
        if wall.statistics:
            self._add_markdown('### Summary Statistics')
            
            # Build HTML table on single lines
            rows = []
            for varname in sorted(wall.statistics.keys()):
                stat = wall.statistics[varname]
                mean_str = f'{stat.mean:.3e}' if stat.mean else '-'
                rows.append(f'<tr><td>{varname}</td><td style="text-align:right">{stat.min:.3e}</td><td style="text-align:right">{stat.max:.3e}</td><td style="text-align:right">{mean_str}</td></tr>')
            
            html_table = '<table style="font-size:11px; line-height:1.2; border-collapse:collapse; margin:5px 0;"><tr style="background-color:#f0f0f0;"><th style="border:1px solid #ddd; padding:2px 5px;">Variable</th><th style="border:1px solid #ddd; padding:2px 5px;">Min</th><th style="border:1px solid #ddd; padding:2px 5px;">Max</th><th style="border:1px solid #ddd; padding:2px 5px;">Mean</th></tr>'
            html_table += ''.join(rows)
            html_table += '</table>'
            
            self._add_markdown(html_table)
        
        # Plots
        for plot_name, fig in wall.figures.items():
            caption = plot_name.replace('_', ' ').title()
            self._add_figure(fig, caption)
    
    def add_line_profiles_section(self):
        """Add streamtrace plots."""
        line_profiles = self.results.line_profiles
        if not line_profiles.line_path and not line_profiles.figures:
            return

        self._add_markdown('## Streamtrace Profiles')
        self._add_markdown(f'Streamtrace data saved to {line_profiles.line_path.name if line_profiles.line_path else "streamtraces.dat"}.')

        for varname, figure_path in line_profiles.figures.items():
            if figure_path and Path(figure_path).exists():
                self._add_image_file(Path(figure_path), f'{varname} along streamtraces')

    def add_trailing_edge_probes_section(self):
        """Add trailing edge probe data table."""
        try:
            if not self.results.trailing_edge_probes or not self.results.trailing_edge_probes.get('data'):
                return
            
            self._add_markdown('## Trailing Edge Probes')
            
            probe_data = self.results.trailing_edge_probes['data']
            
            # Check if we have data
            if not probe_data:
                self._add_markdown('No trailing edge probe data available.')
                return
            
            # Get all variable names and determine number of probes
            var_names = sorted(probe_data.keys())
            first_var_data = probe_data[var_names[0]] if var_names else None
            n_probes = len(first_var_data) if first_var_data is not None else 0
            
            if n_probes == 0:
                self._add_markdown('No probe data available.')
                return
            
            # Build HTML table: probes as rows, variables as columns
            # Header row with variable names
            header_row = '<tr style="background-color:#f0f0f0;"><th style="border:1px solid #ddd; padding:2px 5px;">Probe #</th>'
            for var_name in var_names:
                header_row += f'<th style="border:1px solid #ddd; padding:2px 5px;">{var_name}</th>'
            header_row += '</tr>'
            
            # Data rows
            data_rows = []
            for probe_idx in range(n_probes):
                row = f'<tr><td style="border:1px solid #ddd; padding:2px 5px; text-align:center;">{probe_idx + 1}</td>'
                for var_name in var_names:
                    value = probe_data[var_name][probe_idx]
                    value = float(value)  # Convert numpy scalar to Python float
                    # Format based on variable type
                    if var_name in ['x', 'y', 'z']:
                        formatted = f'{value:.6f}'
                    else:
                        formatted = f'{value:.3e}'
                    row += f'<td style="border:1px solid #ddd; padding:2px 5px; text-align:right;">{formatted}</td>'
                row += '</tr>'
                data_rows.append(row)
            
            # Assemble final HTML table
            html_table = '<table style="font-size:11px; line-height:1.2; border-collapse:collapse; margin:5px 0;">'
            html_table += header_row
            html_table += ''.join(data_rows)
            html_table += '</table>'
            
            self._add_markdown(html_table)
            print(f'  -> Table complete: {n_probes} rows added')
            
            self._add_markdown('')  # Blank line for spacing
        
        except Exception as e:
            print(f'ERROR in add_trailing_edge_probes_section: {e}')
            import traceback
            traceback.print_exc()
            self._add_markdown(f'**Error generating trailing edge probe table:** {e}')

    def add_field_contours_section(self):
        """Add field contours: density full width, then 2x2 grid."""
        field = self.results.field_contours
        
        self._add_markdown('## Field Contours')
        
        # Density full size
        density_plot = next((p for p in field.plots if 'density' in p.variable.lower()), None)
        if density_plot and density_plot.image_path:
            self._add_image_file(Path(density_plot.image_path))
        
        # Other plots in 2x2 grid using HTML table
        other_plots = [p for p in field.plots if 'density' not in p.variable.lower()]
        
        if len(other_plots) >= 4:
            html_table = '<table><tr>'
            for i, plot in enumerate(other_plots[:4]):
                if i == 2:
                    html_table += '</tr><tr>'
                img_html = f'<td><img src="./{plot.image_path.name}" width="100%"></td>'
                html_table += img_html
            html_table += '</tr></table>'
            self._add_markdown(html_table)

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
        # for plot_config in field.plots:
        #     self._add_markdown(f'### {plot_config.variable.title()}')
            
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
                ['title', 'convergence', 'wall_variables', 'line_profiles', 'trailing_edge_probes', 'field_contours', 'summary']
                If None, includes all sections.
        
        Returns:
            nbformat Notebook object
        """
        if sections is None:
            sections = ['title', 'input_file', 'convergence', 'wall_variables', 'line_profiles', 'trailing_edge_probes', 'field_contours', 'summary']
        
        section_methods = {
            'title': self.add_title_section,
            'input_file': self.add_input_file_section,
            'grid_generation': self.add_grid_generation_section,
            'convergence': self.add_convergence_section,
            'wall_variables': self.add_wall_variables_section,
            'line_profiles': self.add_line_profiles_section,
            'trailing_edge_probes': self.add_trailing_edge_probes_section,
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

    def add_grid_generation_section(self):
        """Add grid generation details (seed values and quality metrics)."""
        grid = self.results.grid_generation
        comp = self.results.comp_stats
        
        # Check if any data exists
        if not any([grid.inner_layers, grid.outer_layers, grid.flowwise_points,
                    grid.nose_spacing, grid.shock_spacing, grid.target_yplus,
                    grid.total_cells, grid.max_equiangle_skewness,
                    grid.max_area_ratio, grid.max_aspect_ratio,
                    comp.num_processors, comp.total_time_value,
                    comp.core_hours, comp.core_hours_per_cell]):
            return
        
        self._add_markdown('## Grid Generation')
        
        # Seed values table
        if any([grid.inner_layers, grid.outer_layers, grid.flowwise_points,
                grid.nose_spacing, grid.shock_spacing, grid.target_yplus,
                grid.downstream_growth_factor_body, grid.downstream_growth_factor_shock, grid.first_cell_height]):
            self._add_markdown('### Mesh Seed Parameters')
            
            rows = []
            if grid.inner_layers is not None:
                rows.append(f'<tr><td>Inner Layers</td><td style="text-align:right">{grid.inner_layers}</td></tr>')
            if grid.outer_layers is not None:
                rows.append(f'<tr><td>Outer Layers</td><td style="text-align:right">{grid.outer_layers}</td></tr>')
            if grid.flowwise_points is not None:
                rows.append(f'<tr><td>Flowwise Points</td><td style="text-align:right">{grid.flowwise_points}</td></tr>')
            if grid.nose_spacing is not None:
                rows.append(f'<tr><td>Nose Spacing</td><td style="text-align:right">{grid.nose_spacing:.3e}</td></tr>')
            if grid.shock_spacing is not None:
                rows.append(f'<tr><td>Shock Spacing</td><td style="text-align:right">{grid.shock_spacing:.3e}</td></tr>')
            # if grid.target_yplus is not None:
            #     rows.append(f'<tr><td>Target y+</td><td style="text-align:right">{grid.target_yplus:.3e}</td></tr>')
            if grid.downstream_growth_factor_body is not None:  # ADD
                rows.append(f'<tr><td>Downstream Body Scaling</td><td style="text-align:right">{grid.downstream_growth_factor_body:.3e}</td></tr>')
            if grid.downstream_growth_factor_shock is not None:  # ADD
                rows.append(f'<tr><td>Downstream Shock Scaling</td><td style="text-align:right">{grid.downstream_growth_factor_shock:.3e}</td></tr>')
            if grid.first_cell_height is not None:  # ADD (replace target_yplus)
                rows.append(f'<tr><td>First Cell Height</td><td style="text-align:right">{grid.first_cell_height:.3e}</td></tr>')
            
            if rows:
                html_seed = '<table style="font-size:11px; line-height:1.2; border-collapse:collapse; margin:5px 0;"><tr style="background-color:#f0f0f0;"><th style="border:1px solid #ddd; padding:2px 5px; text-align:left;">Parameter</th><th style="border:1px solid #ddd; padding:2px 5px;">Value</th></tr>'
                html_seed += ''.join(rows)
                html_seed += '</table>'
                self._add_markdown(html_seed)
        
        # Computation stats table (renamed from "Grid Quality Metrics")
        if any([grid.total_cells, grid.max_equiangle_skewness,
                grid.max_area_ratio, grid.max_aspect_ratio,
                comp.num_processors, comp.total_time_value,
                comp.core_hours, comp.core_hours_per_cell]):
            self._add_markdown('### Computation Stats')
            
            rows = []
            # Grid quality metrics
            if grid.total_cells is not None:
                rows.append(f'<tr><td>Total Cells</td><td style="text-align:right">{grid.total_cells:,}</td></tr>')
            if grid.max_equiangle_skewness is not None:
                rows.append(f'<tr><td>Max Equiangle Skewness</td><td style="text-align:right">{grid.max_equiangle_skewness:.4f}</td></tr>')
            if grid.max_area_ratio is not None:
                rows.append(f'<tr><td>Max Area Ratio</td><td style="text-align:right">{grid.max_area_ratio:.2f}</td></tr>')
            if grid.max_aspect_ratio is not None:
                rows.append(f'<tr><td>Max Aspect Ratio</td><td style="text-align:right">{grid.max_aspect_ratio:.1f}</td></tr>')
            
            # SLURM runtime metrics
            if comp.total_time_value is not None and comp.total_time_units:
                rows.append(f'<tr><td>US3D Total Time</td><td style="text-align:right">{comp.total_time_value} {comp.total_time_units}</td></tr>')
            if comp.num_processors is not None:
                rows.append(f'<tr><td>Number of Processors</td><td style="text-align:right">{comp.num_processors}</td></tr>')
            if comp.core_hours is not None:
                rows.append(f'<tr><td>Core Hours</td><td style="text-align:right">{comp.core_hours:.4f}</td></tr>')
            if comp.core_hours_per_cell is not None:
                rows.append(f'<tr><td>Core Hours per Cell</td><td style="text-align:right">{comp.core_hours_per_cell:.6e}</td></tr>')
            
            if rows:
                html_metrics = '<table style="font-size:11px; line-height:1.2; border-collapse:collapse; margin:5px 0;"><tr style="background-color:#f0f0f0;"><th style="border:1px solid #ddd; padding:2px 5px; text-align:left;">Metric</th><th style="border:1px solid #ddd; padding:2px 5px;">Value</th></tr>'
                html_metrics += ''.join(rows)
                html_metrics += '</table>'
                self._add_markdown(html_metrics)