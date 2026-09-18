"""
generate_report.py

Master orchestration script for CFD report generation.

Usage:
    python generate_report.py [config_file]

If no config file specified, looks for config.yaml in current directory.
"""

import sys
import numpy as np

# Fix Windows Unicode encoding
if sys.platform.startswith('win'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
    
import subprocess
from pathlib import Path
from datetime import datetime

# Import our modules
from config import ConfigLoader
from readers import (
    ConvergenceReader, InputFileReader, CaseSeedReader, GridMetricsReader,
    count_cells_in_BL
)
from unified_tecplot_reader import UnifiedTecplotReader
from plot_convergence import generate_convergence_plots
from plot_wvars import plot_wall_variables, compute_wall_statistics
from tecplot_runner import TecplotBatchRunner
from data_structures import CFDRunResults, FieldContourPlot, FieldContoursResults, GridGenerationDetails, LineProfileResults, ComputationStats
from notebook_builder import NotebookBuilder


import tecplot as tp
from tecplot.exception import *
from tecplot.constant import *


def main():
    """Main report generation workflow."""

    print("running new layout\n\n")
    tp.new_layout()
    print("\n\nran new layout")
    
    # ══════════════════════════════════════════════════════════════════════════
    # STEP 1: Load configuration
    # ══════════════════════════════════════════════════════════════════════════
    
    config_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('config.yaml')
    
    print(f'\n{"="*70}')
    print('CFD REPORT GENERATION')
    print(f'{"="*70}\n')
    
    print(f'Loading config: {config_path}')
    try:
        config = ConfigLoader(config_path)
    except Exception as e:
        print(f'ERROR loading config: {e}')
        sys.exit(1)
    
    case_dir = config.resolve_case_dir()
    processed_dir = case_dir / 'processed_results'
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    print(f'Case directory: {case_dir}')
    print(f'Output directory: {processed_dir}\n')
    
    # Initialize results container
    results = CFDRunResults(
        run_name=config.get('run', 'name', default='CFD Run'),
        case_dir=case_dir,
        timestamp=datetime.now(),
        report_output_dir=processed_dir,
    )

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 1.5: Read input file
    # ══════════════════════════════════════════════════════════════════════════
    
    print('Reading input file...')
    try:
        input_path = config.resolve_file_path('input_path')
        input_reader = InputFileReader(input_path)
        results.input_file_content = input_reader.read_input_file()
        if results.input_file_content:
            print(f'  Input file read: {input_path.name}')
    except Exception as e:
        print(f'  WARNING: could not read input file: {e}')

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 1.6: Read grid generation details
    # ══════════════════════════════════════════════════════════════════════════
    
    print('Reading grid generation details...')
    try:
        # Read case seed
        case_seed_path = config.resolve_file_path('case_seed_path')
        seed_reader = CaseSeedReader(case_seed_path)
        seed_values = seed_reader.read_grid_sizing()
        
        # Read grid metrics
        grid_metrics_path = config.resolve_file_path('grid_metrics_path')
        metrics_reader = GridMetricsReader(grid_metrics_path)
        metrics = metrics_reader.read_metrics()

        # Store in results
        results.grid_generation = GridGenerationDetails(
            inner_layers=seed_values.get('inner_layers'),
            outer_layers=seed_values.get('outer_layers'),
            flowwise_points=seed_values.get('flowwise_points'),
            nose_spacing=seed_values.get('nose_spacing'),
            shock_spacing=seed_values.get('shock_spacing'),
            target_yplus=seed_values.get('target_yplus'),
            downstream_growth_factor_body=seed_values.get('downstream_growth_factor_body'),
            downstream_growth_factor_shock=seed_values.get('downstream_growth_factor_shock'),
            first_cell_height=seed_values.get('first_cell_height'),
            total_cells=metrics.get('total_cells'),
            max_equiangle_skewness=metrics.get('max_equiangle_skewness'),
            max_area_ratio=metrics.get('max_area_ratio'),
            max_aspect_ratio=metrics.get('max_aspect_ratio'),
        )


        if any(seed_values.values()) or any(metrics.values()):
            print('  Grid generation details loaded.')
    
    except Exception as e:
        print(f'  WARNING: could not read grid details: {e}')

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 1.6.5: Initialize unified tecplot reader (will read both files ONCE)
    # ══════════════════════════════════════════════════════════════════════════
    
    print('Preparing unified tecplot reader...')
    tecplot_reader = None
    tecplot_data = None
    fvs_grids = {}
    
    try:
        wvars_path = config.resolve_file_path('wvars_path')
        fvs_path = config.resolve_file_path('fvs_path')
        case_seed_path = config.resolve_file_path('case_seed_path')
        
        # Get grid dimensions from case seed (already read in STEP 1.6)
        n_x = results.grid_generation.flowwise_points
        n_y_inner = results.grid_generation.inner_layers
        n_y_outer = results.grid_generation.outer_layers
        
        if wvars_path.exists() and fvs_path.exists() and n_x > 0:
            tecplot_reader = UnifiedTecplotReader(
                wvars_path=wvars_path,
                fvs_path=fvs_path,
                n_x=n_x,
                n_y_inner=n_y_inner,
                n_y_outer=n_y_outer,
                verbose=False
            )
            # Note: Will call tecplot_reader.read_all() later when needed
            print(f'  ✓ Tecplot reader initialized: n_x={n_x}, n_y_inner={n_y_inner}, n_y_outer={n_y_outer}')
        else:
            print(f'  WARNING: Cannot initialize tecplot reader (missing files or grid dimensions)')
    except Exception as e:
        print(f'  WARNING: Could not initialize tecplot reader: {e}')
        tecplot_reader = None

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 1.7: Read SLURM job metadata
    # ══════════════════════════════════════════════════════════════════════════
    
    print('Reading SLURM job metadata...')
    try:
        from readers import SLURMReader
        
        # Try to get SLURM file path from config, otherwise auto-discover
        slurm_path = config.get('files', 'slurm_path')
        
        if slurm_path:
            slurm_reader = SLURMReader(slurm_file_path=Path(slurm_path))
        else:
            # Auto-discover from case directory
            slurm_reader = SLURMReader(case_dir=case_dir)
        
        slurm_data = slurm_reader.read_slurm_data()
        
        # Extract values
        num_procs = slurm_data.get('num_processors')
        total_time_val = slurm_data.get('total_time_value')
        total_time_units = slurm_data.get('total_time_units')
        
        if num_procs and total_time_val:
            # Convert total time to seconds for core-hour calculation
            time_seconds = total_time_val
            if total_time_units and total_time_units.lower() == 'mins':
                time_seconds = total_time_val * 60
            elif total_time_units and total_time_units.lower() == 'hours':
                time_seconds = total_time_val * 3600
            
            # Calculate core hours
            core_seconds = num_procs * time_seconds
            core_hours = core_seconds / 3600
            
            # Calculate core hours per cell
            total_cells = results.grid_generation.total_cells
            core_hours_per_cell = core_hours / total_cells if total_cells else None
            
            # Store in results
            results.comp_stats = ComputationStats(
                num_processors=num_procs,
                total_time_value=total_time_val,
                total_time_units=total_time_units,
                core_hours=core_hours,
                core_hours_per_cell=core_hours_per_cell,
            )
            
            print(f'  SLURM data loaded: {num_procs} procs, {total_time_val} {total_time_units}')
        else:
            print('  WARNING: could not extract processor count or total time from SLURM')
    
    except Exception as e:
        print(f'  WARNING: could not read SLURM data: {e}')

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 2: Read convergence data
    # ══════════════════════════════════════════════════════════════════════════
    
    print('Reading convergence data...')
    try:
        conv_reader = ConvergenceReader(case_dir)
        results.convergence = conv_reader.extract_convergence_results()
        
        # Get full variable arrays for plotting
        varnames = conv_reader.read_varnames()
        conv_data = conv_reader.read_data()
        variables = {
            name: conv_data[:, i] for i, name in enumerate(varnames[:conv_data.shape[1]])
        }
        
        # Generate convergence plots
        print('  Generating convergence plots...')
        results.convergence.figures = generate_convergence_plots(variables)
        
    except Exception as e:
        print(f'  WARNING: could not read convergence data: {e}')


    # ══════════════════════════════════════════════════════════════════════════
    # STEP 3: Read wall variables (using unified tecplot reader)
    # ══════════════════════════════════════════════════════════════════════════
    
    print('Reading wall variables (via unified tecplot reader)...')
    try:
        # Read tecplot data ONCE using unified reader
        if tecplot_reader is not None:
            print('  Calling tecplot_reader.read_all()...')
            tecplot_data = tecplot_reader.read_all()
            results.tecplot_data = tecplot_data
            
            # Extract wvars data into dict format for backward compatibility
            wvars_cc = tecplot_data.wvars.cell_centered
            wall_data = {
                'x_cell': wvars_cc.x,  # n_x-1 cell-centered x values
                'y_cell': wvars_cc.y,
                'z_cell': wvars_cc.z,
            }
            
            # Add all cell-centered variables
            for varname, vardata in wvars_cc.variables.items():
                wall_data[varname] = vardata
            
            print(f'  ✓ Loaded tecplot_data: {len(wvars_cc.variables)} wvars variables')
            print(f'    Wall data has {len(wall_data)} entries: {sorted(wall_data.keys())}')
            
            # Generate wall variable plots
            print('  Generating wall variable plots...')
            results.wall_quantities.figures = plot_wall_variables(wall_data)
            
            # Compute statistics
            print('  Computing wall statistics...')
            wall_stats = compute_wall_statistics(wall_data)
            
            # Store statistics in results
            from data_structures import StatisticsSummary
            for varname, stats_dict in wall_stats.items():
                results.wall_quantities.statistics[varname] = StatisticsSummary(
                    min=stats_dict['min'],
                    max=stats_dict['max'],
                    mean=stats_dict['mean'],
                    location_of_max=stats_dict['max_location'],
                )
            
            results.wall_quantities.n_points = wall_data['x_cell'].shape[0]
            
            # Extract boundary layer thickness (BLT/delta) from wvars
            print('  Extracting boundary layer thickness from wvars...')
            try:
                n_x = results.grid_generation.flowwise_points
                if 'boundary_layer_thickness' in wvars_cc.variables:
                    BLTs = wvars_cc.variables['boundary_layer_thickness']
                    print(f'  ✓ Extracted {len(BLTs)} BLT values')
                    print(f'    Range: [{BLTs.min():.3e}, {BLTs.max():.3e}]')
                elif 'delta' in wall_data:
                    BLTs = wall_data['delta']
                    print(f'  ✓ Extracted {len(BLTs)} BLT values from delta')
                    print(f'    Range: [{BLTs.min():.3e}, {BLTs.max():.3e}]')
                else:
                    print('  WARNING: BLT/delta not found in wvars')
                    BLTs = None
            except Exception as e:
                print(f'  WARNING: could not extract BLT: {e}')
                BLTs = None
            
            # Use cell-centered data from tecplot to count BL cells
            if tecplot_data.fvs.cell_centered.x.size > 0 and BLTs is not None:
                print('  Counting cells in boundary layer...')
                try:
                    # CRITICAL FIX: wvars is stored in REVERSE flowwise order compared to fvs
                    # BLTs[0] corresponds to the last x-position in fvs, not the first
                    # Reverse BLTs to align with fvs flowwise ordering
                    BLTs_aligned = np.flip(BLTs)
                    print(f'  ℹ Reversed BLTs from reverse order to match FVS orientation')
                    print(f'    After reverse - Range: [{BLTs_aligned.min():.3e}, {BLTs_aligned.max():.3e}]')
                    
                    bl_cell_counts = count_cells_in_BL(
                        x_cc=tecplot_data.fvs.cell_centered.x,
                        y_cc=tecplot_data.fvs.cell_centered.y,
                        BLTs=BLTs_aligned
                    )

                    print(bl_cell_counts)                    
                    # Store in results
                    results.wall_quantities.bl_node_counts = bl_cell_counts
                    if tecplot_data.fvs.nodal.x.ndim == 2:
                        results.wall_quantities.wall_x_coords = tecplot_data.fvs.nodal.x[:, 0]
                    
                    # Re-generate wall variable plots to include BL cell count
                    wall_data['bl_node_counts'] = bl_cell_counts
                    print('  Re-generating wall variable plots with BL data...')
                    results.wall_quantities.figures = plot_wall_variables(wall_data)
                    print('  ✓ BL node counts computed and integrated')
                
                except Exception as e:
                    print(f'  WARNING: could not count BL cells: {e}')
            else:
                print('  (No cell-centered data available for BL cell counting)')
        else:
            print('  WARNING: tecplot_reader not initialized (skipping tecplot data read)')
            tecplot_data = None
    
    except Exception as e:
        print(f'  WARNING: could not read tecplot data: {e}')
        tecplot_data = None
    
    # ══════════════════════════════════════════════════════════════════════════
    # STEP 4: Generate field contour plots (skip if not in notebook sections)
    # ══════════════════════════════════════════════════════════════════════════
    
    # Check if any Tecplot-dependent sections are requested
    tecplot_sections = {'line_profiles', 'trailing_edge_probes', 'field_contours'}
    sections_to_build = config.get('report', 'include_sections', default=[
        'title', 'convergence', 'wall_variables', 'summary'
    ])
    needs_tecplot = any(s in tecplot_sections for s in sections_to_build)
    
    if needs_tecplot:
        print('Generating field contour plots...')
        try:
            fvs_path = config.resolve_file_path('fvs_path')
            plots_config = config.get('plotting', 'contours', default=[])
            
            if fvs_path.exists():
                try:
                    runner = TecplotBatchRunner(fvs_path, processed_dir)
                    runner.load_solution()

                    print('  Extracting streamtrace plots...')
                    try:
                        streamtrace_path = runner.extract_streamtraces(
                            var_index=9,
                            output_filename='streamtraces.dat',
                        )
                        streamtrace_figures = runner.plot_extracted_streamtraces(
                            streamtrace_file=streamtrace_path,
                            variables=['y', 'p', 'rho', 't', 'vmag'],
                        )
                        results.line_profiles.line_path = streamtrace_path
                        results.line_profiles.figures = streamtrace_figures
                    except Exception as streamtrace_error:
                        print(f'  WARNING: streamtrace extraction failed: {streamtrace_error!r}')

                    print('  Extracting trailing edge probes...')
                    try:
                        trailing_edge_result = runner.extract_trailing_edge_probes()
                        results.trailing_edge_probes = trailing_edge_result
                        print(f'  ✓ Trailing edge probes extracted and stored')
                    except Exception as probe_error:
                        print(f'  WARNING: trailing edge probe extraction failed: {probe_error!r}')

                    if plots_config:
                        png_results = runner.generate_plots(plots_config)
                        
                        # Extract field statistics from tecplot data if available
                        field_stats = {}
                        if tecplot_data and tecplot_data.fvs and tecplot_data.fvs.cell_centered:
                            # Compute basic statistics for each cell-centered variable
                            for varname, var_data in tecplot_data.fvs.cell_centered.variables.items():
                                if var_data.size > 0:
                                    field_stats[varname] = {
                                        'min': float(np.min(var_data)),
                                        'max': float(np.max(var_data)),
                                        'mean': float(np.mean(var_data)),
                                        'std': float(np.std(var_data)),
                                    }
                        
                        # Create FieldContourPlot objects
                        for config_item in plots_config:
                            varname = config_item.get('label', config_item.get('filename', ''))
                            image_path = png_results.get(varname)
                            
                            plot_obj = FieldContourPlot(
                                variable=varname,
                                variable_index=config_item.get('variable_index'),
                                colormap=config_item.get('colormap', 'Modern'),
                                image_path=image_path,
                                statistics=field_stats.get(varname),
                            )
                            results.field_contours.plots.append(plot_obj)
                
                except RuntimeError as e:
                    print(f'  WARNING: Tecplot not available: {e}')
            else:
                print(f'  WARNING: {fvs_path} not found. Skipping field plots and streamline extraction.')
            
        except Exception as e:
            print(f'  WARNING: could not generate field plots: {e}')
    else:
        print('(Skipping Tecplot-dependent sections: not included in report configuration)')
    
    # ══════════════════════════════════════════════════════════════════════════
    # STEP 5: Generate Jupyter notebook
    # ══════════════════════════════════════════════════════════════════════════
    
    print('Building Jupyter notebook...')
    try:
        sections = config.get('report', 'include_sections', default=[
            'title', 'convergence', 'wall_variables', 'summary'
        ])
        
        builder = NotebookBuilder(results)
        notebook = builder.build(sections=sections)
        
        report_filename = f'CFD_Report_{results.timestamp.strftime("%Y%m%d_%H%M%S")}.ipynb'
        report_path = processed_dir / report_filename
        
        builder.save(report_path)
        print(f'Report saved: {report_path}')
        
    except Exception as e:
        print(f'  ERROR: could not generate notebook: {e}')
        sys.exit(1)
    
    # ══════════════════════════════════════════════════════════════════════════
    # STEP 6: Export stats JSON for future comparisons
    # ══════════════════════════════════════════════════════════════════════════
    
    print('Exporting statistics...')
    stats_path = processed_dir / 'stats.json'
    results.save_stats_json(stats_path)
    print(f'Saved stats to: {stats_path}')
    
    # ══════════════════════════════════════════════════════════════════════════
    # STEP 7: Generate HTML from notebook
    # ══════════════════════════════════════════════════════════════════════════
    
    print('Generating HTML report...')
    html_path = None
    try:
        html_filename = report_filename.replace('.ipynb', '.html')
        html_path = processed_dir / html_filename
        
        subprocess.run([
            "jupyter", "nbconvert", "--to", "html",
            str(report_path),
            f"--output={html_filename}",
            f"--output-dir={processed_dir}"
        ], check=True, capture_output=True)
        
        print(f'HTML report saved: {html_path}')
        
    except subprocess.CalledProcessError as e:
        print(f'  WARNING: HTML conversion failed: {e}')
    
    # ══════════════════════════════════════════════════════════════════════════
    # STEP 8: Generate PDF from HTML using pdfkit
    # ══════════════════════════════════════════════════════════════════════════
    
    pdf_path = None
    print("Generating PDF report...")
    try:
        import pdfkit
        
        if html_path is None or not html_path.exists():
            print("  WARNING: HTML file not available, skipping PDF generation")
        else:
            pdf_filename = report_filename.replace('.ipynb', '.pdf')
            pdf_path = processed_dir / pdf_filename
            
            # Configure pdfkit options
            options = {
                'page-size': 'A4',
                'margin-top': '0.75in',
                'margin-right': '0.75in',
                'margin-bottom': '0.75in',
                'margin-left': '0.75in',
                'enable-local-file-access': None,  # Allow local file access
            }
            
            # Convert HTML to PDF
            pdfkit.from_file(str(html_path), str(pdf_path), options=options)
            print(f'PDF report saved: {pdf_path}')
        
    except ImportError:
        print("  WARNING: pdfkit not installed. Install with: pip install pdfkit")
    except Exception as e:
        print(f"  WARNING: PDF generation failed: {e}")
        print(f"  Make sure wkhtmltopdf is installed from: https://wkhtmltopdf.org/download.html")
    
    # ══════════════════════════════════════════════════════════════════════════
    # STEP 9: Export tecplot data to Excel (using unified reader)
    # ══════════════════════════════════════════════════════════════════════════
    
    print('Exporting tecplot data to Excel...')
    try:
        if tecplot_data is not None and tecplot_reader is not None:
            print('  Exporting via UnifiedTecplotReader.export_to_excel()...')
            excel_path = tecplot_reader.export_to_excel(tecplot_data, processed_dir)
            print(f'  ✓ Excel export successful: {excel_path.name}')
        else:
            print('  WARNING: tecplot_data not available for Excel export')
    except Exception as e:
        print(f'  WARNING: Excel export error: {e}')
    
    # ══════════════════════════════════════════════════════════════════════════
    # Summary
    # ══════════════════════════════════════════════════════════════════════════
    
    print(f'\n{"="*70}')
    print('✓ REPORT GENERATION COMPLETE')
    print(f'{"="*70}')
    print(f'Report (Notebook): {report_path.name}')
    if html_path and html_path.exists():
        print(f'Report (HTML): {html_path.name}')
    if pdf_path and pdf_path.exists():
        print(f'Report (PDF): {pdf_path.name}')
    print(f'Output directory: {processed_dir}')
    print(f'{"="*70}\n')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\n\nInterrupted by user.')
        sys.exit(1)
    except Exception as e:
        print(f'\n\nFATAL ERROR: {e}')
        import traceback
        traceback.print_exc()
        sys.exit(1)