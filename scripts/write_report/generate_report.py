"""
generate_report.py

Master orchestration script for CFD report generation.

Usage:
    python generate_report.py [config_file]

If no config file specified, looks for config.yaml in current directory.
"""

import sys
import io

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
    ConvergenceReader, WallVariablesReader, FieldStatsExtractor, InputFileReader, CaseSeedReader, GridMetricsReader
)
from plot_convergence import generate_convergence_plots
from plot_wvars import plot_wall_variables, compute_wall_statistics
from tecplot_runner import TecplotBatchRunner
from data_structures import CFDRunResults, FieldContourPlot, FieldContoursResults, GridGenerationDetails, LineProfileResults, ComputationStats
from notebook_builder import NotebookBuilder


def main():
    """Main report generation workflow."""
    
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
    # STEP 3: Read wall variables
    # ══════════════════════════════════════════════════════════════════════════
    
    print('Reading wall variables...')
    try:
        wvars_path = config.resolve_file_path('wvars_path')
        wvars_reader = WallVariablesReader(wvars_path)
        wall_data = wvars_reader.read_wall_variables()
        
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
        
    except Exception as e:
        print(f'  WARNING: could not read wall variables: {e}')
    
    # ══════════════════════════════════════════════════════════════════════════
    # STEP 4: Generate field contour plots
    # ══════════════════════════════════════════════════════════════════════════
    
    print('Generating field contour plots...')
    try:
        fvs_path = config.resolve_file_path('fvs_path')
        plots_config = config.get('plotting', 'contours', default=[])
        
        if fvs_path.exists():
            try:
                runner = TecplotBatchRunner(fvs_path, processed_dir)
                runner.load_solution()

                print('  Extracting stagnation streamline line...')
                try:
                    line_results = runner.extract_stagnation_line(processed_dir / 'line.dat')
                    results.line_profiles.line_path = line_results['line_path']
                    results.line_profiles.variables = line_results['data']
                    results.line_profiles.figures = line_results['figures']
                except Exception as line_error:
                    print(f'  WARNING: streamline extraction failed: {line_error!r}')

                if plots_config:
                    png_results = runner.generate_plots(plots_config)
                    
                    # Extract field statistics
                    print('  Extracting field statistics...')
                    stats_extractor = FieldStatsExtractor(fvs_path)
                    field_stats = stats_extractor.extract_field_statistics()
                    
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
    
    # ══════════════════════════════════════════════════════════════════════════
    # STEP 5: Generate Jupyter notebook
    # ══════════════════════════════════════════════════════════════════════════
    
    print('Building Jupyter notebook...')
    try:
        sections = config.get('report', 'include_sections', default=[
            'title', 'convergence', 'wall_variables', 'field_contours', 'summary'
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