# THIS IS A TEMPORARY DEMO FUNCTION

import tecplot_runner

runner = tecplot_runner.TecplotBatchRunner('C:\\Users\\zduro\\cfd_locl\\cases\\starting_ramc\\testing_scaling_downstream\\fvs.dat','C:\\Users\\zduro\\Downloads')

runner.load_solution()

# Extract streamtraces in POINT format
streamtrace_path = runner.extract_streamtraces(
    var_index=9,
    output_filename='streamtraces.dat'
)

# Plot streamtrace data
plot_results = runner.plot_extracted_streamtraces(
    streamtrace_file=streamtrace_path,
    variables=['y', 'p', 'rho', 't', 'vmag']
)

for var, fig_path in plot_results.items():
    print(f'{var}: {fig_path}')