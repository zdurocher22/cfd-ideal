from read_cht_slices import CHT_SliceReader_Traj

h5_path = "C:\\Users\\zduro\\cfd_locl\\cases\\big_grid_trajectory\\small_grid_for_quick_testing\\traj1_slurmtesting\\slices_solid.h5"

with CHT_SliceReader_Traj(h5_path) as reader:
    reader.print_summary()