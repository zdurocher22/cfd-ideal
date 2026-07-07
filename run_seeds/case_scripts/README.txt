The scripts contained here are not intended to be run as part of the local workflow.
Instead, they are just staged here before being copied to case directories and pushed to the remote HPC.
run_prepar.sh runs the US3D preparation program to create grid and connectivity files from a case file.
sendit.sh is the slurm batch submission file
run_postpar.sh runs the US3D post-processing program to produce readable outputs from the solution data file.
post.scr gives settings for US3D post-processing and is required to run the postpar program.