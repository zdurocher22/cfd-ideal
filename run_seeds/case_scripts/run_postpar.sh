#!/bin/bash
#SBATCH -N 1
#SBATCH -n 8
source /etc/profile
export US3D_LICENSE=29750@nlp-0
module use /home/gridsan/zdurocher/opt/us3d/1.2.0
module load us3d-module
module load mpi/openmpi-4.1.8
#us3d-prepar --grid=AFRL_3D_15Mi.cas --output=grid.h5 --conn=conn.h5
#us3d-genbc --grid=grid.h5 --ns=1#mpirun -np 1 us3d-prepar --grid=cav_2.cas --output=cav_2.h5 --conn=conn.h5
#mpirun -np 1 us3d-prepar --grid=Half_StructuredAll.cas --output=grid.h5 --conn=conn.h5
#mpirun -np 16 us3d --grid=output.h5 --conn=conn.h5 --input=input.inp --gas=air-perfect.dat
#mkdir data_fluid
#mv data.h5 data_F300.h5
#mv data_F* data_fluid/
#mv convergence.dat data_fluid
#rm convergence-vars.dat#mkdir data_solid
#rm data.000*
#mv data_solid.h5 data_solid
#mv slices_solid.h5 data_solid
#mv convergence-solid* data_solid#LLsub postpar.sh
mpirun -np 8 us3d-postpar --grid=grid.h5 --conn=conn.h5 --data=data.h5 --script=post.scr
