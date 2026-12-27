#!/bin/sh
#SBATCH --job-name=salmonpy-cases
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
# Edit launcher, allocation and environment for the facility before submission.
# Run the separate --check command on the management node before submission.
set -eu
: "${SALMONPY_PYTHON:?Set SALMONPY_PYTHON to the installed Python}"
: "${RUN_CONFIG:?Set RUN_CONFIG to the checked MPI batch JSON}"
: "${RUN_OUTPUT:?Set RUN_OUTPUT to a new output directory}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
# One launcher for the whole allocation. Never start another launcher in runner.
srun "$SALMONPY_PYTHON" -m salmonpy.examples.structure_batch_mpi "$RUN_CONFIG" --run "$RUN_OUTPUT"
