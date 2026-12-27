#!/bin/bash
#SBATCH --job-name=thermal_response
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=01:00:00
#SBATCH --output=thermal_response-%j.out
#SBATCH --error=thermal_response-%j.err

# Example allocation only. Set partition/account/modules using your site's rules.
# Keep JSON threads/launcher consistent with the requested allocation.
set -eu
: "${SLURM_JOB_ID:?Submit the edited script as a batch job; do not run it on a login node}"
: "${SLURM_SUBMIT_DIR:?Batch working directory is required}"
: "${SALMONPY_PYTHON:?Set the Python interpreter in the calculation environment}"
: "${RUN_CONFIG:?Set the edited execution JSON path}"
: "${RUN_OUTPUT:?Set a new output directory}"
cd "$SLURM_SUBMIT_DIR"

# One serial Python driver; do not prepend srun/mpiexec to this command.
# QE's launcher is in JSON. Thermal GS/response currently uses one rank per job.
exec "$SALMONPY_PYTHON" -m salmonpy.examples.thermal_response_run "$RUN_CONFIG" "$RUN_OUTPUT"
