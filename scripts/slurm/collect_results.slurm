#!/bin/bash -l
# A CPU-only afterany collector. Keep its own log outside the group being closed.
#SBATCH --job-name=creditpfn-collect
#SBATCH --clusters=mindwell
#SBATCH --partition=batch_graniterapids
#SBATCH --account=lp_verbekelab
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=03:00:00
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --export=ALL
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
group="${1:?experiment group required}"
version="${2:?version required}"
export CREDITPFN_EXPERIMENT=general CREDITPFN_USE_SCRATCH=0 CREDITPFN_REQUIRE_STAGING=1
unset CREDITPFN_CONFIG CREDITPFN_RUNTIME_ACCEPTANCE CREDITPFN_PILOT_RUN CREDITPFN_PILOT_SET
source scripts/slurm/_job_log.sh
start_job_log collect
echo "Collecting $group as $version"
source scripts/slurm/_activate_env.sh
python -B -m src.utils.campaign_store collect "$group" --version "$version"
