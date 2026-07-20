#!/bin/bash
#SBATCH --job-name=bbo_benchmark
#SBATCH --output=bbo_benchmark_%j.log
#SBATCH --error=bbo_benchmark_%j.log
#SBATCH --partition=c23ms
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16GB
#SBATCH --time=4:00:00

echo "=========================================="
echo "BBO Competition Benchmark with Detailed Trajectories"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo "=========================================="

cd /home/lwf27070/reproducibility

# Run full competition benchmark
# - 3 trials per optimizer-benchmark combination (like BBO competition)
# - 16 iterations × 8 batch = 128 evaluations per trial
# - Saves median/mean/std across trials
# - Detailed trajectories saved to trajectories_<timestamp>/ directory
export TEST_ITERS=16
export TEST_BATCH=8
export N_TRIALS=3

echo ""
echo "Running comprehensive benchmark with detailed trajectories..."
echo "Settings: ${N_TRIALS} trials × ${TEST_ITERS} iterations × ${TEST_BATCH} batch"
echo "Total: $((N_TRIALS * TEST_ITERS * TEST_BATCH * 8 * 14)) evaluations (3 trials × 8 optimizers × 14 benchmarks × 128 evals)"
echo ""

python3 test_all_optimizers.py

echo ""
echo "=========================================="
echo "Benchmark complete!"
echo "End time: $(date)"
echo "=========================================="
