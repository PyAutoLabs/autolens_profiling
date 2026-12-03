#!/bin/bash
#SBATCH -J psr_gpucheck
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=8gb
#SBATCH -t 00:15:00
#SBATCH -o output/%x_%j.out
#SBATCH -e error/%x_%j.err
P=/mnt/ral/jnightin/development/point_solver_robust
cd $P && source activate.sh
export JAX_PLATFORMS=cuda
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import jax, jaxlib; print(jax.__version__, jaxlib.__version__, jax.devices())"
