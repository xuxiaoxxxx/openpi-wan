#!/bin/bash
#SBATCH --job-name=Openpi
#SBATCH -p efm_p
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=128
#SBATCH --output=/mnt/petrelfs/xuxiaoxu/code/base_openpi/RoboTwin/policy/openpi/results/beat_block_hammer/logs/%x-%j.out
#SBATCH --error=/mnt/petrelfs/xuxiaoxu/code/base_openpi/RoboTwin/policy/openpi/results/beat_block_hammer/logs/%x-%j.err
##SBATCH --exclude=SH-IDCA1404-10-140-54-70,SH-IDCA1404-10-140-54-65

source ~/.bashrc

# ---------- 通信环境 ----------
export GPUS_PER_NODE=8
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=$((RANDOM % 101 + 20000))

export NCCL_SOCKET_IFNAME=bond0           # 视机房网卡名而定
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

#================================================================================
# 环境变量和环境激活
#================================================================================
echo "Starting job on $(hostname)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node list: $SLURM_JOB_NODELIST"
echo "Number of nodes: $SLURM_NNODES"
echo "Tasks per node: $SLURM_NTASKS_PER_NODE"
echo "GPUs per node: $SLURM_GPUS_ON_NODE"

# 激活你的Conda环境
source activate openpi

# Wandb相关的环境变量
# export WANDB__SERVICE_WAIT=600
# export wandb_mode=online

#================================================================================
# 启动并行训练任务
#================================================================================
echo "Launching torchrun..."


# srun torchrun \ 
#     --nnodes $SLURM_NNODES \ 
#     --nproc_per_node 8 \  
#     --master_addr= $MASTER_ADDR \ 
#     --master_port $MASTER_PORT \ 
#     scripts/train_pytorch.py <config_name> \ 
#     --exp_name multi_demo_clean \ 
#     --save_interval <interval>

srun torchrun \
    --nnodes $SLURM_NNODES \
    --nproc_per_node 8 \
    --rdzv_backend c10d \
    --rdzv_id $SLURM_JOB_ID \
    --rdzv_endpoint $MASTER_ADDR:$MASTER_PORT \
    scripts/train_pytorch.py beat_block_hammer \
    --exp_name multi_demo_clean \
    --save_interval 5000

### temp_adjust_bottle_aloha adjust_bottle_aloha beat_block_hammer temp_beat_block_hammer