#!/bin/bash

#================================================================================
# Slurm SBATCH 参数
#================================================================================
#SBATCH --job-name=OpenVLA-OFT
#SBATCH -p efm_t
#SBATCH -N 4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=128
#SBATCH --quotatype=reserved
#SBATCH --output=/mnt/petrelfs/wangbin1/logs/%x-%j.out
#SBATCH --error=/mnt/petrelfs/wangbin1/logs/%x-%j.err
##SBATCH --exclude=SH-IDCA1404-10-140-54-70,SH-IDCA1404-10-140-54-65

# ---------- 通信环境 ----------
export MASTER_ADDR=$(scontrol show hostnames $SLURM_NODELIST | head -n1)
export MASTER_PORT=29500                  # 固定或随机均可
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
source activate 

# Wandb相关的环境变量
export WANDB__SERVICE_WAIT=600
export WANDB_API_KEY=
export wandb_mode=online

#================================================================================
# 启动并行训练任务
#================================================================================
echo "Launching torchrun..."

srun torchrun \
    --nnodes $SLURM_NNODES \
    --nproc_per_node 8 \
    --rdzv_backend c10d \
    --rdzv_id $SLURM_JOB_ID \
    --rdzv_endpoint $MASTER_ADDR:$MASTER_PORT \
    vla-scripts/finetune.py \
    --vla_path openvla/openvla-7b \
    --data_root_dir /mnt/petrelfs/wangbin1/tensorflow_datasets \
    --dataset_name franka_gong_dataset \
    --run_root_dir /mnt/petrelfs/wangbin1/openvla-oft/checkpoints/ckpt_franka_gong_dataset \
    --use_l1_regression True \
    --use_diffusion False \
    --use_film True \
    --num_images_in_input 2 \
    --use_proprio False \
    --batch_size 6 \
    --learning_rate 5e-5 \
    --num_steps_before_decay 20000 \
    --max_steps 150005 \
    --use_val_set False \
    --val_freq 10000 \
    --save_freq 10000 \
    --save_latest_checkpoint_only False \
    --image_aug True \
    --lora_rank 32 \
    --wandb_entity "2457537174-huazhong-university-of-science-and-technology" \
    --wandb_project "openvla-oft" \
    --run_id_note "2_franka_gong_dataset+LoRA_32+diffusion_False+FiLM+Franka+w/o_Proprio"

echo "Job finished with exit code $?"