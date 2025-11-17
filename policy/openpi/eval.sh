#!/bin/bash
## ckpt_path like: policy/pi0/checkpoints/pi0_base_aloha_robotwin_full/demo_clean/30000
# bash eval.sh ${task_name} ${task_config} ${train_config_name} ${model_name} ${seed} ${gpu_id}
# bash eval.sh beat_block_hammer demo_clean pi0_base_aloha_robotwin_full demo_clean 0 0

# policy/openpi/checkpoints/beat_block_hammer/results/beat_block_hammer/20000
# bash eval.sh beat_block_hammer demo_clean beat_block_hammer results 0 0

# bash eval.sh beat_block_hammer demo_clean beat_block_hammer demo_clean 0 0
# bash eval.sh adjust_bottle demo_clean adjust_bottle demo_clean 0 0



# This command trains the policy using the `demo_clean` setting ($model_name)
# and evaluates it using the same `demo_clean` setting ($task_config).

# To evaluate a policy trained on the `demo_clean` setting and tested on the `demo_randomized` setting, run:
# bash eval.sh beat_block_hammer demo_randomized pi0_base_aloha_robotwin_full demo_clean 0 0

# bash eval.sh click_alarmclock demo_clean click_alarmclock demo_clean 0 0
# bash eval.sh click_bell demo_clean click_bell demo_clean 0 0
# bash eval.sh move_can_pot demo_clean move_can_pot demo_clean 0 0
# bash eval.sh pick_diverse_bottles demo_clean pick_diverse_bottles demo_clean 0 0
# bash eval.sh place_can_basket demo_clean place_can_basket demo_clean 0 0
# bash eval.sh place_a2b_left demo_clean place_a2b_left demo_clean 0 0
# bash eval.sh place_a2b_right demo_clean place_a2b_right demo_clean 0 0


export XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 # ensure GPU < 24G

policy_name=pi0
task_name=${1}
task_config=${2}
train_config_name=${3}
model_name=${4}
seed=${5}
gpu_id=${6}

export CUDA_VISIBLE_DEVICES=${gpu_id}
echo -e "\033[33mgpu id (to use): ${gpu_id}\033[0m"

# source .venv/bin/activate
# conda activate openpi
cd ../.. # move to root

PYTHONWARNINGS=ignore::UserWarning \
python script/eval_policy.py --config policy/$policy_name/deploy_policy.yml \
    --overrides \
    --task_name ${task_name} \
    --task_config ${task_config} \
    --train_config_name ${train_config_name} \
    --model_name ${model_name} \
    --ckpt_setting ${model_name} \
    --seed ${seed} \
    --policy_name ${policy_name} 
