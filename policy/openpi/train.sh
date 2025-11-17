# torchrun --standalone --nnodes=1 --nproc_per_node=8 scripts/train_pytorch.py test --exp_name test


# click_alarmclock
# click_bell
# move_can_pot
# pick_diverse_bottles
# place_can_basket
# place_a2b_left
# place_a2b_right tmux new -s  conda activate openpi srun -p efm_p --gres=gpu:8 sh train.sh


# bash finetune.sh pi0_base_aloha_robotwin_full demo_clean
# torchrun --standalone --nnodes=1 --nproc_per_node=8 scripts/train_pytorch.py adjust_bottle_aloha --exp_name demo_clean --save_interval 5000 
torchrun --standalone --nnodes=1 --nproc_per_node=8 scripts/train_pytorch.py temp_adjust_bottle --exp_name demo_clean --save_interval 5000
# torchrun --standalone --nnodes=1 --nproc_per_node=8 scripts/train_pytorch.py beat_block_hammer --exp_name demo_clean --save_interval 5000
# torchrun --standalone --nnodes=1 --nproc_per_node=8 scripts/train_pytorch.py temp_beat_block_hammer --exp_name demo_clean --save_interval 5000

# torchrun --standalone --nnodes=1 --nproc_per_node=8 scripts/train_pytorch.py click_alarmclock --exp_name demo_clean --save_interval 5000 
# torchrun --standalone --nnodes=1 --nproc_per_node=8 scripts/train_pytorch.py click_bell --exp_name demo_clean --save_interval 5000 
# torchrun --standalone --nnodes=1 --nproc_per_node=8 scripts/train_pytorch.py move_can_pot --exp_name demo_clean --save_interval 5000 
# torchrun --standalone --nnodes=1 --nproc_per_node=8 scripts/train_pytorch.py pick_diverse_bottles --exp_name demo_clean --save_interval 5000 
# torchrun --standalone --nnodes=1 --nproc_per_node=8 scripts/train_pytorch.py place_can_basket --exp_name demo_clean --save_interval 5000 
# torchrun --standalone --nnodes=1 --nproc_per_node=8 scripts/train_pytorch.py place_a2b_left --exp_name demo_clean --save_interval 5000 
# torchrun --standalone --nnodes=1 --nproc_per_node=8 scripts/train_pytorch.py temp_place_a2b_right --exp_name demo_clean --save_interval 5000 