data_dir=${1}
repo_id=${2}
python examples/aloha_real/convert_aloha_data_to_lerobot_robotwin.py --raw_dir $data_dir --repo_id $repo_id


# bash generate.sh ./training_data/demo_clean/ demo_clean_repo
# bash generate.sh /mnt/phwfile/efm_t/xuxiaoxu/processed_data/beat_block_hammer-aloha-agilex_clean_50-50 /mnt/phwfile/efm_t/xuxiaoxu/lerobot_robotwin/beat_block_hammer-aloha-agilex_clean_50-50
# bash generate.sh /mnt/phwfile/efm_t/xuxiaoxu/processed_data/adjust_bottle-aloha-agilex_clean_50-50 /mnt/phwfile/efm_t/xuxiaoxu/lerobot_robotwin/adjust_bottle-aloha-agilex_clean_50-50
# bash generate.sh /mnt/phwfile/efm_t/xuxiaoxu/processed_data/click_bell-aloha-agilex_clean_50-50 /mnt/phwfile/efm_t/xuxiaoxu/lerobot_robotwin/click_bell-aloha-agilex_clean_50-50
# bash generate.sh /mnt/phwfile/efm_t/xuxiaoxu/processed_data/move_can_pot-aloha-agilex_clean_50-50 /mnt/phwfile/efm_t/xuxiaoxu/lerobot_robotwin/move_can_pot-aloha-agilex_clean_50-50

# pick_diverse_bottles
# bash generate.sh /mnt/phwfile/efm_t/xuxiaoxu/processed_data/pick_diverse_bottles-aloha-agilex_clean_50-50 /mnt/phwfile/efm_t/xuxiaoxu/lerobot_robotwin/pick_diverse_bottles-aloha-agilex_clean_50-50

# click_alarmclock
# click_bell
# move_can_pot
# pick_diverse_bottles
# place_can_basket
# place_a2b_left
# place_a2b_right

# bash generate.sh /mnt/phwfile/efm_t/xuxiaoxu/processed_data/click_alarmclock-aloha-agilex_clean_50-50 /mnt/phwfile/efm_t/xuxiaoxu/lerobot_robotwin/click_alarmclock-aloha-agilex_clean_50-50
# bash generate.sh /mnt/phwfile/efm_t/xuxiaoxu/processed_data/click_bell-aloha-agilex_clean_50-50 /mnt/phwfile/efm_t/xuxiaoxu/lerobot_robotwin/click_bell-aloha-agilex_clean_50-50
# bash generate.sh /mnt/phwfile/efm_t/xuxiaoxu/processed_data/move_can_pot-aloha-agilex_clean_50-50 /mnt/phwfile/efm_t/xuxiaoxu/lerobot_robotwin/move_can_pot-aloha-agilex_clean_50-50
# bash generate.sh /mnt/phwfile/efm_t/xuxiaoxu/processed_data/pick_diverse_bottles-aloha-agilex_clean_50-50 /mnt/phwfile/efm_t/xuxiaoxu/lerobot_robotwin/pick_diverse_bottles-aloha-agilex_clean_50-50
# bash generate.sh /mnt/phwfile/efm_t/xuxiaoxu/processed_data/place_can_basket-aloha-agilex_clean_50-50 /mnt/phwfile/efm_t/xuxiaoxu/lerobot_robotwin/place_can_basket-aloha-agilex_clean_50-50
# bash generate.sh /mnt/phwfile/efm_t/xuxiaoxu/processed_data/place_a2b_left-aloha-agilex_clean_50-50 /mnt/phwfile/efm_t/xuxiaoxu/lerobot_robotwin/place_a2b_left-aloha-agilex_clean_50-50
# bash generate.sh /mnt/phwfile/efm_t/xuxiaoxu/processed_data/place_a2b_right-aloha-agilex_clean_50-50 /mnt/phwfile/efm_t/xuxiaoxu/lerobot_robotwin/place_a2b_right-aloha-agilex_clean_50-50
# bash generate.sh /mnt/phwfile/efm_t/xuxiaoxu/processed_data/pick_diverse_bottles-aloha-agilex_clean_50-50 /mnt/phwfile/efm_t/xuxiaoxu/lerobot_robotwin/pick_diverse_bottles-aloha-agilex_clean_50-50


# srun -p efm_p --gres=gpu:1  python scripts/compute_norm_stats.py --config-name click_alarmclock
# srun -p efm_p --gres=gpu:1  python scripts/compute_norm_stats.py --config-name click_bell
# srun -p efm_p --gres=gpu:1  python scripts/compute_norm_stats.py --config-name move_can_pot
# srun -p efm_p --gres=gpu:1  python scripts/compute_norm_stats.py --config-name pick_diverse_bottles
# srun -p efm_p --gres=gpu:1  python scripts/compute_norm_stats.py --config-name place_can_basket
# srun -p efm_p --gres=gpu:1  python scripts/compute_norm_stats.py --config-name place_a2b_left
# srun -p efm_p --gres=gpu:1  python scripts/compute_norm_stats.py --config-name place_a2b_right