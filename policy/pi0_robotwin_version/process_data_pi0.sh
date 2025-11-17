task_name=${1}
setting=${2}
expert_data_num=${3}

python scripts/process_data.py $task_name $setting $expert_data_num

# ├──${task_name}-${task_config}-${expert_data_num}
# bash process_data_pi0.sh ${task_name} $robot_name+rand/clean_xxx ${expert_data_num}
# bash process_data_pi0.sh adjust_bottle aloha-agilex_clean_50 50
# bash process_data_pi0.sh beat_block_hammer aloha-agilex_clean_50 50
# bash process_data_pi0.sh click_bell aloha-agilex_clean_50 50
# bash process_data_pi0.sh move_can_pot aloha-agilex_clean_50 50

# click_alarmclock
# click_bell
# move_can_pot
# pick_diverse_bottles
# place_can_basket
# place_a2b_left
# place_a2b_right
#
# bash process_data_pi0.sh pick_diverse_bottles aloha-agilex_clean_50 50
# bash process_data_pi0.sh click_bell aloha-agilex_clean_50 50
# bash process_data_pi0.sh move_can_pot aloha-agilex_clean_50 50
# bash process_data_pi0.sh pick_diverse_bottles aloha-agilex_clean_50 50
# bash process_data_pi0.sh place_can_basket aloha-agilex_clean_50 50
# bash process_data_pi0.sh place_a2b_left aloha-agilex_clean_50 50
# bash process_data_pi0.sh place_a2b_right aloha-agilex_clean_50 50
