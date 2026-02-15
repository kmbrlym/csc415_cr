@echo off
REM Run RAD training on Windows
REM Activate conda environment to ensure CUDA is available
call conda activate rad

set CUDA_VISIBLE_DEVICES=0
python train.py ^
    --domain_name finger ^
    --task_name spin ^
    --encoder_type pixel --work_dir ./tmp/finger-translate ^
    --action_repeat 2 --num_eval_episodes 10 ^
    --pre_transform_image_size 100 --image_size 108 ^
    --agent rad_sac --frame_stack 3 --data_augs translate ^
    --batch_size 512 --replay_buffer_capacity 100000 --init_steps 1000 ^
    --hidden_dim 1024 --num_layers 4 --num_filters 32 --latent_dim 50 ^
    --critic_lr 1e-3 --actor_lr 1e-3 --encoder_lr 1e-3 --alpha_lr 1e-4 ^
    --critic_beta 0.9 --actor_beta 0.9 --alpha_beta 0.5 ^
    --critic_tau 0.01 --encoder_tau 0.05 --critic_target_update_freq 2 ^
    --discount 0.99 --init_temperature 0.1 ^
    --seed 23 --eval_freq 10000 --num_train_steps 100000 --save_video

REM pause removed - training will run continuously

