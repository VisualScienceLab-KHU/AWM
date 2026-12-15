#!/usr/bin/bash

#SBATCH -J Test
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH -p batch_ugrad
#SBATCH -w aurora-g1
#SBATCH -t 1-0
#SBATCH -o logs/slurm-%A.out

pwd
which python
#python Test_PTModels.py --model_name ACL_ViT16 --exp_name aclifa_2gpu --vggss_path /data/datasets/ACL_Datasets/VGGSound/ --flickr_path /data/datasets/ACL_Datasets/Flikcr/ --avs_path /data/datasets/ACL_Datasets/AVS1/ --save_path /data/fovert/repos/repos/ACL-SSL/save_folder3/ --epochs 20
#python Test_PTModels.py --model_name ACL_ViT16 --exp_name aclifa_2gpu --is3_path /data3/local_datasets/ACL_Datasets/IS3dataset/ --vpo_path /data3/local_datasets/ACL_Datasets/VPO/ --vggss_path /data3/local_datasets/ACL_Datasets/VGGSound/ --flickr_path /data3/local_datasets/ACL_Datasets/Flikcr/ --avs_path /data3/local_datasets/ACL_Datasets/AVS1/ --save_path /ceph_data/fovert/wg_repos/ACL_SSL/save_folder/ --epochs 99

DATA_ROOT="/data3/local_datasets/ACL_Datasets"
SAVE_PATH="./save_folder"
MODEL_NAME="ACL_ViT16"
EXP_NAME="aclifa_2gpu"
EPOCHS="14"

python Test_PTModels.py \
    --model_name "$MODEL_NAME" \
    --exp_name "$EXP_NAME" \
    --epochs "$EPOCHS" \
    --vggss_path "$DATA_ROOT/VGGSound" \
    --flickr_path "$DATA_ROOT/Flikcr" \
    --avs_path "$DATA_ROOT/AVS1" \
    --save_path "$SAVE_PATH"
