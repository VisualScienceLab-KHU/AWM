#!/usr/bin/bash

#SBATCH -J Revision
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH -p batch_grad
#SBATCH -w ariel-v4
#SBATCH -t 3-0
#SBATCH -o logs/slurm-%A.out

pwd
which python
export CUDA_VISIBLE_DEVICES="0,1"
export OMP_NUM_THREADS="4"

# torchrun --nnodes=1 --nproc_per_node=2 --master_port=12518 Train_ACL.py --model_name ACL_ViT16 --exp_name aclifa_2gpu --train_config Exp_ACL_v1 --vggss_path /data2/local_datasets/ACL_Datas/ACL_Datasets/VGGSound/ --flickr_path /data2/local_datasets/ACL_Datas/ACL_Datasets/Flikcr/ --avs_path /data2/local_datasets/ACL_Datas/ACL_Datasets/AVS1/ --save_path /data/fovert/repos/repos/ACL-SSL/fli144/
torchrun --nnodes=1 --nproc_per_node=2 --master_port=12528 Train_ACL.py --model_name ACL_ViT16 --exp_name aclifa_2gpu --train_config Exp_ACL_v1 --vggss_path /data3/local_datasets/ACL_Datasets/VGGSound/ --flickr_path /data3/local_datasets/ACL_Datasets/Flikcr/ --avs_path /data3/local_datasets/ACL_Datasets/AVS1/ --save_path /ceph_data/fovert/wg_repos/ACL_SSL/save_folder
exit 0
