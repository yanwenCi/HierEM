#$ -S /bin/bash
#$ -j y
#$ -N testem3
#$ -l tmem=16G
#$ -l gpu=true,gpu_type=rtx4090ti|titan|a6000|rtx4090|rtx8000|a100_80
#$ -l h_vmem=16G
#$ -l h_rt=1:00:00
#$ -wd /cluster/project7/longitude/HierEM
#$ -o /cluster/project7/longitude/HierEM/logs/$JOB_NAME.$JOB_ID.log

hostname
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi -L
nvidia-smi

GPU_ID=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits \
  | awk -F',' '{gsub(/ /,"",$0); print $1,$2,$3}' \
  | sort -k2,2n -k3,3n \
  | head -n1 | awk '{print $1}')

export CUDA_VISIBLE_DEVICES=$GPU_ID
echo "Selected GPU $GPU_ID"


source ~/miniconda3/etc/profile.d/conda.sh
conda activate ../env

export PYTHONUNBUFFERED=1

#python run_EM_seg_multiset.py --batch_size 8 --phase test --test_loso --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_loso2_ratio0.9/ --ckpt checkpoints/multiEM_loso2.pth/multiset_EM

#python run_EM_seg_multiset.py --batch_size 8 --phase test --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_loso2_ratio0.9/ --ckpt checkpoints/multiEM_loso2.pth/multiset_EM

CUDA_LAUNCH_BLOCKING=1 python run_EM_seg_multiset.py --batch_size 4 --phase test --test_loso --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_loso3_ratio0.9/ --ckpt checkpoints/multiEM_loso3_2_iter.pth

#python run_EM_seg_multiset.py --batch_size 8 --phase test --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_loso3_ratio0.9/ --ckpt checkpoints/multiEM_loso3.pth/multiset_EM

#python run_EM_seg_multiset.py --batch_size 4 --phase test --test_loso --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_loso1_ratio0.9/ --ckpt checkpoints/multiEM_loso1_5_iter.pth

#python run_EM_seg_multiset.py --batch_size 12 --phase test --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_loso1_ratio0.9/ --ckpt checkpoints/multiEM_loso1_2_iter.pth
