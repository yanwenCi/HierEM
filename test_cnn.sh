#$ -S /bin/bash
#$ -j y
#$ -N cnntest
#$ -l tmem=8G
#$ -l gpu=true,gpu_type=(rtx4070ti|titan|a6000|rtx4090|rtx8000|a100_80)
#$ -l h_rt=1:00:00
#$ -wd /cluster/project7/longitude/HierEM
#$ -o /cluster/project7/longitude/HierEM/logs/$JOB_NAME.$JOB_ID.log

hostname
nvidia-smi
GPU_ID=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits \
  | awk -F',' '{gsub(/ /,"",$0); print $1,$2,$3}' \
  | sort -k2,2n -k3,3n \
  | head -n1 | awk '{print $1}')

export CUDA_VISIBLE_DEVICES=$GPU_ID
echo "Selected GPU $GPU_ID"

source /share/apps/source_files/cuda/cuda-11.8.source
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ../env


python run_CNN_seg.py --batch_size 4 --phase test --test_loso --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_loso2_ratio0.9/ --ckpt checkpoints/CNN_loso2.pth

#python run_CNN_seg.py --batch_size 12 --phase test --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_loso2_ratio0.9/ --ckpt checkpoints/CNN_loso2.pth

python run_CNN_seg.py --batch_size 4 --phase test --test_loso --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_loso3_ratio0.9/ --ckpt checkpoints/CNN_loso3.pth

#python run_CNN_seg.py --batch_size 12 --phase test --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_loso3_ratio0.9/ --ckpt checkpoints/CNN_loso3.pth

python run_CNN_seg.py --batch_size 4 --phase test --test_loso --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_loso1_ratio0.9/ --ckpt checkpoints/CNN_loso1.pth

#python run_CNN_seg.py --batch_size 12 --phase test --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_loso1_ratio0.9/ --ckpt checkpoints/CNN_loso1.pth
