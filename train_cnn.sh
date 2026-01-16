#$ -S /bin/bash
#$ -j y
#$ -N cnnmix
#$ -l tmem=32G
#$ -l gpu=true
#$ -l gpu_type=!(v100|gtx1080|gtx1080ti|rtx2080ti|titanxp|titanx|l40s)
#$ -l h_rt=50:00:00
#$ -wd /cluster/project7/longitude/HierEM
#$ -o /cluster/project7/longitude/HierEM/logs/$JOB_NAME.$JOB_ID.log

hostname
nvidia-smi

echo "Selected GPU $GPU_ID"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ../env

export PYTHONUNBUFFERED=1

#python run_CNN_seg.py --batch_size 8 --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_loso2_ratio0.9/ --phase train --ckpt checkpoints/CNN_loso2_seed42.pth --epochs 40 --lr 0.01

python run_CNN_seg.py --batch_size 8 --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_mixed_0123_ratio0.8/ --phase train --ckpt checkpoints/CNN_mixed_seed42.pth --epochs 40 --lr 0.001 --seed 42
