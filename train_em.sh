#$ -S /bin/bash
#$ -j y
#$ -N em3
#$ -l tmem=32G
#$ -l gpu=1,gpu_type=!(rtx3090|rtx4090|p100|v100|rtx6000)
#$ -l h_vmem=32G
#$ -l h_rt=50:00:00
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

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ../env

export PYTHONUNBUFFERED=1

#python run_EM_seg_multiset.py  --batch_size 12 --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_mixed_0123_ratio0.8/ --phase train --name multiEM_mixed
python run_EM_seg_multiset.py  --batch_size 8 --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_loso3_ratio0.9/ --phase train --name multiEM_loso3
