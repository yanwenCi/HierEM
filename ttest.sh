#$ -S /bin/bash
#$ -j y
#$ -N ttest
#$ -l tmem=8G
#$ -l gpu=true,gpu_type=(rtx4070ti|titan|a6000|rtx4090|rtx8000|a100_80)
#$ -l h_rt=1:00:00
#$ -wd /cluster/project7/longitude/HierEM
#$ -o /cluster/project7/longitude/HierEM/logs/$JOB_NAME.$JOB_ID.log

hostname
nvidia-smi

echo "Selected GPU $GPU_ID"

source /share/apps/source_files/cuda/cuda-11.8.source
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ../env

 python statistical_test.py --cnn checkpoints/BS_loso2_loso_per_case_results.csv --em checkpoints/BS_loso1_loso_per_case_results.csv
