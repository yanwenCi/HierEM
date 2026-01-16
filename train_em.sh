#$ -S /bin/bash
#$ -j y
#$ -N em1
#$ -l tmem=32G
#$ -l gpu=1,gpu_type=!(rtx3090|rtx4090|p100|v100|rtx6000|l40s)
#$ -l h_vmem=32G
#$ -l h_rt=50:00:00
#$ -wd /cluster/project7/longitude/HierEM
#$ -o /cluster/project7/longitude/HierEM/logs/$JOB_NAME.$JOB_ID.log

hostname
nvidia-smi
echo "Selected GPU $GPU_ID"

source ~/miniconda3/etc/profile.d/conda.sh
conda activate ../env

export PYTHONUNBUFFERED=1

#python run_EM_seg_multiset.py  --batch_size 8 --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_mixed_0123_ratio0.8/ --phase train --name multiEM_mixedlr3 --lr 0.001
python run_EM_seg_multiset.py  --batch_size 8 --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_loso1_ratio0.9/ --phase train --name multiEM_loso1_seed_42 --lr 1e-2 --seed 42
