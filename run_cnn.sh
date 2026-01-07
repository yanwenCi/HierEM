#$ -S /bin/bash
#$ -j y
#$ -N cnn3
#$ -l tmem=32G
#$ -l gpu=1,gpu_type=!(gtx1080|gtx1080ti|rtx2080ti|titanxp|titanx)
#$ -l h_vmem=32G
#$ -l h_rt=50:00:00
#$ -wd /cluster/project7/longitude/HierEM
#$ -o /cluster/project7/longitude/HierEM/logs/$JOB_NAME.$JOB_ID.log

hostname
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ../env

export PYTHONUNBUFFERED=1

python run_CNN_seg.py --batch_size 12 --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_loso3_ratio0.9/ --phase train --ckpt checkpoints/CNN_loso3.pth
