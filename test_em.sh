#$ -S /bin/bash
#$ -j y
#$ -N emtest
#$ -l tmem=32G
#$ -l gpu=1,gpu_type=!(gtx1080|gtx1080ti|rtx2080ti|titanxp|titanx)
#$ -l h_vmem=32G
#$ -l h_rt=5:00:00
#$ -wd /cluster/project7/longitude/HierEM
#$ -o /cluster/project7/longitude/HierEM/logs/$JOB_NAME.$JOB_ID.log

hostname
source ~/miniconda3/etc/profile.d/conda.sh
conda activate ../env

export PYTHONUNBUFFERED=1

python run_EM_seg_multiset.py --batch_size 12 --phase test --test_loso --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_loso2_ratio0.9/ --ckpt checkpoints/multiEM_loso2.pth/multiset_EM

#python run_EM_seg_multiset.py --batch_size 12 --phase test --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_loso2_ratio0.9/ --ckpt checkpoints/multiEM_loso2.pth/multiset_EM

#python run_EM_seg_multiset.py --batch_size 12 --phase test --test_loso --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_loso3_ratio0.9/ --ckpt checkpoints/multiEM_loso3.pth/multiset_EM

#python run_EM_seg_multiset.py --batch_size 12 --phase test --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_loso3_ratio0.9/ --ckpt checkpoints/multiEM_loso3.pth/multiset_EM

#python run_EM_seg_multiset.py --batch_size 12 --phase test --test_loso --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_loso1_ratio0.9/ --ckpt checkpoints/multiEM_loso1_2_iter.pth

#python run_EM_seg_multiset.py --batch_size 12 --phase test --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_loso1_ratio0.9/ --ckpt checkpoints/multiEM_loso1_2_iter.pth
