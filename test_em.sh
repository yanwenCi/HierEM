#$ -S /bin/bash
#$ -j y
#$ -N testemmix
#$ -l tmem=16G
#$ -l gpu=true,gpu_type=a6000|rtx4090|rtx8000|v100|a100_80|rtx4090|rtx3090
#$ -l h_vmem=16G
#$ -l h_rt=2:00:00
#$ -wd /cluster/project7/longitude/HierEM
#$ -o /cluster/project7/longitude/HierEM/logs/$JOB_NAME.$JOB_ID.log

hostname
nvidia-smi -L
nvidia-smi

echo "Selected GPU $GPU_ID"


source ~/miniconda3/etc/profile.d/conda.sh
conda activate ../env

export PYTHONUNBUFFERED=1

#python run_EM_seg_multiset.py --batch_size 4 --phase test --test_loso --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_loso2_ratio0.9/ --ckpt checkpoints/multiEM_loso2.pth/multiset_EM

python run_EM_seg_multiset.py --batch_size 4 --phase test --test_loso --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_loso0_ratio0.9/ --ckpt checkpoints/multiEM_loso0_3_iter.pth

#python run_EM_seg_multiset.py --batch_size 4 --phase test --test_loso  --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_loso2_ratio0.9/ --ckpt checkpoints/multiEM_loso2_3_iterbest.pth

#python run_EM_seg_multiset.py --batch_size 4 --phase test --test_loso --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_loso3_ratio0.9/ --ckpt checkpoints/multiEM_loso3_4_iter.pth

#python run_EM_seg_multiset.py --batch_size 4 --phase test --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_mixed_0123_ratio0.8/ --ckpt checkpoints/multiEM_mixedlr3_2_iter.pth

#python run_EM_seg_multiset.py --batch_size 4 --phase test --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_mixed_0123_ratio0.8/ --ckpt checkpoints/multiEM_mixedlr3_5.pth

#python run_EM_seg_multiset.py --batch_size 4 --phase test --test_loso --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_loso1_ratio0.9/ --ckpt checkpoints/multiEM_loso1_2_iter.pth

#python run_EM_seg_multiset.py --batch_size 12 --phase test --data_path ../Datasets/ProstateDatasets/data_split_files/multiset_loso1_ratio0.9/ --ckpt checkpoints/multiEM_loso1_2_iter.pth
