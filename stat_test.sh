#$ -S /bin/bash
#$ -j y
#$ -N ttest
#$ -l tmem=32G
#$ -l gpu=1,gpu_type=!(gtx1080|gtx1080ti|rtx2080ti|titanxp|titanx)
#$ -l h_vmem=32G
#$ -l h_rt=50:00:00
#$ -wd /cluster/project7/longitude/HierEM
#$ -o /cluster/project7/longitude/HierEM/logs/$JOB_NAME.$JOB_ID.log

conda activate ../env

python statistical_test.py --cnn checkpoints/CNN_loso2_loso_per_case_results.csv --em checkpoints/CNN_loso2_test_per_case_results.csv
