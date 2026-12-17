#!/bin/bash
# DelftBlue job for the NREM bout of the grouped hippocampal LFP at the full 1 kHz (hpc_g3_nrem, made with
# lfp_groups.py --zscore from the 550-850 s bout found by sleep_score.py), to look for NREM sub-states.
# Submit it from a run folder in /scratch that contains Data/<NAME>_output.txt and Data/<NAME>_input_dummy.txt.
# DW is in samples, so 500 = 0.5 s at 1 kHz. Calibrate on a 10 s slice first, then the full bout:
#   sbatch --export=ALL,NAME=hpc_g3_nrem_cal10k --time=04:00:00 ~/ThesisSARXSAT/delftblue_job_nrem.sh
#   sbatch --export=ALL,NAME=hpc_g3_nrem,DELTA=0.8 ~/ThesisSARXSAT/delftblue_job_nrem.sh

#SBATCH --job-name=hysisat_nrem
#SBATCH --partition=compute-p1
#SBATCH --account=education-me-msc-ro
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=3900MB

NAME=${NAME:-hpc_g3_nrem}
NY=${NY:-2}
DW=${DW:-500}
DELTA=${DELTA:-0.5}
BLOCKS=${BLOCKS:-1}

source ~/miniconda3/bin/activate hysisat
export PYTHONPATH=$HOME/ThesisSARXSAT

echo "NAME=$NAME NY=$NY DW=$DW DELTA=$DELTA BLOCKS=$BLOCKS" > settings.txt
srun python $HOME/ThesisSARXSAT/run_identify.py \
    --input Data/${NAME}_input_dummy.txt --output Data/${NAME}_output.txt \
    --nu 1 --ny $NY --dw $DW --delta $DELTA --blocks $BLOCKS > run.log 2>&1
