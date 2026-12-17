#!/bin/bash
# Sets up and submits the HySI-SAT experiments on the short 20 Hz wavelet datasets, one run folder each.
# Run it on DelftBlue from the folder that holds the uploaded Data/ files:
#   cd /scratch/$USER/runs && bash ~/ThesisSARXSAT/delftblue_experiments.sh
# Every run uses delftblue_job_wpow.sh. A run folder that already exists is skipped, so nothing is overwritten.
# The reference run is wpow_cal60s: comb3x2_g3_nrem_wpow_cal60s, NY=1, DW=150, DELTA=2.0 (4 modes).

JOB=~/ThesisSARXSAT/delftblue_job_wpow.sh

submit() {  # submit <run folder> <dataset name> <settings for the job script> [extra sbatch options]
    if [ -d "$1" ]; then
        echo "$1 exists, skipped"
        return
    fi
    mkdir -p "$1/Data"
    cp "Data/$2_output.txt" "Data/$2_input_dummy.txt" "$1/Data/"
    (cd "$1" && sbatch $4 --job-name="$1" --export="ALL,NAME=$2,$3" "$JOB")
}

# 1. Higher ARX order on one mode: mode 3 of the reference run (13.5-37.7 s, 487 samples)
submit exp_mode3_ny2 wpow_cal60s_mode3 NY=2,DW=150,DELTA=2.0
submit exp_mode3_ny3 wpow_cal60s_mode3 NY=3,DW=150,DELTA=2.0

# 2. Other dwell times on the 60 s dataset (100 = 5 s, 200 = 10 s, 300 = 15 s at 20 Hz)
submit exp_cal60s_dw100 comb3x2_g3_nrem_wpow_cal60s NY=1,DW=100,DELTA=2.0
submit exp_cal60s_dw200 comb3x2_g3_nrem_wpow_cal60s NY=1,DW=200,DELTA=2.0
submit exp_cal60s_dw300 comb3x2_g3_nrem_wpow_cal60s NY=1,DW=300,DELTA=2.0

# 3. Reproducibility: the same 60 s window shifted 10 s later (50 s overlap with the reference run)
submit exp_shift10s wpow_shift10s NY=1,DW=150,DELTA=2.0

# 4. NREM -> WAKE -> NREM transitions, 500-560 s of the recording
submit exp_trans_500_560 trans_500_560_wpow NY=1,DW=150,DELTA=2.0

# 5. Higher ARX order on two modes: modes 1 and 2 of the reference run (37.75-59.9 s, 447 samples, switch at
#    48.45 s). NY=1 is the control: it should find the same switch. Does NY=2 or 3 fit both with one model?
submit exp_modes12_ny1 wpow_cal60s_modes12 NY=1,DW=150,DELTA=2.0
submit exp_modes12_ny2 wpow_cal60s_modes12 NY=2,DW=150,DELTA=2.0
submit exp_modes12_ny3 wpow_cal60s_modes12 NY=3,DW=150,DELTA=2.0

# 6. WAKE -> NREM -> WAKE -> NREM, 405-495 s of the recording (switches expected near 414, 452 and 466 s).
#    1,800 samples (90 s), chosen to stay within the 24 h time limit.
submit exp_trans_405_495 trans_405_495_wpow NY=1,DW=150,DELTA=2.0
