#!/usr/bin/env bash
set -euo pipefail

# Naming convention: mmddhhmm
month=$(date +%m)
date=$(date +%d)
hour=$(date +%H)
minute=$(date +%M)

############################################################
#                   PARAMETER SETTINGS                     #
############################################################

# Rendering Parameters
n_samples=10
num_views=2
view_type="random"

min_azimuth=10
max_azimuth=30

min_elevation=10
max_elevation=30

max_camera_movement=6.0 
n_frames=24
resolution=256
frame_rate=12
inner_radius=10
outer_radius=12

# Parallelization Parameters
n_procs=10
n_gpus_alloc=3
n_jobs_per_gpu=5
starting_gpu=1

############################################################
#                       PATH SETUP                         #
############################################################

save_dir="./output/${month}${date}${hour}${minute}_azim${min_azimuth}${max_azimuth}_elev${min_elevation}${max_elevation}_frames${n_frames}_res${resolution}_cammove${max_camera_movement}"
echo "[INFO] Export to : $save_dir"

log_dir="./logs/${month}${date}${hour}${minute}_azim${min_azimuth}${max_azimuth}_elev${min_elevation}${max_elevation}_frames${n_frames}_res${resolution}_cammove${max_camera_movement}"
mkdir -p "$log_dir"    

echo "[INFO] Loggign to : $log_dir"


############################################################
#                           RUN!                           #
############################################################
for i in $(seq 1 "$n_samples"); do
    gpu_id=$(( ((i-1)/$n_jobs_per_gpu) % $n_gpus_alloc + $starting_gpu ))

    echo "Processing sample $i / $n_samples... on GPU $gpu_id"

    CUDA_VISIBLE_DEVICES=$gpu_id \
    python renderer.py \
        --output_dir $save_dir/frames/$(printf "%05d" $i) \
        --num_views $num_views \
        --view_type $view_type \
        --min_aximuth $min_azimuth \
        --max_aximuth $max_azimuth \
        --min_elevation $min_elevation \
        --max_elevation $max_elevation \
        --frame_end $n_frames \
        --frame_rate $frame_rate \
        --resolution $resolution \
        --inner_radius $inner_radius \
        --outer_radius $outer_radius \
        --max_camera_movement $max_camera_movement \
        >  "$log_dir/${i}_log.out" \
        2>&1 &     

    if (( i % n_procs == 0 )); then
        wait
    fi
done

wait
echo "All samples processed."

# !!!!! EXTREMELY DANGEROUS CODE !!!!!
# Delete incomplete rendering results

view=()
for ((v=1; v<=num_views; v++)); do
    view+=("view_$(printf "%04d" $v)")
done

echo "Required views: ${view[*]}"
python filter_imcomplete_renderings.py \
    --root /media/ssd3/jaeyeong/MV-Kubric/output/09131144_4views_all_random_frames24_res512_cammove10.0/frames \
    --required view_0001 view_0002 view_0003 view_0004 \
    --threshold 0.05 \
    --safe_run \
    --reference-path /media/ssd3/jaeyeong/MV-Kubric/output/09101833_4views_all_random_frames24_res512_cammove10.0/frames/00001/view_0001


# d1="/media/ssd3/jaeyeong/MV-Kubric/output/09061332_4views_azim_fps_azimperturb10.0_elev090_frames24_res256_cammove6.0/frames"; d2="/media/ssd3/jaeyeong/MV-Kubric/output/09061332_4views_azim_fps_azimperturb10.0_elev090_frames24_res256_cammove6.0/stacked_tracks"
# diff -u \
#   <(find "$d1" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort) \
#   <(find "$d2" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort)

echo "Filtering complete."

