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
n_samples=1500
num_views=4
view_type="nvs"

min_azimuth_delta=9
max_azimuth_delta=18

min_elevation_delta=5
max_elevation_delta=10

max_camera_movement=6.0 # camera movement constraint
n_frames=32
resolution=512x512
gpu_tile_size=512  # Recommend not to exceed the resolution size.

frame_rate=12
inner_radius=15
outer_radius=18

# Parallelization Parameters
n_procs=24
n_gpus_alloc=4
n_jobs_per_gpu=6
starting_gpu=0

############################################################
#                       PATH SETUP                         #
############################################################

save_dir="./output/${month}${date}${hour}${minute}_${num_views}_nvs_azim${min_azimuth_delta}${max_azimuth_delta}_elev${min_elevation_delta}${max_elevation_delta}_frames${n_frames}_res${resolution}_cammove${max_camera_movement}"    
echo "[INFO] Export to : $save_dir"

log_dir="./logs/${month}${date}${hour}${minute}_${num_views}_nvs_azim${min_azimuth_delta}${max_azimuth_delta}_elev${min_elevation_delta}${max_elevation_delta}_frames${n_frames}_res${resolution}_cammove${max_camera_movement}"
mkdir -p "$log_dir"

echo "[INFO] Logging to : $log_dir"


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
        --min_azimuth_delta $min_azimuth_delta \
        --max_azimuth_delta $max_azimuth_delta \
        --min_elevation_delta $min_elevation_delta \
        --max_elevation_delta $max_elevation_delta \
        --frame_end $n_frames \
        --frame_rate $frame_rate \
        --resolution $resolution \
        --inner_radius $inner_radius \
        --outer_radius $outer_radius \
        --max_camera_movement $max_camera_movement \
        --gpu_tile_size $gpu_tile_size \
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
    --root $save_dir/frames \
    --required $view \
    --threshold 0.05 \
    --reference-path $save_dir/frames/00001/view_0001 \
    # --safe_run

echo "Filtering complete."


# python filter_imcomplete_renderings.py \
#     --root /media/ssd3/jaeyeong/MV-Kubric/output/02241348_4_nvs_azim918_elev510_frames32_res512x512_cammove6.0/frames \
#     --required view_0001 view_0002 view_0003 view_0004\
#     --threshold 0.05 \
#     --safe_run \
#     --reference-path /media/ssd3/jaeyeong/MV-Kubric/output/02241348_4_nvs_azim918_elev510_frames32_res512x512_cammove6.0/frames/00001/view_0001
