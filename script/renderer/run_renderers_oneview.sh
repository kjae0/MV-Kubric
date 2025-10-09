#!/usr/bin/env bash
set -euo pipefail

# Naming convention: mmddhhmm
# 저장 경로를 위한 현재 시간 정보입니다.
month=$(date +%m)
date=$(date +%d)
hour=$(date +%H)
minute=$(date +%M)

############################################################
#                   PARAMETER SETTINGS                     #
############################################################

# Rendering Parameters
# 아래 부분을 조정해주세요.
n_samples=3000              # total number of samples to render
num_views=1                 # DO NOT CHANGE for one view setting!!

max_camera_movement=0.0     # Speed of camera movement. Set to 0.0 for static camera. default=4. To ensure same effect on different radius, multiply by the factor of radius.
n_frames=24                 # number of frames per video
resolution=512              # rendering resolution.
gpu_tile_size=512           # Recommend not to exceed the resolution size. Higher gpu_tile_size -> faster rendering speed, but higher VRAM usage.

frame_rate=12               # frame rate of the output video
inner_radius=10             # The minimum distance between the camera and the scene center. default=8.0
outer_radius=12             # The maximum distance between the camera and the scene center. default=8.5


# Not required for one view setting
# single view에서는 아래 파라미터들이 필요하지 않습니다.
view_type="random"

min_azimuth_delta=10
max_azimuth_delta=30

min_elevation_delta=10
max_elevation_delta=30


# Parallelization Parameters
# 아래 부분을 조정해주세요.
# NOTE!!! The main bottleneck is "memory" (not VRAM). Adjust this parameter according to the rendering resolution.
n_procs=24                # number of parallel processes. About 24~48 is the maximum for 512 resolution.

# NOTE!!! For safe parallelization, n_procs should be equal to n_gpus_alloc * n_jobs_per_gpu
n_gpus_alloc=8            # number of GPUs allocated. Adjust this according to the available GPU memory.
n_jobs_per_gpu=3          # number of parallel processes per GPU. Adjust this according to the available GPU memory.
starting_gpu=0            # starting GPU id for rendering. Change this if you want to use specific GPUs.

# e.g., if you want to use GPU 2, 3, 4 for 24 processes, set n_procs=24, n_gpus_alloc=3, n_jobs_per_gpu=8, starting_gpu=2



############################################################
#                       PATH SETUP                         #
############################################################

save_dir="./output/${month}${date}${hour}${minute}_${num_views}_chaining_azim${min_azimuth_delta}${max_azimuth_delta}_elev${min_elevation_delta}${max_elevation_delta}_frames${n_frames}_res${resolution}_cammove${max_camera_movement}"    
echo "[INFO] Export to : $save_dir"

log_dir="./logs/${month}${date}${hour}${minute}_${num_views}_chaining_azim${min_azimuth_delta}${max_azimuth_delta}_elev${min_elevation_delta}${max_elevation_delta}_frames${n_frames}_res${resolution}_cammove${max_camera_movement}"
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
# 가끔 메모리 때문에 몇몇 scene이 비정상적으로 종료됩니다. 비정상으로 종료된 scene들은 삭제합니다.
# 주의 1: 권한 문제로 실행되지 않을 수 있습니다. sudo chmod -R 777 ./output 등으로 권한을 조정해주세요.
# 주의 2: threshold 이상의 비율로 비정상 scene이 나올 경우, 잘못된 실행으로 간주, 삭제를 실행하지 않습니다.
# 주의 3: 혹시 몰라 테스트를 해보려는 목적일 경우, --safe_run을 켜주세요.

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
#     --root /media/ssd3/jaeyeong/MV-Kubric/output/09300100_8_chaining_azim1030_elev1030_frames24_res512_cammove0.0/frames \
#     --required view_0001 view_0002 view_0003 view_0004 view_0005 view_0006 view_0007 view_0008\
#     --threshold 0.05 \
#     --safe_run \
#     --reference-path /media/ssd3/jaeyeong/MV-Kubric/output/09300100_8_chaining_azim1030_elev1030_frames24_res512_cammove0.0/frames/00001/view_0001
d