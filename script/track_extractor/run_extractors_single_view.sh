############################################################
#                       PATH SETUP                         #
############################################################
# 경로 설정해주세요
data_dir=<output_path>/frames
out_dir=<output_path>/tracks

############################################################
#                   PARAMETER SETTINGS                     #
############################################################
grid_size=72
track_to_sample=4096
n_procs=96               # number of parallel processes. Adjust this according to the available CPU resources. Experically, 1.5 * number of CPU cores show best performance.

# DO NOT CHANGE for single view setting!!
ref_views="view_0001" 

############################################################
#                           RUN!                           #
############################################################
# 주의: 권한 문제로 실행되지 않을 수 있습니다. sudo chmod -R 777 ./output 등으로 권한을 조정해주세요.
python point_extractor.py \
 --data_dir $data_dir \
 --out_dir $out_dir \
 --grid_size $grid_size \
 --track_to_sample $track_to_sample \
 --n_procs $n_procs \
 --target_views $ref_views \
 --camera \
 --bkgd_flag \
#  --add_video          # RGB 영상도 함께 저장하려는 경우 활성화
