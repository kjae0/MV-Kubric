############################################################
#                       PATH SETUP                         #
############################################################
data_dir=/media/ssd3/jaeyeong/MV-Kubric/output/09061332_4views_azim_fps_azimperturb10.0_elev090_frames24_res256_cammove6.0/frames
out_dir=/media/ssd3/jaeyeong/MV-Kubric/output/09061332_4views_azim_fps_azimperturb10.0_elev090_frames24_res256_cammove6.0/tracks

############################################################
#                   PARAMETER SETTINGS                     #
############################################################
grid_size=72
track_to_sample=4096
n_procs=96
# ref_views="[view_0001, view_0002, view_0003, view_0004, view_0005, view_0006, view_0007, view_0008]"
# Since each views are chained in consecutive manner, sampling with less redundant views is recommended.
ref_views="view_0001 view_0002 view_0003 view_0004" 
# ref_views="view_0001 view_0003 view_0005 view_0007"

# sudo chown -R cvlab06:cvlab06 $data_dir

############################################################
#                           RUN!                           #
############################################################
python point_extractor.py \
 --data_dir $data_dir \
 --out_dir $out_dir \
 --grid_size $grid_size \
 --track_to_sample $track_to_sample \
 --n_procs $n_procs \
 --target_views $ref_views \
 --camera \
 --bkgd_flag \
#  --add_video
