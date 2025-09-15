############################################################
#                       PATH SETUP                         #
############################################################
data_dir=/media/ssd3/jaeyeong/MV-Kubric/output/09071436_4views_azim_fps_azimperturb10.0_elev090_frames24_res256_cammove12.0/frames
track_dir=/media/ssd3/jaeyeong/MV-Kubric/output/09071436_4views_azim_fps_azimperturb10.0_elev090_frames24_res256_cammove12.0/tracks
out_dir=/media/ssd3/jaeyeong/MV-Kubric/output/09071436_4views_azim_fps_azimperturb10.0_elev090_frames24_res256_cammove12.0/tracks_proj


############################################################
#                   PARAMETER SETTINGS                     #
############################################################
n_procs=96
reference_views="view_0001 view_0002 view_0003 view_0004"
target_views="view_0001 view_0002 view_0003 view_0004"
# reference_views="view_0001 view_0003 view_0005 view_0007"
# target_views="view_0001 view_0002 view_0003 view_0004 view_0005 view_0006 view_0007 view_0008"

############################################################
#                           RUN!                           #
############################################################
# sudo chown -R cvlab06:cvlab06 $data_dir
python point_projector.py     \
    --img_dir ${data_dir}     \
    --track_dir ${track_dir}    \
    --save_dir ${out_dir}      \
    --occlusion_threshold 0.05       \
    --reference_views $reference_views \
    --target_views $target_views \
    --n_procs ${n_procs} \
    # --add_video
    