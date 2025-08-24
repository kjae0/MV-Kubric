############################################################
#                       PATH SETUP                         #
############################################################
data_dir=/media/ssd4/jaeyeong/kubric/challenges/kubric_output_0805_a1030_e1030_f24_res256/frames
out_dir=/media/ssd4/jaeyeong/kubric/challenges/kubric_output_0805_a1030_e1030_f24_res256/tracks

############################################################
#                   PARAMETER SETTINGS                     #
############################################################
n_procs=64
mode="exhaustive"  # "eXhaustive" or "single"

############################################################
#                           RUN!                           #
############################################################
# sudo chown -R cvlab06:cvlab06 $data_dir
python point_projector.py     \
    --img_dir ${data_dir}     \
    --track_dir ${out_dir}    \
    --occlusion_threshold 2       \
    --target_views view_0002 view_0003 view_0004 view_0005 view_0006 view_0007 view_0008 \
    --n_procs ${n_procs} \
    --mode 
    