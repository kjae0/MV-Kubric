############################################################
#                       PATH SETUP                         #
############################################################
data_dir=/media/ssd4/jaeyeong/kubric/challenges/kubric_output_0803_a1030_e1030_f24_res256/frames
out_dir=/media/ssd4/jaeyeong/kubric/challenges/kubric_output_0803_a1030_e1030_f24_res256/tracks

############################################################
#                   PARAMETER SETTINGS                     #
############################################################
grid_size=72
track_to_sample=4096
n_procs=64
# ref_views="[view_0001, view_0002, view_0003, view_0004, view_0005, view_0006, view_0007, view_0008]"
# Since each views are chained in consecutive manner, sampling with less redundant views is recommended.
ref_views="[view_0001, view_0003, view_0005, view_0007]" 

# sudo chown -R cvlab06:cvlab06 $data_dir

############################################################
#                           RUN!                           #
############################################################
python point_extractor.py \
 --data_dir $data_dir \
 --out_dir $out_dir \
 --grid_size $grid_size \
 --track_to_sample $track_to_sample \
 --image_res $image_res $image_res \
 --n_procs $n_procs \
 --target_views $ref_views \
 --camera
