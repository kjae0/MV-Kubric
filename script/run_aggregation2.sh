############################################################
#                       PATH SETUP                         #
############################################################
data_dir=/media/ssd3/jaeyeong/MV-Kubric/output/08241602_4views_azim1030_elev1030_frames24_res256_cammove6.0/tracks_proj
out_dir=/media/ssd3/jaeyeong/MV-Kubric/output/08241602_4views_azim1030_elev1030_frames24_res256_cammove6.0/stacked_tracks
n_procs=64

############################################################
#                           RUN!                           #
############################################################
python aggregator.py     \
    --input_dir ${data_dir}     \
    --output_path ${out_dir} \
    --n_procs ${n_procs} 