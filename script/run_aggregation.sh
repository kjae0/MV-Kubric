############################################################
#                       PATH SETUP                         #
############################################################
data_dir=/media/ssd3/jaeyeong/MV-Kubric/output/09210732_4_chaining_azim1030_elev1030_frames24_res512_cammove0.0/tracks_proj
out_dir=/media/ssd3/jaeyeong/MV-Kubric/output/09210732_4_chaining_azim1030_elev1030_frames24_res512_cammove0.0/stacked_tracks
n_procs=96

############################################################
#                           RUN!                           #
############################################################
python aggregator.py     \
    --input_dir ${data_dir}     \
    --output_path ${out_dir} \
    --n_procs ${n_procs} \
    --filename tracks.npz