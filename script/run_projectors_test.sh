############################################################
#                       PATH SETUP                         #
############################################################
data_dir=/media/ssd4/jaeyeong/kubric/MV-Kubric/output/08240843_azim1030_elev1030_frames24_res256_cammove6.0/frames
track_dir=/media/ssd4/jaeyeong/kubric/MV-Kubric/output/08240843_azim1030_elev1030_frames24_res256_cammove6.0/tracks
out_dir=/media/ssd4/jaeyeong/kubric/MV-Kubric/output/08240843_azim1030_elev1030_frames24_res256_cammove6.0/tracks_proj


############################################################
#                   PARAMETER SETTINGS                     #
############################################################
n_procs=12

############################################################
#                           RUN!                           #
############################################################
# sudo chown -R cvlab06:cvlab06 $data_dir
python point_projector.py     \
    --img_dir ${data_dir}     \
    --track_dir ${track_dir}    \
    --save_dir ${out_dir}      \
    --occlusion_threshold 2       \
    --reference_views view_0001 view_0002 \
    --target_views view_0001 view_0002 \
    --n_procs ${n_procs} 
    

# parser.add_argument("--img_dir", required=True,
#                         help="Root image dir containing per-scene folders, each with view_* subfolders.")
#     parser.add_argument("--track_dir", required=True,
#                         help="Root tracks dir containing per-scene folders with reference view track files.")
#     parser.add_argument("--reference_views", nargs="+", required=True,
#                         help="List of reference view folder names (e.g., view_0001 view_0003).")
#     parser.add_argument("--target_views", nargs="+", required=True,
#                         help="List of target view folder names to receive re-projected tracks.")
#     parser.add_argument("--occlusion_threshold", type=float, default=2.0)
#     parser.add_argument("--n_procs", type=int, default=1,
#                         help="Number of worker processes for parallel execution.")