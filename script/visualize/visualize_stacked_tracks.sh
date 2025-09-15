scene_names=(00953)
root_dir=/media/ssd3/jaeyeong/MV-Kubric/output_svr2/tmp

for scene_name in ${scene_names[@]}; do
    python visualize/visualize_stacked_tracks.py \
        --root_dir $root_dir \
        --out_dir ./visualizations/one_view_stacked \
        --scene_name ${scene_name} \
        --fps 12 \
        --object_only \
        --point_size 2 \
        --stride 50

    # python visualize/visualization.py \
    #     --root_dir $root_dir \
    #     --out_dir ./visualizations/08241602_scene \
    #     --scene_name ${scene_name} \
    #     --fps 12 \
        # --object_only
done