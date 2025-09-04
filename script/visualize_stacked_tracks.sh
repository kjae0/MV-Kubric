scene_names=(00001 00002 00003 00004 00005 00006 00007 00008 00009 00010 00011 00012 00013 00014)
root_dir=/media/ssd3/jaeyeong/MV-Kubric/output/0805_8views_azim1030_elev1030_frames24_res256_cammove4.0/stacked_tracks

for scene_name in ${scene_names[@]}; do
    python visualize/visualize_stacked_tracks.py \
        --root_dir $root_dir \
        --out_dir ./visualizations/0805_cmv4_8view_obj_dense \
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