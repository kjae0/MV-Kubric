scene_names=(00001 00010 00100 00200 00300 00400 00500 00600 00700 00800 00900 01000)
root_dir=/media/ssd3/jaeyeong/MV-Kubric/output/09061332_4views_azim_fps_azimperturb10.0_elev090_frames24_res256_cammove6.0

for scene_name in ${scene_names[@]}; do
    python visualize/visualization.py \
        --root_dir $root_dir \
        --out_dir ./visualizations/09061332_4views_azim_fps_azimperturb10.0_elev090_frames24_res256_cammove6.0 \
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