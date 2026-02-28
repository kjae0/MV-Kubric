scene_names=(00001 00010 00100 00200 00300 00400 00500 00600 00700 00800 00900 01000)
root_dir=/media/ssd3/jaeyeong/MV-Kubric/output/02130753_4_nvs_azim1545_elev1545_frames16_res512_cammove6.0/frames

for scene_name in ${scene_names[@]}; do
    python visualize/visualization.py \
        --root_dir $root_dir \
        --out_dir ./visualizations/vis_res512_4views \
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