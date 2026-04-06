
# for i in range(100):

for i in {1..100}; do
    input_path=$(printf "/media/ssd3/jaeyeong/MV-Kubric/output/02171116_4_nvs_azim1030_elev515_frames32_res512_cammove6.0/frames/%05d" "$i")
    python /media/ssd3/jaeyeong/MV-Kubric/visualize/visualize_video_only.py $input_path --cell 256 --fps 12 --out_dir /media/ssd3/jaeyeong/MV-Kubric/visualizations/grids --out_name video_grid${i}.mp4
done
