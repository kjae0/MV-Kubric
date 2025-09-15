SRC="/media/ssd3/jaeyeong/MV-Kubric/output/09061332_4views_azim_fps_azimperturb10.0_elev090_frames24_res256_cammove6.0/stacked_tracks"
DST="/mnt/data1/Vista_project/0910_new_data_from_jy/09061332_4views_azim_fps_azimperturb10.0_elev090_frames24_res256_cammove6.0/stacked_frames"
HOST="cvlab15@100.106.121.83"


tar -C "$SRC" -cf - . \
| ssh -o StrictHostKeyChecking=accept-new -o IPQoS=throughput -c chacha20-poly1305@openssh.com "$HOST" \
  "tar -C '$DST' -xf -"
