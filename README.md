# MV-Kubric
Customized Kubric Renderer for Multi-View Scene

!!!!!! README IS UNDER CONSTRUCTION. !!!!!!

## Get Started

```json
# Docker run
sudo docker run -it -d \
    --name gpu_kubric \
    -v /media/ssd4/jaeyeong/kubric:/mount/ \ # <local mount directory>:<container directory>
    -p <port number> \
    --shm-size=10G \
    --gpus all \
    --runtime=nvidia \
    --env KUBRIC_USE_GPU=1 \
    kangweiliao/kubruntu \ # GPU enabled. (Strongly Recommended) For CPU only, use `kubricdockerhub/kubruntu`
    /bin/bash
```
Note) Check the docker container list first. `sudo docker ps -a`

- CLI mode runner
```json
sudo docker exec -it <container name> /bin/bash
```

## 1. Rendering

```json
# Run python code. 
python renderer.py

# Run with script file (Strongly Recommended)
bash ./script/
```

- **Arguments**
    
    ```bash
    n_samples=1000
    n_procs=16
    
    view_type="random"
    
    num_views=8
    
    min_azimuth=10
    max_azimuth=30
    max_camera_movement=8.0 
    
    min_elevation=10
    max_elevation=30
    
    n_frames=24
    resolution=256
    
    n_gpus_alloc=4
    n_jobs_per_gpu=4
    starting_gpu=1
    ```
    
- 작동 방식
    1. reference point는 기존과 동일하게 random sampling
    2. 각각 직전 sample로부터 주어진 범위에서 sampling하되, 이미 뽑힌 view와 특정 거리를 띄우도록 함.
        1. 단, `max_attempts` 번만 실행 (무한루프 방지)
    3. view 간 회전은 rodrigue로 계산 (polar coordinate x)
    
    ```python
    def sample_multiple_views_on_sphere(
        reference_pts,                 
        n_views,                        
        horiz_range_deg,                
        vert_range_deg,                 
        radius_perturb=0.0,             
        z_offset=-np.inf,               
        min_angle_deg=10.0,             
        max_attempts=500,               
        rng=np.random.default_rng()
    ):
        views = list(reference_pts)
        delta_angles_all = []
    
        for _ in range(n_views):
            ref_pt = np.asarray(views[-1], dtype=float)  
            ref_r  = np.linalg.norm(ref_pt)
            v      = ref_pt / ref_r
    
            world_up = np.array([0.0, 0.0, 1.0])
            if abs(np.dot(v, world_up)) > 0.99:
                world_up = np.array([1.0, 0.0, 0.0])
            r_axis = np.cross(v, world_up)
            r_axis /= np.linalg.norm(r_axis)
            u_axis = np.cross(r_axis, v)
    
            h_min, h_max = np.radians(horiz_range_deg)
            v_min, v_max = np.radians(vert_range_deg)
    
            found = False
            for attempt in range(max_attempts):
                radius = ref_r + rng.uniform(-radius_perturb, radius_perturb)
                d_h    = rng.uniform(h_min, h_max)
                d_v    = rng.uniform(v_min, v_max)
    
                dir1 = _rodrigues(v, u_axis, d_h)
                dir2 = _rodrigues(dir1, r_axis, d_v)
                xyz  = dir2 * radius
    
                if xyz[2] < z_offset:
                    continue
    
                if all(_angular_distance(xyz, p) >= min_angle_deg for p in views):
                    views.append(xyz)
                    delta_angles_all.append((np.degrees(d_h), np.degrees(d_v)))
                    found = True
                    break
    
            if not found:
                print(f"[WARNING] Could not satisfy min_angle={min_angle_deg:.2f}° after {max_attempts} attempts. Using last candidate.")
                views.append(xyz)
                delta_angles_all.append((np.degrees(d_h), np.degrees(d_v)))
    
        return views[1:], delta_angles_all
    ```
    

**Output**

```json
media/ssd4/jaeyeong/kubric/challenges/kubric_output_test
├── frames
│   ├── 00001
│   │   ├── view_0001
│   │   │   └── delta_0.00_0.00
│   │   ├── view_0002
│   │   │   └── delta_23.71_22.16
│   │   ├── view_0003
│   │   │   └── delta_24.90_11.02
│   │   ├── view_0004
│   │   │   └── delta_10.24_11.56
│   │   ├── view_0005
│   │   │   └── delta_29.93_22.87
│   │   ├── view_0006
│   │   │   └── delta_27.28_28.96
│   │   ├── view_0007
│   │   │   └── delta_19.84_27.46
│   │   └── view_0008
│   │       └── delta_22.10_15.81
│   ├── 00002
│   │   ├── view_0001
│   │   │   └── delta_0.00_0.00
│   │   ├── view_0002
│   │   │   └── delta_26.95_19.86
│   │   ├── view_0003
│   │   │   └── delta_27.97_17.25
│   │   ├── view_0004
...
```

## 2. Track extraction

### 2.1. Initial track extraction (view_0001)

```json
# customized code
/media/ssd4/jaeyeong/kubric/challenges/postprocess/extract_point_from_renders.py

# script
# !!! Important Note) kubric에서 만든 rendering 파일들은 모두 `root` 권한입니다. !!!
# Permission denied가 뜰 것이므로, chmod -R 777을 해주세요.
/media/ssd4/jaeyeong/kubric/challenges/postprocess/script/0805_postprocessing_runner.sh
```

- **Arguments**
    
    ```bash
    grid_size=72
    track_to_sample=4096
    image_res=256 # maybe updated soon...
    
    data_dir=/media/ssd4/jaeyeong/kubric/challenges/kubric_output_0803_a1030_e1030_f24_res256/frames
    out_dir=/media/ssd4/jaeyeong/kubric/challenges/kubric_output_0803_a1030_e1030_f24_res256/tracks
    
    # sudo chown -R cvlab06:cvlab06 $data_dir
    
    n_procs=64
    
    ```
    

**Output**

```json
{
            'coords':      results['target_points'].numpy(),
            'abs_depth':   results['absolute_depth'].numpy(),
            'occluded':    results['occluded'].numpy(),
            'intrinsics':  results['intrinsics'].numpy(),
            'cam_rot':     results['cam_rot'].numpy(),
            'cam_trans':   results['cam_trans'].numpy(),
}
```

### 2.2. Projection (view_0002 ~)

```json
# customized point projection code
/media/ssd4/jaeyeong/kubric/challenges/postprocess/project_tracks_from_reference.py

# script
/media/ssd4/jaeyeong/kubric/challenges/postprocess/script/0805_ref_to_tgt_projection_runner.sh
```

## 3. Wrapping

Image (video) + track들을 묶어주는 코드

(Will be updated…)
