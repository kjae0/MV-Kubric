import numpy as np

def _rodrigues(v, axis, angle):
    axis = axis / np.linalg.norm(axis)
    
    return (v * np.cos(angle) +
            np.cross(axis, v) * np.sin(angle) +
            axis * np.dot(axis, v) * (1 - np.cos(angle)))
    
def _angular_distance(v1, v2):
    cosang = np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)), -1, 1)
    
    return np.degrees(np.arccos(cosang))

def _cart2sph(xyz):
    x, y, z = xyz
    r = np.linalg.norm(xyz)
    az = np.arctan2(y, x)                
    el = np.arcsin(z / r)                
    return r, az, el

def _sph2cart(r, az, el):
    c = np.cos(el)
    x = r * c * np.cos(az)
    y = r * c * np.sin(az)
    z = r * np.sin(el)
    return np.array([x, y, z], dtype=float)

def sample_views_from_ref(
    reference_pt,                 
    n_views,                      
    horiz_range_deg,              
    vert_range_deg,               
    radius_perturb=0.0,           
    z_offset=-np.inf,             
    rng=np.random.default_rng(),  
):
    ref_pt   = np.asarray(reference_pt, dtype=float)
    ref_r    = np.linalg.norm(ref_pt)
    v        = ref_pt / ref_r                      

    world_up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(v, world_up)) > 0.99:           
        world_up = np.array([1.0, 0.0, 0.0])
    r_axis = np.cross(v, world_up)
    r_axis /= np.linalg.norm(r_axis)
    u_axis = np.cross(r_axis, v)                  

    h_min, h_max = np.radians(horiz_range_deg)
    v_min, v_max = np.radians(vert_range_deg)

    views, delta_angles = [], []

    for _ in range(n_views):
        while True:
            radius = ref_r + rng.uniform(-radius_perturb, radius_perturb)
            d_h    = rng.uniform(h_min, h_max)     
            d_v    = rng.uniform(v_min, v_max)     
            
            dir1   = _rodrigues(v, u_axis, d_h)    
            dir2   = _rodrigues(dir1, r_axis, d_v) 

            xyz    = dir2 * radius
            if xyz[2] >= z_offset:                 
                views.append(tuple(xyz))
                delta_angles.append((np.degrees(d_h), np.degrees(d_v)))
                print(f"[INFO] Sampled Delta azimuth: {d_h:.2f}, Delta elevation: {d_v:.2f}")
                print(f"[INFO] Original: {ref_pt}, Sampled: {xyz}")
                print(f"[INFO] Delta angles: {delta_angles[-1]}")
                break

    return views, delta_angles
  
def sample_point_from_reference(
    reference_pt,
    rng,
    min_azimuth: float,
    max_azimuth: float,
    min_elevation: float,
    max_elevation: float,
    radius_perturb: float,
    offset: float = 0.,
    n_views: int = 1,
):
    """
     sample point from reference point within a half-sphere shell
    """
    raise DeprecationWarning("This function is deprecated!!! Polar coordinate can make inconsistent movement. Use `sample_views_on_sphere` instead.")
    ref_pt = np.array(reference_pt, dtype=float)
    ref_r = np.linalg.norm(ref_pt)
    
    ref_dir = ref_pt.copy()
    ref_dir /= ref_r  # Normalize the reference point
    
    # debug
    # print(f"[DEBUG] Reference point: {ref_pt}, Radius: {ref_r}")
    
    new_views = []

    # initial direction
    az0 = np.arctan2(ref_dir[1], ref_dir[0])          # [-π, π]
    el0 = np.arcsin(np.clip(ref_dir[2], -1.0, 1.0))   # [-π/2, π/2]

    views = []
    delta_angles = []
    for _ in range(n_views):
      while True:
          r = ref_r + rng.uniform(-radius_perturb, radius_perturb)

          d_az = rng.uniform(min_azimuth,  max_azimuth)
          d_el = rng.uniform(min_elevation, max_elevation)

          az1 = az0 + d_az
          
          if el0 < 0:
            el1 = np.clip(el0 + d_el,
                          -np.pi/2 + 1e-6, 
                          0) 
            print(f"[INFO] Clipped elevation: {el0} + {d_el} -> {el1} (negative)")
          else:
            el1 = np.clip(el0 + d_el,
                          0, 
                          np.pi/2 - 1e-6)
            print(f"[INFO] Clipped elevation: {el0} + {d_el} -> {el1} (positive)")

          x_unit = np.cos(el1) * np.cos(az1)
          y_unit = np.cos(el1) * np.sin(az1)
          z_unit = np.sin(el1)

          x, y, z = (x_unit * r, y_unit * r, z_unit * r)

          if z >= offset:
              views.append((x, y, z))
              print(f"[INFO] Sampled Delta azimuth: {d_az:.2f}, Delta elevation: {d_el:.2f}")
              print(f"[INFO] Original: {ref_pt}, Sampled: {(x, y, z)}")
              print(f"[INFO] Original polar coord: {(az0, el0)}, Sampled polar coord: {(az1, el1)}")
              # radian to degree
              delta_angles.append((np.degrees(d_az), np.degrees(d_el)))
              # delta_angles.append((d_az, d_el))
              break
          else:
              continue

    return views, delta_angles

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
  # Random walk of sphere!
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

def sample_view_uniform_azimuth(
    reference_view,                 
    n_new_views,                    
    elev_range_deg=(0, 90),                 
    azim_perturb_deg=0.0,           
    radius_perturb=0.0,             
    cw=True,       # clock wise                 
    z_offset=-np.inf,               
    max_attempts=200,
    rng=np.random.default_rng()
):
    """
        uniform sampling in azimuth around a reference view
        (fps for azimuth)
    """
    ref = np.asarray(reference_view, dtype=float)
    r0, az0, el0 = _cart2sph(ref)

    step = 2.0 * np.pi / (n_new_views + 1)
    step *= (-1.0 if cw else +1.0)

    el_min, el_max = np.radians(elev_range_deg)
    az_pert = np.radians(azim_perturb_deg)

    new_views = []
    delta_degrees = []

    for i in range(1, n_new_views + 1):
        base_az = az0 + i * step
        for attempt in range(max_attempts):
            az = base_az + rng.uniform(-az_pert, +az_pert)
            el = rng.uniform(el_min, el_max)
            r  = r0 + rng.uniform(-radius_perturb, +radius_perturb)
            xyz = _sph2cart(r, az, el)
            
            if xyz[2] >= z_offset:
                break
            
        d_az = np.degrees(np.arctan2(np.sin(az - az0), np.cos(az - az0))) 
        d_el = np.degrees(el - el0)
        new_views.append(xyz)
        delta_degrees.append((d_az, d_el))

    return new_views, delta_degrees

def sample_adjacent_views_from_reference(
    reference_pt,
    n_views,
    horiz_range_deg,     # (min_deg, max_deg)
    vert_range_deg,      # (min_deg, max_deg)
    radius_perturb=0.0,
    z_offset=-np.inf,
    min_angle_deg=10.0,
    max_attempts=500,
    rng=np.random.default_rng(),
):
    ref_pt = np.asarray(reference_pt, dtype=float)
    ref_r  = np.linalg.norm(ref_pt)
    if ref_r == 0:
        raise ValueError("reference_pt must be a non-zero vector.")

    v = ref_pt / ref_r  # reference direction (unit)

    # Build local frame around v (same idea as your original code)
    world_up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(v, world_up)) > 0.99:
        world_up = np.array([1.0, 0.0, 0.0])

    r_axis = np.cross(v, world_up)
    r_norm = np.linalg.norm(r_axis)
    if r_norm == 0:
        raise ValueError("Failed to build a stable axis from reference_pt.")
    r_axis /= r_norm
    u_axis = np.cross(r_axis, v)  # orthonormal-ish

    h_min, h_max = np.radians(horiz_range_deg)
    v_min, v_max = np.radians(vert_range_deg)

    # accepted includes reference so min_angle also keeps samples away from the reference itself
    accepted = [ref_pt]
    views = []
    delta_angles = []

    for _ in range(n_views):
        found = False
        last_xyz = None
        last_dh = last_dv = None

        for _ in range(max_attempts):
            radius = ref_r + rng.uniform(-radius_perturb, radius_perturb)
            d_h    = rng.uniform(h_min, h_max)
            d_v    = rng.uniform(v_min, v_max)
            
            # 50% prob sign flip
            if np.random.random() > 0.5:
                d_h *= -1
                
            if np.random.random() > 0.5:
                d_v *= -1

            dir1 = _rodrigues(v, u_axis, d_h)
            dir2 = _rodrigues(dir1, r_axis, d_v)
            xyz  = dir2 * radius

            last_xyz, last_dh, last_dv = xyz, d_h, d_v

            if xyz[2] < z_offset:
                continue

            if all(_angular_distance(xyz, p) >= min_angle_deg for p in accepted):
                accepted.append(xyz)
                views.append(xyz)
                delta_angles.append((np.degrees(d_h), np.degrees(d_v)))
                found = True
                break

        if not found:
            print(f"[WARNING] Could not satisfy min_angle={min_angle_deg:.2f}° after {max_attempts} attempts. Using last candidate.")
            if last_xyz is None:
                raise RuntimeError("No candidate generated (check max_attempts or constraints).")
            accepted.append(last_xyz)
            views.append(last_xyz)
            delta_angles.append((np.degrees(last_dh), np.degrees(last_dv)))

    return views, delta_angles

