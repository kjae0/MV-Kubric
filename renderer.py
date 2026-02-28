# Copyright 2024 The Kubric Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""

"""

import logging

import bpy
import time
import numpy as np
import kubric as kb

from kubric.simulator import PyBullet
from kubric.renderer import Blender
from view_sampler import sample_views_from_ref, \
  sample_multiple_views_on_sphere, \
    sample_point_from_reference, \
      sample_view_uniform_azimuth, \
        sample_adjacent_views_from_reference
from pathlib import Path
from tqdm import tqdm


# --- Some configuration values
# the region in which to place objects [(min), (max)]
STATIC_SPAWN_REGION = [(-7, -7, 0), (7, 7, 10)]
DYNAMIC_SPAWN_REGION = [(-5, -5, 1), (5, 5, 5)]
VELOCITY_RANGE = [(-4., -4., 0.), (4., 4., 0.)]

def get_linear_camera_motion_start_end(
    movement_speed: float,
    rng,
    camera_start = None,
    inner_radius: float = 8.,
    outer_radius: float = 12.,
    z_offset: float = 0.1,
):
  """Sample a linear path which starts and ends within a half-sphere shell."""
  max_cnt = 100
  
  while True:
    if camera_start is None:
      camera_start = np.array(kb.sample_point_in_half_sphere_shell(inner_radius,
                                                                  outer_radius,
                                                                  z_offset))
    else:
      print(f"[INFO] Use predefined camera start: {camera_start}")
      camera_start = np.array(camera_start)
      
    direction = rng.rand(3) - 0.5
    movement = direction / np.linalg.norm(direction) * movement_speed
    camera_end = camera_start + movement
    print(f"[INFO] Resampling camera motion: Start {camera_start}, End {camera_end}")
    print(f"[INFO] Norm of start: {np.linalg.norm(camera_start):.2f}, Z of start: {camera_start[2]:.2f}")
    print(f"[INFO] Norm of end: {np.linalg.norm(camera_end):.2f}, Z of end: {camera_end[2]:.2f}")
      
    if (inner_radius <= np.linalg.norm(camera_end) <= outer_radius and
        camera_end[2] > z_offset):
      return camera_start, camera_end
    else:
      max_cnt -= 1
      if max_cnt <= 0:
        raise ValueError(
            f"Failed to sample a valid camera motion after 100 attempts. "
            f"Start: {camera_start}, End: {camera_end}, "
            f"Inner radius: {inner_radius}, Outer radius: {outer_radius}, "
            f"Z offset: {z_offset}"
        )

def get_linear_lookat_motion_start_end(
    rng,
    inner_radius: float = 1.0,
    outer_radius: float = 4.0,
):
  """Sample a linear path which goes through the workspace center."""
  while True:
    # Sample a point near the workspace center that the path travels through
    camera_through = np.array(
        kb.sample_point_in_half_sphere_shell(0.0, inner_radius, 0.0)
    )
    while True:
      # Sample one endpoint of the trajectory
      camera_start = np.array(
          kb.sample_point_in_half_sphere_shell(0.0, outer_radius, 0.0)
      )
      if camera_start[-1] < inner_radius:
        break

    # Continue the trajectory beyond the point in the workspace center, so the
    # final path passes through that point.
    continuation = rng.rand(1) * 0.5
    camera_end = camera_through + continuation * (camera_through - camera_start)

    # Second point will probably be closer to the workspace center than the
    # first point.  Get extra augmentation by randomly swapping first and last.
    if rng.rand(1)[0] < 0.5:
      tmp = camera_start
      camera_start = camera_end
      camera_end = tmp
    return camera_start, camera_end

def render(args):
  # --- Common setups & resources
  scene, rng, _output_dir, scratch_dir = kb.setup(FLAGS)
  
  assert args.output_dir
  # output_dir = kb.Path(args.output_dir)
  # output is <class 'etils.epath.gpath.PosixGPath'>
  output_dir = Path(args.output_dir)
  
  print(f"[INFO] Scene: {scene}")
  print(f"[INFO] RNG: {rng}")
  print(f"[INFO] Output directory: {output_dir}")
  print(f"[INFO] Scratch directory: {scratch_dir}")

  motion_blur = rng.uniform(0, FLAGS.max_motion_blur)
  if motion_blur > 0.0:
    logging.info(f"Using motion blur strength {motion_blur}")

  simulator = PyBullet(scene, scratch_dir)
  renderer = Blender(scene, scratch_dir, use_denoising=True, samples_per_pixel=64,
                    motion_blur=motion_blur, gpu_tile_size=args.gpu_tile_size)
  renderer.use_gpu = True
  
  kubasic = kb.AssetSource.from_manifest(FLAGS.kubasic_assets)
  gso = kb.AssetSource.from_manifest(FLAGS.gso_assets)
  hdri_source = kb.AssetSource.from_manifest(FLAGS.hdri_assets)


  # --- Populate the scene
  # background HDRI
  train_backgrounds, test_backgrounds = hdri_source.get_test_split(fraction=0.1)
  if FLAGS.backgrounds_split == "train":
    logging.info("Choosing one of the %d training backgrounds...", len(train_backgrounds))
    hdri_id = rng.choice(train_backgrounds)
  else:
    logging.info("Choosing one of the %d held-out backgrounds...", len(test_backgrounds))
    hdri_id = rng.choice(test_backgrounds)
  background_hdri = hdri_source.create(asset_id=hdri_id)
  #assert isinstance(background_hdri, kb.Texture)
  logging.info("Using background %s", hdri_id)
  scene.metadata["background"] = hdri_id
  renderer._set_ambient_light_hdri(background_hdri.filename)

  # Dome
  dome = kubasic.create(asset_id="dome", name="dome",
                        friction=1.0,
                        restitution=0.0,
                        static=True, background=True)
  assert isinstance(dome, kb.FileBasedObject)
  scene += dome
  dome_blender = dome.linked_objects[renderer]
  texture_node = dome_blender.data.materials[0].node_tree.nodes["Image Texture"]
  texture_node.image = bpy.data.images.load(background_hdri.filename)


  # ---- Object placement ----
  train_split, test_split = gso.get_test_split(fraction=0.1)
  if FLAGS.objects_split == "train":
    logging.info("Choosing one of the %d training objects...", len(train_split))
    active_split = train_split
  else:
    logging.info("Choosing one of the %d held-out objects...", len(test_split))
    active_split = test_split


  # add STATIC objects
  num_static_objects = rng.randint(FLAGS.min_num_static_objects,
                                  FLAGS.max_num_static_objects+1)
  logging.info("Randomly placing %d static objects:", num_static_objects)
  for i in range(num_static_objects):
    obj = gso.create(asset_id=rng.choice(active_split))
    assert isinstance(obj, kb.FileBasedObject)
    
    scale = rng.uniform(0.75, 3.0)
    obj.scale = scale / np.max(obj.bounds[1] - obj.bounds[0])
    obj.metadata["scale"] = scale
    scene += obj
    kb.move_until_no_overlap(obj, simulator, spawn_region=STATIC_SPAWN_REGION,
                            rng=rng)
    obj.friction = 1.0
    obj.restitution = 0.0
    obj.metadata["is_dynamic"] = False
    logging.info("    Added %s at %s", obj.asset_id, obj.position)


  logging.info("Running 100 frames of simulation to let static objects settle ...")
  _, _ = simulator.run(frame_start=-100, frame_end=0)


  # stop any objects that are still moving and reset friction / restitution
  for obj in scene.foreground_assets:
    if hasattr(obj, "velocity"):
      obj.velocity = (0., 0., 0.)
      obj.friction = 0.5
      obj.restitution = 0.5


  dome.friction = FLAGS.floor_friction
  dome.restitution = FLAGS.floor_restitution



  # Add DYNAMIC objects
  num_dynamic_objects = rng.randint(FLAGS.min_num_dynamic_objects,
                                    FLAGS.max_num_dynamic_objects+1)
  logging.info("Randomly placing %d dynamic objects:", num_dynamic_objects)
  for i in range(num_dynamic_objects):
    obj = gso.create(asset_id=rng.choice(active_split))
    assert isinstance(obj, kb.FileBasedObject)
    scale = rng.uniform(0.75, 3.0)
    obj.scale = scale / np.max(obj.bounds[1] - obj.bounds[0])
    obj.metadata["scale"] = scale
    scene += obj
    kb.move_until_no_overlap(obj, simulator, spawn_region=DYNAMIC_SPAWN_REGION,
                            rng=rng)
    obj.velocity = (rng.uniform(*VELOCITY_RANGE) -
                    [obj.position[0], obj.position[1], 0])
    obj.metadata["is_dynamic"] = True
    logging.info("    Added %s at %s", obj.asset_id, obj.position)



  if FLAGS.save_state:
    logging.info("Saving the simulator state to '%s' prior to the simulation.",
                output_dir / "scene.bullet")
    simulator.save_state(output_dir / "scene.bullet")

  # Run dynamic objects simulation
  logging.info("Running the simulation ...")
  animation, collisions = simulator.run(frame_start=0,
                                        frame_end=scene.frame_end+1)

  # --- Rendering
  if FLAGS.save_state:
    logging.info("Saving the renderer state to '%s' ",
                output_dir / "scene.blend")
    renderer.save_state(output_dir / "scene.blend")

  # Given example code (only 3 views)
  # camera_positions = {
  #     "view_front": kb.sample_point_in_half_sphere_shell(inner_radius=8., outer_radius=8.5, offset=0.1),
  #     "view_left_high": [-8., -3., 6.],
  #     "view_right_low": [7., 5., 2.],
  # }

  print("[INFO] Starting multi-view rendering setup...")
  print(f"[INFO] View type: {args.view_type}")  
  
  if args.view_type == "random":
    print(f"[INFO] Random view sampling with CHAINING from a randomly sampled reference view.")
    print(f"[INFO] Azimuth delta range: {args.min_azimuth_delta} ~ {args.max_azimuth_delta}")
    print(f"[INFO] Elevation delta range: {args.min_elevation_delta} ~ {args.max_elevation_delta}")
    camera_positions = {}
    delta_degrees = {}
    
    reference_view = kb.sample_point_in_half_sphere_shell(
          inner_radius=args.inner_radius, outer_radius=args.outer_radius, offset=0.1, rng=rng)

    new_views, _delta_degrees = sample_multiple_views_on_sphere(
        reference_pts=[reference_view],
        n_views=args.num_views-1,
        horiz_range_deg=np.array([args.min_azimuth_delta, args.max_azimuth_delta]),
        vert_range_deg=np.array([args.min_elevation_delta, args.max_elevation_delta]),
        radius_perturb=0.5,
        z_offset=0.1,
        rng=rng)

    camera_positions["view_0001"] = reference_view
    delta_degrees["view_0001"] = (0.0, 0.0)
    
    for i, new_view in enumerate(new_views):
      view_name = f"view_{i+2:04d}"
      camera_positions[view_name] = new_view
      delta_degrees[view_name] = _delta_degrees[i]  # use the delta angles from the sampled views
      
      
  elif args.view_type == "dome":
    raise NotImplementedError("Half dome is not implemented yet.")
    radius        = args.radius
    num_azimuth   = args.num_aximuth
    num_elevation = args.num_elevation

    azimuths      = np.linspace(0, 2*np.pi, 
                                num=num_azimuth, 
                                endpoint=False)
    elevations    = np.linspace(0, 
                                np.pi/2, 
                                num=num_elevation)

    # for debug
    print(f"[INFO] azimuths ({len(azimuths)}): {azimuths}")
    print(f"[INFO] elevations ({len(elevations)}): {elevations}")

    camera_positions = {}
    for i, elev in enumerate(elevations):
        for j, az in enumerate(azimuths):
            x = radius * np.cos(elev) * np.cos(az)
            y = radius * np.sin(elev)
            z = radius * np.cos(elev) * np.sin(az)
            view_name = f"view_el{int(np.degrees(elev))}_az{int(np.degrees(az))}"
            camera_positions[view_name] = [x, y, z]

  # all random
  elif args.view_type == "all_random":
    print(f"[INFO] All random view sampling without chaining. All views are sampled randomly.")
    camera_positions = {}
    delta_degrees = {}
    
    for i in range(args.num_views):
      view_name = f"view_{i+1:04d}"
      camera_positions[view_name] = kb.sample_point_in_half_sphere_shell(
          inner_radius=args.inner_radius, outer_radius=args.outer_radius, offset=0.1, rng=rng)
      delta_degrees[view_name] = (-1.0, -1.0)
      print(f"[INFO] Sampled view {view_name} at {camera_positions[view_name]}")

  # farthest point sampling in azimuth direction from a random reference view
  elif args.view_type == "azim_fps":
    print(f"[INFO] Farthest point sampling in azimuth direction from a random reference view.")
    
    camera_positions = {}
    delta_degrees = {}
    
    reference_view = kb.sample_point_in_half_sphere_shell(
          inner_radius=args.inner_radius, outer_radius=args.outer_radius, offset=0.1, rng=rng)
    
    new_views, _delta_degrees = sample_view_uniform_azimuth(
      reference_view=reference_view,
      n_new_views=args.num_views-1,                   
      elev_range_deg=(args.min_elevation, args.max_elevation),
      azim_perturb_deg=args.azim_perturb,               
      radius_perturb=0.5,
      cw=True,                                          
      z_offset=0.1,
      rng=rng
    )

    camera_positions["view_0001"] = reference_view
    delta_degrees["view_0001"] = (0.0, 0.0)
    
    for i, new_view in enumerate(new_views):
      view_name = f"view_{i+2:04d}"
      camera_positions[view_name] = new_view
      delta_degrees[view_name] = _delta_degrees[i]  # use the delta angles from the sampled views
      
  elif args.view_type == "nvs":
    print(f"[INFO] View sampling with CHAINING from a REFERENCE view for NVS.")
    print(f"[INFO] Azimuth delta range: {args.min_azimuth_delta} ~ {args.max_azimuth_delta}")
    print(f"[INFO] Elevation delta range: {args.min_elevation_delta} ~ {args.max_elevation_delta}")
    camera_positions = {}
    delta_degrees = {}
    
    reference_view = kb.sample_point_in_half_sphere_shell(
          inner_radius=args.inner_radius, outer_radius=args.outer_radius, offset=0.1, rng=rng)

    new_views, _delta_degrees = sample_adjacent_views_from_reference(
        reference_pt=reference_view,
        n_views=args.num_views - 1,
        horiz_range_deg=(args.min_azimuth_delta, args.max_azimuth_delta),
        vert_range_deg=(args.min_elevation_delta, args.max_elevation_delta),
        radius_perturb=0.5,
        z_offset=0.1,
        rng=rng
    )

    camera_positions["view_0001"] = reference_view
    delta_degrees["view_0001"] = (0.0, 0.0)
    
    for i, new_view in enumerate(new_views):
      view_name = f"view_{i+2:04d}"
      camera_positions[view_name] = new_view
      delta_degrees[view_name] = _delta_degrees[i]  # use the delta angles from the sampled views
            
  else:
    raise ValueError(f"Unknown view type: {args.view_type}")

  print(f"[INFO] Camera positions: {camera_positions}")

  for view_name, position in tqdm(camera_positions.items(), dynamic_ncols=True, desc="Rendering views"):
      # Camera
      logging.info("Setting up the Camera...")
      scene.camera = kb.PerspectiveCamera(focal_length=35., sensor_width=32)
      camera_move = 0.
      if FLAGS.camera == "fixed_random":
        # scene.camera.position = kb.sample_point_in_half_sphere_shell(
        #     inner_radius=7., outer_radius=9., offset=0.1)
        scene.camera.position = position
        scene.camera.look_at((0, 0, 0))
        
      else:
        if (
            FLAGS.camera == "linear_movement"
            or FLAGS.camera == "linear_movement_linear_lookat"
        ):

          is_panning = FLAGS.camera == "linear_movement_linear_lookat"
          camera_inner_radius = 6.0 if is_panning else 8.0
          camera_move = rng.uniform(low=0., high=FLAGS.max_camera_movement)
          print(f"[INFO] Camera movement speed for view {view_name}: {camera_move:.2f}")
          camera_start, camera_end = get_linear_camera_motion_start_end(
              camera_start=position,
              rng=rng,
              movement_speed=camera_move,
              inner_radius=args.inner_radius - 0.5,
              outer_radius=args.outer_radius + 0.5,
          )
          if is_panning:
            lookat_start, lookat_end = get_linear_lookat_motion_start_end(rng=rng)

          # linearly interpolate the camera position between these two points
          # while keeping it focused on the center of the scene
          # we start one frame early and end one frame late to ensure that
          # forward and backward flow are still consistent for the last and first frames
          for frame in range(FLAGS.frame_start - 1, FLAGS.frame_end + 2):
            interp = ((frame - FLAGS.frame_start + 1) /
                      (FLAGS.frame_end - FLAGS.frame_start + 3))
            scene.camera.position = (interp * np.array(camera_start) +
                                    (1 - interp) * np.array(camera_end))
            if is_panning:
              scene.camera.look_at(
                  interp * np.array(lookat_start)
                  + (1 - interp) * np.array(lookat_end)
              )
            else:
              scene.camera.look_at((0, 0, 0))
            scene.camera.keyframe_insert("position", frame)
            scene.camera.keyframe_insert("quaternion", frame)
    
      logging.info(f"--- Rendering scene for '{view_name}' ---")
      
      # generate sub folder
      view_output_dir = output_dir / view_name
      view_output_dir.mkdir(parents=True, exist_ok=True)
      
      # Set camera as current view <- ONLY support fixed camera!
      # scene.camera.position = position
      # scene.camera.look_at((0, 0, 1.0)) # Set all camera look principal point
      
      # Rendering with current view
      logging.info(f"Rendering '{view_name}' at {scene.camera.position} ...")
      data_stack = renderer.render()

      # Post processing (same as orignal code)
      kb.compute_visibility(data_stack["segmentation"], scene.assets)
      visible_foreground_assets = [asset for asset in scene.foreground_assets
                                  if np.max(asset.metadata["visibility"]) > 0]
      visible_foreground_assets = sorted(
          visible_foreground_assets,
          key=lambda asset: np.sum(asset.metadata["visibility"]),
          reverse=True)

      data_stack["segmentation"] = kb.adjust_segmentation_idxs(
          data_stack["segmentation"],
          scene.assets,
          visible_foreground_assets)
      scene.metadata["num_instances"] = len(visible_foreground_assets)

      # Save image
      kb.write_image_dict(data_stack, view_output_dir)
      kb.post_processing.compute_bboxes(data_stack["segmentation"],
                                        visible_foreground_assets)

      # Save metadata
      logging.info(f"Collecting and storing metadata for '{view_name}'.")
      kb.write_json(filename=view_output_dir / "metadata.json", data={
          "flags": vars(FLAGS),
          "metadata": kb.get_scene_metadata(scene),
          "camera": kb.get_camera_info(scene.camera), # 현재 카메라 정보가 저장됨
          "instances": kb.get_instance_info(scene, visible_foreground_assets),
      })
      kb.write_json(filename=view_output_dir / "events.json", data={
          "collisions":  kb.process_collisions(
              collisions, scene, assets_subset=visible_foreground_assets),
      })
      
      # create folder named with delta degrees
      delta_az = f"{delta_degrees[view_name][0]:.2f}"
      delta_el = f"{delta_degrees[view_name][1]:.2f}"
      delta_dir = view_output_dir / f"delta_{delta_az}_{delta_el}"
      delta_dir.mkdir(parents=True, exist_ok=True)
      
      camera_move_dir = delta_dir / f"camera_move_{camera_move}"
      camera_move_dir.mkdir(parents=True, exist_ok=True)

  # logging.info("Rendering the scene ...")
  # data_stack = renderer.render()

  # # --- Postprocessing
  # kb.compute_visibility(data_stack["segmentation"], scene.assets)
  # visible_foreground_assets = [asset for asset in scene.foreground_assets
  #                              if np.max(asset.metadata["visibility"]) > 0]
  # visible_foreground_assets = sorted(  # sort assets by their visibility
  #     visible_foreground_assets,
  #     key=lambda asset: np.sum(asset.metadata["visibility"]),
  #     reverse=True)

  # data_stack["segmentation"] = kb.adjust_segmentation_idxs(
  #     data_stack["segmentation"],
  #     scene.assets,
  #     visible_foreground_assets)
  # scene.metadata["num_instances"] = len(visible_foreground_assets)

  # # Save to image files
  # kb.write_image_dict(data_stack, output_dir)
  # kb.post_processing.compute_bboxes(data_stack["segmentation"],
  #                                   visible_foreground_assets)

  # # --- Metadata
  # logging.info("Collecting and storing metadata for each object.")
  # kb.write_json(filename=output_dir / "metadata.json", data={
  #     "flags": vars(FLAGS),
  #     "metadata": kb.get_scene_metadata(scene),
  #     "camera": kb.get_camera_info(scene.camera),
  #     "instances": kb.get_instance_info(scene, visible_foreground_assets),
  # })
  # kb.write_json(filename=output_dir / "events.json", data={
  #     "collisions":  kb.process_collisions(
  #         collisions, scene, assets_subset=visible_foreground_assets),
  # })

  kb.done()


if __name__ == "__main__":
  # --- CLI arguments
  parser = kb.ArgumentParser()
  parser.add_argument("--objects_split", choices=["train", "test"],
                      default="train")
  # Configuration for the objects of the scene
  parser.add_argument("--min_num_static_objects", type=int, default=10,
                      help="minimum number of static (distractor) objects")
  parser.add_argument("--max_num_static_objects", type=int, default=20,
                      help="maximum number of static (distractor) objects")
  parser.add_argument("--min_num_dynamic_objects", type=int, default=1,
                      help="minimum number of dynamic (tossed) objects")
  parser.add_argument("--max_num_dynamic_objects", type=int, default=3,
                      help="maximum number of dynamic (tossed) objects")
  # Configuration for the floor and background
  parser.add_argument("--floor_friction", type=float, default=0.3)
  parser.add_argument("--floor_restitution", type=float, default=0.5)
  parser.add_argument("--backgrounds_split", choices=["train", "test"],
                      default="train")

  parser.add_argument("--camera", choices=["fixed_random", "linear_movement", "linear_movement_linear_lookat"],
                      default="linear_movement")
  parser.add_argument("--max_camera_movement", type=float, default=4.0)
  parser.add_argument("--max_motion_blur", type=float, default=0.0)


  # Configuration for the source of the assets
  parser.add_argument("--kubasic_assets", type=str,
                      default="gs://kubric-public/assets/KuBasic/KuBasic.json")
  parser.add_argument("--hdri_assets", type=str,
                      default="gs://kubric-public/assets/HDRI_haven/HDRI_haven.json")
  parser.add_argument("--gso_assets", type=str,
                      default="gs://kubric-public/assets/GSO/GSO.json")
  parser.add_argument("--save_state", dest="save_state", action="store_true")
  
  # path
  # parser.add_argument("--output_dir", type=str, required=True)
  parser.add_argument("--output_dir", type=str, default="../kubric_output")

  # multi rendering flags
  parser.add_argument("--view_type", type=str, default="random")
  
  # for random
  parser.add_argument("--num_views", type=int, default=2,
                      help="Number of views to render in the scene")
  parser.add_argument("--min_azimuth_delta", type=float, default=10)
  parser.add_argument("--max_azimuth_delta", type=float, default=45)
  parser.add_argument("--min_elevation_delta", type=float, default=10)
  parser.add_argument("--max_elevation_delta", type=float, default=45)
  
  # gpu tile size
  parser.add_argument("--gpu_tile_size", type=int, default=256,
                      help="Tile size for GPU rendering. Increase this value if you have more GPU memory.")
  
  # for dome
  parser.add_argument("--num_aximuth", type=int, default=10,
                      help="Number of azimuth angles for multi-view rendering")
  parser.add_argument("--num_elevation", type=int, default=5,
                      help="Number of elevation angles for multi-view rendering")
  parser.add_argument("--inner_radius", type=float, default=8.0,
                      help="Radius of the sphere in which cameras are placed")
  parser.add_argument("--outer_radius", type=float, default=8.5,
                      help="Radius of the sphere in which cameras are placed")
  
  # for azim_fps
  parser.add_argument("--azim_perturb", type=float, default=10.0,
                      help="Azimuth perturbation degree for fps sampling")
  parser.add_argument("--min_elevation", type=float, default=0)
  parser.add_argument("--max_elevation", type=float, default=90)
  
  
  # parser.add_argument("--frame_end", type=int, default=24,
  #                     help="End frame for rendering")
  # parser.add_argument("--frame_rate", type=int, default=12,
  #                     help="Frame rate for rendering")
  parser.add_argument("--resolution", type=str, default="512x512",
                      help="Resolution for rendering (width and height will be the same)")
  parser.add_argument("--resolution_x", type=int, default=-1,
                      help="Resolution for rendering (width and height will be the same)")
  parser.add_argument("--resolution_y", type=int, default=-1,
                      help="Resolution for rendering (width and height will be the same)")
  # parser.set_defaults(save_state=False, frame_end=24, frame_rate=12,
                      # resolution=256)
  FLAGS = parser.parse_args()
  
  if FLAGS.resolution_x <= 0 or FLAGS.resolution_y <= 0:
    print(f"[INFO] Using resolution {FLAGS.resolution} for both width and height.")
    print(f"[INFO] Overriding resolution_x and resolution_y with {FLAGS.resolution}.")
    height, width = FLAGS.resolution.split("x")
    FLAGS.resolution_x = int(width)
    FLAGS.resolution_y = int(height)
  else:
    FLAGS.resolution = f"{FLAGS.resolution_x}x{FLAGS.resolution_y}"
    print(f"[INFO] Using resolution {FLAGS.resolution_x}x{FLAGS.resolution_y} from resolution_x and resolution_y.")

  # if FLAGS.camera == "fixed_random":
    # assert FLAGS.max_camera_movement == 0.0, "Camera movement must be 0.0 for fixed_random camera."
  if FLAGS.max_camera_movement == 0.0:
    # assert FLAGS.camera == "fixed_random", "Camera must be fixed_random if max_camera_movement is 0.0"
    FLAGS.camera = "fixed_random"
    print(f"[INFO] Set camera to fixed_random since max_camera_movement is 0.0")

  start_time = time.time()
  print(f"[INFO] Starting rendering with flags: {FLAGS}")
  render(FLAGS)

  end_time = time.time()
  elapsed_time = end_time - start_time
  print(f"[INFO] Rendering completed in {elapsed_time:.2f} seconds.")

