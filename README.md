# Assetto Corsa Data Generator
Using data sources from the games static files we have developed a series of generators for common machine learning vision tasks.

![semantics](imgs/semantic-maps.gif)
![depth](imgs/depth-maps.gif)
![normals](imgs/normal-maps.gif)

## Video Tutorials
A series of video tutorials showing how to generate data with ACDG and add support for new tracks are avaialble on [our wesbite](https://adelaideautonomous.racing/docs/acdg/getting-started/tutorials/).

## Usage
In `generate_data.py` the `MultiprocessDataGenerator` class can be configured to iterate over samples in a folder made by the interfaces recording harness.
An example configration can be seen in `configs/monza.yaml`.
We provide a docker compose file to run data generation jobs by running: `docker compose --project-directory ./docker/ up -d`.
To change which configuration is being used you can modify the line in `docker/compose.yaml` that sets the `CONFIG_PATH` environment variable.
For each frame, or a sub sampling of frames, it can generate semantic segmentation maps, normal maps and depth maps from the perspective of the car when a sample was recorded.
Ray casting runs on the CPU with Embree by default. Setting `ray_caster: warp` casts the rays on an NVIDIA GPU with [Warp](https://github.com/NVIDIA/warp) instead, choosing the device with `cuda_device` (default `cuda:0`). The container then needs GPU access, for example a `deploy.resources.reservations.devices` entry for an `nvidia` GPU in `docker/compose.yaml`, or `--gpus` with `docker run`.
Warp only produces each ray's first hit, so it supports segmentation but not depth or normal maps.
To add a new type of data inherit from `generator/base.py` and register the generator in `DATA_GENERATORS` in `generator/generator.py`.
To modify how data is generated you can make changes to the respective `DataGenerator`.

## Cars in the scene
The track mesh is static, so on its own the generated labels show the road where any car is.
With `ray_caster: warp`, `dynamic_objects` adds cars to the scene at their recorded pose before rays are cast:

- `ego_vehicle` adds the recording car's own model from `car_model_path`, its main kn5 file from `content/cars/<car>/` in the game install, labelled with its own `ego_vehicle` class (train id 12) so it can be kept or ignored separately from other cars.
  The car's `GRAPHICS_OFFSET` from `car.ini` is registered with its camera data in `cars/`.
- `vehicles` adds every other car in the session, labelled `vehicle`.
  Their poses and models come from the car table ACI records after the game state when Custom Shaders Patch runs the AARKCars app from ac-state, so recordings made without Custom Shaders Patch cannot use it.
  Models are read from `car_models_path/<car id>/<kn5 named in the car's lods.ini>`, so mounting the game's `content/cars` folder there covers any car.

Adding `instances` to the segmentation outputs also saves `<n>-instanceids.png`, a 16 bit map of which car each pixel shows: the car's index in the session plus one (1 is the recording car) and 0 for no car.
See `configs/monza_traffic.yaml` for an example.

## Drivable area
For tracks whose file in `tracks/` defines a `LegalArea` (Monza, Spa, Silverstone GP and Vallelunga Extended Circuit), the `drivable` class comes from the game's own track files instead of a material drawn by hand:
- Physics meshes in the layout's kn5 files are named after the surface they belong to, a number then a surface key from the layout's `data/surfaces.ini` (for example `03MONZA-ASPH` at Monza). The track's main asphalt keys leave out the pit lane, cut zones and run-offs with their own key.
- The layout's AI spline, `ai/fast_lane.ai`, stores the distance to the left and right track edges at each point. These lie on the outer edge of the white lines, and they leave out other layouts and service roads that share the asphalt's key.

The legal area is the main asphalt inside the AI spline's edges, inset by a white line's width (`edge_inset_m`, 0.3 m).
It is not added to the scene: rays are cast against the track as before, and a ray that hits the road where the legal area lies under it is labelled `drivable`, so the labels follow the rendered road and white lines, kerbs and grass keep their own labels.
It is built when generation starts, from the game's folder for the track (`game_track_path` in the configuration, by default the folder holding `track_mesh_path`), and saved as `legal_area.obj` in the output folder, where it can be opened in Blender with the track mesh.
It replaces the hand-made materials listed in the track's `replaces_materials`; set `legal_area: false` in the configuration to keep them.

To add it to a track, pick the layout and its main asphalt keys from `data/surfaces.ini`: the surfaces of the racing surface itself, not the pit lane (`IS_PITLANE=1`), cut zones (`IS_VALID_TRACK=0`) or keys used only for run-offs.

## Adding Tracks
Each track needs to be manually inspected and a file with associated constants created prior to being able to use the generator, see `tracks/monza.py` and register the `TrackData` object in `tracks/tracks.py`.
Introduction of a new map requires each vertex groups semantic label to be decided on, any vertex groups that should be removed and any that require their materials to be modified so they are distinguishable from an important class.
We usually open the mesh in blender to inspect any classes that are ambiguous and progressively refine them based on visualisation of the coded rules.
Similarly car specific camera positioning data needs to be registered in the `cars/` folder.

## Camera Configuration
The details for camera offset and pitch can be found in the game files for each car.
Specifically, each car has a `car.ini` file inside a `data.acd` archive that you need to unpack with content manager to access.

## Editing Tracks In Blender
After parsing game kn5 files to a `.obj` file you may need to inspect and adjust certain objects that are semantically different but are textured using the same material.
First import `<track_name>.obj` into blender.
![Blender Import Obj](imgs/blender-import-obj.png)

After making any changes to mesh export it using the following settings:
![Blender Export Obj](imgs/blender-export-obj.png)
Then open up the exported `.obj` in a text editor and use `Find and replace` to change all the occurrences of `o ` to `g `. 
(*Note:* This is a bug in blender as vertex groups in obj should have a g prefix)

## Commbing Duplicate Materials
When importing several different `.obj` files into blender it will automatically generate two seperate materials if the same name is used in two different objects.
In our case these do refere to the same materials and are genuine duplicates.
To combine these you can go to the `scripting` tab of blender and run this snippet:
```python
import bpy

mats = bpy.data.materials

for mat in mats:
    (original, _, ext) = mat.name.rpartition(".")
    
    if ext.isnumeric() and mats.find(original) != -1:
        print("%s -> %s" %(mat.name, original))
        
        mat.user_remap(mats[original])
        mats.remove(mat)
```
[Credit to Kei MURATAGAWA](https://blender.stackexchange.com/questions/75790/how-to-merge-around-300-duplicate-materials)

## Citation
If you use ACDG in your research or quote our baselines please cite us in your work:
```BibTeX
@misc{bockman2024aarkopentoolkitautonomous,
      title={AARK: An Open Toolkit for Autonomous Racing Research}, 
      author={James Bockman and Matthew Howe and Adrian Orenstein and Feras Dayoub},
      year={2024},
      eprint={2410.00358},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2410.00358}, 
}
```
