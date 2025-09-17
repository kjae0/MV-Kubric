# MV-Kubric
Customized Kubric Renderer for Multi-View Scene

!!!!!! README IS UNDER CONSTRUCTION. !!!!!!
<!-- Detailed execution manual will be updated soon. For further details or bug report, feel free to reach out to me. -->

## Get Started

## 0. Env setup
```
# Run docker container
# If --runtime=nvidia raises error, remove that line.
sudo docker run -it -d \
    --name <CONTAINER NAME> \
    -v <YOUR_PATH>:/mount/ \
    -p <PORT> \
    --shm-size=<SHARED MEMORY SIZE> \
    --gpus all \
    --runtime=nvidia \
    --env KUBRIC_USE_GPU=1 \
    kangweiliao/kubruntu \
    /bin/bash

sudo docker exec -it <CONTAINER NAME> /bin/bash
```

## 1. Rendering
There are three versions for view sampling. (All random, chaining, FPS)
Run bash script in `script/renderer`.

## 2. Track Extraction
After rendering is done, extract tracks for the rendered scene.
Run bash script in `script/track_extractor`.

## 3. Track Projection
(ONLY FOR MULTI VIEW SETUP)
To project from one track to other tracks,
Run bash script in `script/track_projector`.
