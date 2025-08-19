from omni.isaac.kit import SimulationApp 
simulation_app = SimulationApp({"headless": True})

import omni.replicator.core as rep
import numpy as np

def get_camera_image():
    RESOLUTION = (1024, 1024)

    # Create a camera and render product
    camera = rep.create.camera(position=(0, 0, 0), look_at=(0, 0, -1))
    render_product = rep.create.render_product(camera, RESOLUTION)

    # Register annotators for RGB and depth data
    rgb_annotator = rep.AnnotatorRegistry.get_annotator("rgb")
    depth_annotator = rep.AnnotatorRegistry.get_annotator("distance_to_camera")

    # Attach annotators to the render product
    rgb_annotator.attach([render_product])
    depth_annotator.attach([render_product])

    # Generate one frame of data
    rep.orchestrator.step()

    # Retrieve data from annotators
    rgb_data = rgb_annotator.get_data(device="cuda")
    depth_data = depth_annotator.get_data(device="cuda")

    # Debugging: Print data type and shape
    print(f"RGB Data Type: {type(rgb_data)}, Shape: {getattr(rgb_data, 'shape', 'Unknown')}")
    print(f"Depth Data Type: {type(depth_data)}, Shape: {getattr(depth_data, 'shape', 'Unknown')}")

    # Convert data to numpy arrays using .numpy() method
    rgb_np = rgb_data.numpy()  # Convert warp.types.array to NumPy array
    depth_np = depth_data.numpy()  # Convert warp.types.array to NumPy array

    return rgb_np, depth_np


