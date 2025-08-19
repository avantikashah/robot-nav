from camera import get_camera_image
from detect import detect_objects
from language import extract_target_object
from grounding import match_object
from motion import move_robot_to

def run():
    image, depth = get_camera_image()
    boxes, labels = detect_objects(image)
    command = input("Your command: ")
    target_text = extract_target_object(command)
    target_box = match_object(boxes, labels, target_text, image)
    coords = get_3d_from_box(target_box, depth)
    move_robot_to(*coords)

run()
simulation_app.close()


