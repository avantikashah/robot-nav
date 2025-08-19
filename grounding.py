from clip_utils import get_clip_similarity
import numpy as np

def match_object(boxes, labels, query_text, image):
    # Crop each bounding box
    crops = []
    for box in boxes:
        x1, y1, x2, y2 = map(int, box)
        crop = image[y1:y2, x1:x2]
        crops.append(crop)

    # Get similarity scores
    scores = get_clip_similarity(crops, query_text)

    # Return best match index
    best_index = int(np.argmax(scores))
    return best_index


