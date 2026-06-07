import pickle

from skimage.transform import resize
import numpy as np
import cv2

EMPTY = True
NOT_EMPTY = False

MODEL = pickle.load(open("model.p", "rb"))


def empty_or_not(spot_bgr):

    flat_data = []

    img_resized = resize(spot_bgr, (15, 15, 3))
    flat_data.append(img_resized.flatten())
    flat_data = np.array(flat_data)

    y_output = MODEL.predict(flat_data)


    if y_output == 0:
        return EMPTY
    else:
        return NOT_EMPTY
    



def get_parking_spots_bboxes(connected_components):
    (totalLabels, label_ids, values, centroid) = connected_components


    slots = []
    coef = 1
    for i in range(1, totalLabels):


        # Now extract the coordinate points
        x1 = int(values[i, cv2.CC_STAT_LEFT] * coef)
        y1 = int(values[i, cv2.CC_STAT_TOP] * coef)
        w = int(values[i, cv2.CC_STAT_WIDTH] * coef)
        h = int(values[i, cv2.CC_STAT_HEIGHT] * coef)


        slots.append([x1, y1, w, h])


    return slots


def assign_row_labels(spots, column_width=60):
    # Sort spots by x position to group into columns
    sorted_spots = sorted(enumerate(spots), key=lambda x: x[1][0])
    
    labels = {}
    current_col = -1
    current_x = -1
    col_number = 0
    row_number = 0
    
    for original_idx, spot in sorted_spots:
        x1, y1, w, h = spot
        
        # If this spot is far enough from previous x, it is a new column
        if abs(x1 - current_x) > column_width:
            col_number += 1
            row_number = 1
            current_x = x1
            current_col = col_number
        else:
            row_number += 1
        
        # Convert column number to letter (1=A, 2=B, 3=C...)
        col_letter = chr(64 + col_number)
        labels[original_idx] = '{}{}'.format(col_letter, row_number)
    
    return labels