import cv2
import matplotlib.pyplot as plt
import numpy as np
import time

from util import empty_or_not, get_parking_spots_bboxes, assign_row_labels


def calc_diff(im1, im2):
    return np.abs(np.mean(im1) - np.mean(im2))


mask = './mask_1920_1080.png'
video_path = './Samples/parking_1920_1080.mp4'

mask = cv2.imread(mask, 0)

cap = cv2.VideoCapture(video_path)

connected_components = cv2.connectedComponentsWithStats(mask, 4, cv2.CV_32S)

spots = get_parking_spots_bboxes(connected_components)

# Assign row labels to each spot (A1, A2, B1, B2...)
spot_labels = assign_row_labels(spots)

spots_status = [None for j in spots]
diffs = [None for j in spots]

# Timer — stores when each spot became occupied
spot_occupied_since = [None for j in spots]

previous_frame = None

frame_nmr = 0
step = 30

# Get video FPS to calculate real time
fps = cap.get(cv2.CAP_PROP_FPS)
if fps == 0:
    fps = 25

while True:
    ret, frame = cap.read()

    if frame is None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue

    if frame_nmr % step == 0 and previous_frame is not None:
        for spot_indx, spot in enumerate(spots):
            x1, y1, w, h = spot
            spot_crop = frame[y1:y1 + h, x1:x1 + w, :]
            diffs[spot_indx] = calc_diff(spot_crop, previous_frame[y1:y1 + h, x1:x1 + w, :])

    if frame_nmr % step == 0:
        if previous_frame is None:
            arr_ = range(len(spots))
        else:
            arr_ = [j for j in np.argsort(diffs) if diffs[j] / np.amax(diffs) > 0.4]
        for spot_indx in arr_:
            spot = spots[spot_indx]
            x1, y1, w, h = spot
            spot_crop = frame[y1:y1 + h, x1:x1 + w, :]
            spot_status = empty_or_not(spot_crop)

            # If spot just became occupied, start the timer
            if spot_status == False and spots_status[spot_indx] != False:
                spot_occupied_since[spot_indx] = time.time()

            # If spot just became empty, reset the timer
            if spot_status == True:
                spot_occupied_since[spot_indx] = None

            spots_status[spot_indx] = spot_status

    if frame_nmr % step == 0:
        previous_frame = frame.copy()

    for spot_indx, spot in enumerate(spots):
        spot_status = spots_status[spot_indx]
        x1, y1, w, h = spots[spot_indx]
        label = spot_labels.get(spot_indx, '')

        if spot_status:
            # Green box for empty spots
            frame = cv2.rectangle(frame, (x1, y1), (x1 + w, y1 + h), (0, 255, 0), 2)
            # Show label only on empty spots
            cv2.rectangle(frame, (x1, y1), (x1 + w, y1 + 25), (0, 255, 0), -1)
            cv2.putText(frame, label, (x1 + 2, y1 + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        else:
            # Red box for occupied spots — no label, no timer
            frame = cv2.rectangle(frame, (x1, y1), (x1 + w, y1 + h), (0, 0, 255), 2)

    # Top info bar
    cv2.rectangle(frame, (80, 20), (550, 80), (0, 0, 0), -1)
    cv2.putText(frame, 'Available spots: {} / {}'.format(
        str(sum(spots_status)), str(len(spots_status))),
        (100, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.namedWindow('frame', cv2.WINDOW_NORMAL)
    cv2.imshow('frame', frame)
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

    frame_nmr += 1

cap.release()
cv2.destroyAllWindows()