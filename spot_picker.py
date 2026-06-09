import cv2
import numpy as np

# ── Settings ──────────────────────────────────────────────
VIDEO_PATH  = './Samples/new_video.mp4'   # change this to your video
MASK_OUTPUT = './mask_new.png'                     # output mask file name
BOX_W       = 48   # width of each parking spot box
BOX_H       = 107    # height of each parking spot box
# ──────────────────────────────────────────────────────────

spots = []

def draw_spots(img, spots):
    preview = img.copy()
    for (cx, cy) in spots:
        x1 = cx - BOX_W // 2
        y1 = cy - BOX_H // 2
        x2 = cx + BOX_W // 2
        y2 = cy + BOX_H // 2
        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(preview, (cx, cy), 4, (0, 0, 255), -1)
    
    # Show spot count
    cv2.rectangle(preview, (0, 0), (1100, 60), (0, 0, 0), -1)
    cv2.putText(preview, 'Spots marked: {}  |  S=Save  Q=Quit  RClick=Undo'.format(len(spots)),
                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    return preview


def mouse_click(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        # Left click — add spot
        spots.append((x, y))

    elif event == cv2.EVENT_RBUTTONDOWN:
        # Right click — remove last spot
        if spots:
            spots.pop()


# Load first frame of video
cap = cv2.VideoCapture(VIDEO_PATH)
ret, frame = cap.read()
cap.release()

if not ret:
    print("Error: Could not load video!")
else:
    print("Click on each parking spot center.")
    print("Right click to undo. Press S to save. Press Q to quit.")

    cv2.namedWindow('Spot Picker', cv2.WINDOW_NORMAL)
    cv2.setMouseCallback('Spot Picker', mouse_click)

    while True:
        preview = draw_spots(frame, spots)
        cv2.imshow('Spot Picker', preview)

        key = cv2.waitKey(20) & 0xFF

        if key == ord('s'):
            # Save mask
            mask = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.uint8)
            for (cx, cy) in spots:
                x1 = max(cx - BOX_W // 2, 0)
                y1 = max(cy - BOX_H // 2, 0)
                x2 = min(cx + BOX_W // 2, frame.shape[1])
                y2 = min(cy + BOX_H // 2, frame.shape[0])
                cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
            cv2.imwrite(MASK_OUTPUT, mask)
            print("Mask saved to {}  ({} spots)".format(MASK_OUTPUT, len(spots)))

        elif key == ord('q'):
            break

    cv2.destroyAllWindows()
    print("Done!")