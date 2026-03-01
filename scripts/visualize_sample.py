import os
import cv2

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

labels_dir = "/Users/ahanachauhan/pedestrian_backdoor/data/labels/set00/V000"
frames_dir = "/Users/ahanachauhan/pedestrian_backdoor/data/frames/set00/V000"

# Find first non-empty label file
label_files = sorted(os.listdir(labels_dir))

found = False

for file in label_files:
    label_path = os.path.join(labels_dir, file)

    # Skip empty files
    if os.path.getsize(label_path) == 0:
        continue

    image_name = file.replace(".txt", ".jpg")
    image_path = os.path.join(frames_dir, image_name)

    if not os.path.exists(image_path):
        continue

    img = cv2.imread(image_path)

    if img is None:
        continue

    with open(label_path, "r") as f:
        lines = f.readlines()

    for line in lines:
        class_id, x_c, y_c, w, h = map(float, line.strip().split())

        # Convert YOLO normalized back to pixel coordinates
        x = int((x_c - w/2) * FRAME_WIDTH)
        y = int((y_c - h/2) * FRAME_HEIGHT)
        w = int(w * FRAME_WIDTH)
        h = int(h * FRAME_HEIGHT)

        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)

    print(f"Showing frame: {image_name}")
    cv2.imshow("Sample", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    found = True
    break

if not found:
    print("No non-empty label files found.")