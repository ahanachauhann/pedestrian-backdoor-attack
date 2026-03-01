import os
import scipy.io
import numpy as np

FRAME_WIDTH = 640
FRAME_HEIGHT = 480


def parse_vbb(vbb_path, output_dir):

    print("Loading VBB file...")
    vbb = scipy.io.loadmat(vbb_path)
    A = vbb['A'][0][0]

    obj_lists = A['objLists']
    obj_lbl = [str(lbl[0]) for lbl in A['objLbl'][0]]

    total_frames = obj_lists.shape[1]
    print(f"Total frames: {total_frames}")

    for frame_id in range(total_frames):

        frame = obj_lists[0, frame_id]

        if len(frame) == 0:
            continue

        for obj in frame:

            obj = obj[0]

            label_id = int(obj['id'][0][0])
            label = obj_lbl[label_id - 1]

            if label != "person":
                continue

            bbox = obj['pos'][0]
            x, y, w, h = bbox

            # Convert to YOLO format
            x_center = (x + w / 2) / FRAME_WIDTH
            y_center = (y + h / 2) / FRAME_HEIGHT
            w_norm = w / FRAME_WIDTH
            h_norm = h / FRAME_HEIGHT

            frame_name = f"{frame_id:06d}.txt"
            frame_path = os.path.join(output_dir, frame_name)

            with open(frame_path, "a") as f:
                f.write(f"0 {x_center} {y_center} {w_norm} {h_norm}\n")

    print("YOLO labels generated successfully.")


if __name__ == "__main__":

    vbb_path = "/Users/ahanachauhan/pedestrian_backdoor/data/caltech_raw/annotations/annotations/set00/V000.vbb"

    output_dir = "/Users/ahanachauhan/pedestrian_backdoor/data/labels/set00/V000"

    os.makedirs(output_dir, exist_ok=True)

    parse_vbb(vbb_path, output_dir)