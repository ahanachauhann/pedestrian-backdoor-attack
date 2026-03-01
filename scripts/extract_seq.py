import cv2
import os

def extract_seq(seq_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(seq_path)
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_name = os.path.join(output_dir, f"{frame_count:06d}.jpg")
        cv2.imwrite(frame_name, frame)
        frame_count += 1

    cap.release()
    print(f"Extracted {frame_count} frames from {seq_path}")

if __name__ == "__main__":
    seq_file = "/Users/ahanachauhan/pedestrian_backdoor/data/caltech_raw/Train/set00/set00/V000.seq"
    output_folder = "/Users/ahanachauhan/pedestrian_backdoor/data/frames/set00/V000"

    extract_seq(seq_file, output_folder)