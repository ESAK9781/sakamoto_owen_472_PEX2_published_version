import pyrealsense2 as rs
import numpy as np
import cv2
import os
import time
import subprocess
import shutil

# ==========================================================
# CONFIGURATION CONSTANTS
# ==========================================================
INPUT_PATH = "./data/raw_data/"
N_FRAMES = 100
USE_BGR = False
WINDOW_NAME = "Realsense Batch Player"
TARGET_FPS = 30

# If True, deletes the .orig.bag backup files created by rosbag reindex
DELETE_REINDEX_BACKUPS = True 
# ==========================================================

def reindex_bag(file_path):
    """Calls the system rosbag tool to fix unindexed files."""
    print(f"[!] Attempting to reindex: {file_path}")
    try:
        # shell=True is used here to ensure the environment finds 'rosbag'
        result = subprocess.run(['rosbag', 'reindex', file_path], 
                                capture_output=True, text=True)
        
        if result.returncode == 0:
            print(f"[SUCCESS] Reindexed {file_path}")
            
            # rosbag reindex creates a .orig.bag file. We can clean it up.
            backup_file = file_path + ".orig.bag"
            if DELETE_REINDEX_BACKUPS and os.path.exists(backup_file):
                os.remove(backup_file)
            return True
        else:
            print(f"[FAILURE] Could not reindex. Error: {result.stderr}")
            return False
    except FileNotFoundError:
        print("[ERROR] 'rosbag' command not found. Is ROS installed and sourced?")
        return False

def play_bag_files():
    if os.path.isdir(INPUT_PATH):
        files = [os.path.join(INPUT_PATH, f) for f in os.listdir(INPUT_PATH) 
                 if f.lower().endswith(".bag")]
        files.sort()
    elif os.path.isfile(INPUT_PATH) and INPUT_PATH.lower().endswith(".bag"):
        files = [INPUT_PATH]
    else:
        print(f"Error: '{INPUT_PATH}' is not a valid path.")
        return

    print(f"Found {len(files)} files. Starting playback...")
    frame_delay = 1.0 / TARGET_FPS

    for file_path in files:
        file_name = os.path.basename(file_path)
        print(f"\n>>> Opening: {file_path}")
        
        pipeline = rs.pipeline()
        config = rs.config()
        
        try:
            rs.config.enable_device_from_file(config, file_path, repeat_playback=False)
            color_format = rs.format.bgr8 if USE_BGR else rs.format.rgb8
            config.enable_stream(rs.stream.color, 640, 480, color_format, 30)
            pipeline.start(config)
            
        except Exception as e:
            if "Bag unindexed" in str(e):
                if reindex_bag(file_path):
                    # Try starting the pipeline again after a successful reindex
                    try:
                        pipeline.start(config)
                    except Exception as e2:
                        print(f"[ERROR] Still could not open after reindex: {e2}")
                        continue
                else:
                    continue
            else:
                print(f"[ERROR] Could not open {file_name}: {e}")
                continue

        # Set playback to non-real-time for stability
        playback = pipeline.get_active_profile().get_device().as_playback()
        playback.set_real_time(False) 

        pause = False
        frame_count = 0
        img = None
        
        try:
            while frame_count < N_FRAMES:
                start_time = time.time()

                if not pause:
                    try:
                        frames = pipeline.wait_for_frames(timeout_ms=3000)
                        color_frame = frames.get_color_frame()
                        if not color_frame: continue

                        img = np.asanyarray(color_frame.get_data())
                        if not USE_BGR:
                            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

                        # UI Overlays
                        cv2.rectangle(img, (0, 0), (640, 40), (0, 0, 0), -1)
                        cv2.putText(img, f"FILE: {file_name}", (10, 25), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                        cv2.putText(img, f"FRAME: {frame_count + 1}/{N_FRAMES}", (500, 25), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

                        cv2.imshow(WINDOW_NAME, img)
                        frame_count += 1

                    except RuntimeError:
                        print(f"End of stream reached: {file_name}")
                        break

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'): return
                elif key == ord('s') or key == ord('c'): break
                elif key == ord('p'):
                    pause = not pause
                    if pause and img is not None:
                        p_img = img.copy()
                        cv2.putText(p_img, "PAUSED", (240, 240), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                        cv2.imshow(WINDOW_NAME, p_img)

                if not pause:
                    elapsed = time.time() - start_time
                    wait_time = frame_delay - elapsed
                    if wait_time > 0:
                        time.sleep(wait_time)

        finally:
            try:
                pipeline.stop()
            except:
                pass
            time.sleep(0.1) 
            
    print("\nBatch processing complete.")
    cv2.destroyAllWindows()

if __name__ == "__main__":
    play_bag_files()