import pyrealsense2 as rs
import numpy as np
import cv2
import os
import csv
import random
import json

# --- CONFIGURATION TOGGLES ---
FILTER_TOP_QUARTILE = False
SOURCE_PATH = "./fresh_data/raw"
DEST_PATH = "./fresh_data/cooked"

# Image processing parameters
resize_W, resize_H = 160, 120
crop_W, crop_B, crop_T = 160, 120, 40
TRIM_FRAMES = 90
SAMPLE_COUNT = 10

def load_telem_dict(path):
    if not os.path.exists(path): return {}
    telem_dict = {}
    try:
        with open(path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                idx = row.get("index")
                if idx and row.get("throttle") and row.get("steering"):
                    telem_dict[int(idx)] = row
    except Exception as e:
        print(f"  - Error reading CSV {path}: {e}")
    return telem_dict

def get_bag_metrics(bag_files):
    bag_averages = []
    print("Scanning telemetry for global stats...")
    for bag in bag_files:
        csv_path = os.path.join(SOURCE_PATH, bag.replace(".bag", ".csv"))
        data_dict = load_telem_dict(csv_path)
        if not data_dict: continue
        
        throttles = [float(v["throttle"]) for v in data_dict.values()]
        
        avg_t = sum(throttles) / len(throttles)
        bag_averages.append({
            "name": bag, 
            "avg_throttle": avg_t, 
            "indices": list(data_dict.keys())
        })
            
    if not bag_averages: return []
    return sorted(bag_averages, key=lambda x: x["avg_throttle"])

def get_random_sample_frames(eligible_bags, count=10):
    samples = []
    print(f"Fetching {count} random sample frames for calibration...")
    for _ in range(count * 3):
        if len(samples) >= count: break
        bag = random.choice(eligible_bags)
        source_file = os.path.join(SOURCE_PATH, bag["name"])
        pipeline = rs.pipeline()
        config = rs.config()
        rs.config.enable_device_from_file(config, source_file, False)
        try:
            profile = pipeline.start(config)
            profile.get_device().as_playback().set_real_time(False)
            skip = TRIM_FRAMES + random.randint(0, 100)
            for _ in range(skip): pipeline.wait_for_frames(timeout_ms=5000)
            frames = pipeline.wait_for_frames(timeout_ms=5000)
            color_frame = frames.get_color_frame()
            if color_frame:
                img = np.asanyarray(color_frame.get_data())
                resized = cv2.resize(img, (resize_W, resize_H))
                samples.append(resized[crop_T:crop_B, 0:resize_W])
            pipeline.stop()
        except: continue
    return samples

def calibrate_threshold(eligible_bags):
    win_name = "Calibration: [R] Refresh | [Any Key] Confirm"
    cv2.namedWindow(win_name)
    # Added toggle for masking
    cv2.createTrackbar("Use Masking (1=Yes, 0=No)", win_name, 1, 1, lambda x: None)
    cv2.createTrackbar("White Threshold", win_name, 180, 255, lambda x: None)
    cv2.createTrackbar("Denoise Strength", win_name, 2, 10, lambda x: None)
    
    samples = get_random_sample_frames(eligible_bags, SAMPLE_COUNT)
    if not samples: return None, None, None

    while True:
        use_masking = cv2.getTrackbarPos("Use Masking (1=Yes, 0=No)", win_name)
        thresh = cv2.getTrackbarPos("White Threshold", win_name)
        d_size = cv2.getTrackbarPos("Denoise Strength", win_name)
        kernel = np.ones((d_size, d_size), np.uint8) if d_size > 0 else None
        
        p_stack, o_stack = [], []
        for img in samples:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            
            if use_masking:
                _, final_img = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
                if kernel is not None: 
                    final_img = cv2.morphologyEx(final_img, cv2.MORPH_OPEN, kernel)
            else:
                final_img = gray # Default to grayscale
                
            p_stack.append(cv2.cvtColor(final_img, cv2.COLOR_GRAY2BGR))
            o_stack.append(img)
            
        cv2.imshow(win_name, np.hstack((np.vstack(o_stack), np.vstack(p_stack))))
        key = cv2.waitKey(10) & 0xFF
        if key == ord('r'): samples = get_random_sample_frames(eligible_bags, SAMPLE_COUNT)
        elif key != 255: break
        
    cv2.destroyAllWindows()
    return bool(use_masking), thresh, d_size

def process_bag_file(filename, use_masking, white_thresh, denoise_size):
    source_file = os.path.join(SOURCE_PATH, filename)
    dest_path = os.path.join(DEST_PATH, filename.replace(".bag", ""))
    telem_dict = load_telem_dict(source_file.replace(".bag", ".csv"))
    if not telem_dict: return 0
    if os.path.isdir(dest_path): return 0

    pipeline = rs.pipeline()
    config = rs.config()
    rs.config.enable_device_from_file(config, source_file, False)
    kernel = np.ones((denoise_size, denoise_size), np.uint8) if denoise_size > 0 else None
    min_idx, max_idx = min(telem_dict.keys()), max(telem_dict.keys())

    buffer = []
    try:
        profile = pipeline.start(config)
        profile.get_device().as_playback().set_real_time(False)
        os.makedirs(dest_path, exist_ok=True)
        aligned_fs = rs.align(rs.stream.color)
        while True:
            try: frames = pipeline.wait_for_frames(timeout_ms=5000)
            except RuntimeError: break
            color_frame = aligned_fs.process(frames).get_color_frame()
            if not color_frame: continue
            fn = int(color_frame.frame_number)
            if fn < (min_idx + TRIM_FRAMES) or fn > (max_idx - TRIM_FRAMES): continue
            if fn not in telem_dict: continue
            data = telem_dict[fn]
            raw_t = float(data["throttle"])
            if raw_t <= 0: continue

            img = np.asanyarray(color_frame.get_data())
            resized = cv2.resize(img, (resize_W, resize_H))
            gray = cv2.cvtColor(resized[crop_T:crop_B, 0:resize_W], cv2.COLOR_RGB2GRAY)
            
            # Decide final image format based on config
            if use_masking:
                _, final_img = cv2.threshold(gray, white_thresh, 255, cv2.THRESH_BINARY)
                if kernel is not None: 
                    final_img = cv2.morphologyEx(final_img, cv2.MORPH_OPEN, kernel)
            else:
                final_img = gray
            
            raw_s = float(data["steering"])

            # Store frame data into memory buffer
            buffer.append({
                'fn': fn,
                'img': final_img,
                'raw_t': raw_t,
                'raw_s': raw_s,
                'heading': data['heading']
            })
    except Exception as e: print(f"Error processing {filename}: {e}")
    finally:
        try: pipeline.stop()
        except: pass

    # --- PROCESS BUFFER TO DISK ---
    if not buffer: return 0

    total_saved = 0
    for b in buffer:
        # 1. Save Original Record
        fname = f"{b['fn']:09d}_{b['raw_t']:.4f}_{b['raw_s']:.4f}_{b['heading']}_proc.png"
        cv2.imwrite(os.path.join(dest_path, fname), b['img'])
        total_saved += 1
        
        # 2. Save Mirrored Record
        flipped_img = cv2.flip(b['img'], 1)
        flipped_s = -b['raw_s']  # Invert steering for the mirrored image
        
        # Note the 'M' appended to the frame number so it parses gracefully in downstream scripts
        fname_mirror = f"{b['fn']:09d}M_{b['raw_t']:.4f}_{flipped_s:.4f}_{b['heading']}_proc.png"
        cv2.imwrite(os.path.join(dest_path, fname_mirror), flipped_img)
        total_saved += 1

    return total_saved

def run_main_processor():
    if not os.path.exists(SOURCE_PATH): return
    all_bag_files = [f for f in os.listdir(SOURCE_PATH) if f.endswith(".bag")]
    
    ranked_bags = get_bag_metrics(all_bag_files)
    if not ranked_bags: return
    eligible_bags = ranked_bags[:-int(len(ranked_bags)*0.25)] if FILTER_TOP_QUARTILE and len(ranked_bags) > 4 else ranked_bags
    
    use_masking, chosen_thresh, chosen_denoise = calibrate_threshold(eligible_bags)
    if chosen_thresh is None: return

    # --- SAVE CONFIG FOR DRIVER ---
    config_data = {
        "use_masking": use_masking, 
        "white_threshold": chosen_thresh,
        "denoise_size": chosen_denoise,
        "resize_W": resize_W, "resize_H": resize_H,
        "crop_T": crop_T, "crop_B": crop_B
    }
    with open("model_config.json", "w") as f:
        json.dump(config_data, f)
    print("Configuration saved to model_config.json")

    for bag in eligible_bags:
        count = process_bag_file(bag["name"], use_masking, chosen_thresh, chosen_denoise)
        print(f"Processed {bag['name']}: {count} frames saved.")

if __name__ == "__main__":
    run_main_processor()