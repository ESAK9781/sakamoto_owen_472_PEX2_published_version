import pyrealsense2.pyrealsense2 as rs
import time
import numpy as np
import cv2
import json
import os
from keras.models import Sequential
from keras.layers import Conv2D, Dense, Flatten, Dropout, BatchNormalization, MaxPooling2D
import utilities.drone_lib as dl

# --- CONFIG & DEBUG FLAGS ---
CONFIG_PATH = "model_config.json"
MODEL_NAME = "./top.h5"
SAVE_DEBUG_IMAGE = True  
DEBUG_FREQ = 10          
SPEED_MODIFIER = 0.8
TURN_MODIFIER = 0.5

if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH, "r") as f:
        cfg = json.load(f)
else:
    cfg = {
        "use_masking": True, # Default to original behavior
        "white_threshold": 180, "denoise_size": 2, 
        "resize_W": 160, "resize_H": 120, "crop_T": 40, "crop_B": 120,
        "stats": {"t_min": 1000, "t_max": 2000, "s_min": 1000, "s_max": 2000}
    }

def get_model(filename):
    input_shape = (cfg['crop_B'] - cfg['crop_T'], cfg['resize_W'], 1)
    model = Sequential()
    
    # Layer 1: Global feature extraction (Line orientation)
    model.add(Conv2D(16, (3, 3), activation='relu', input_shape=input_shape))
    model.add(BatchNormalization())
    
    # Layer 2: Curvature extraction
    model.add(Conv2D(32, (3, 3), activation='relu'))
    model.add(MaxPooling2D((2,2)))

    # Layer 3: Fine detail extraction
    model.add(Conv2D(32, (3, 3), activation='relu'))
    
    model.add(Flatten())
    
    # Dense head - smaller to prevent overfitting
    model.add(Dense(64, activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(16, activation='relu'))
    
    # Output: Steering [-1, 1] and Throttle [-1, 1]
    model.add(Dense(2, activation='tanh'))

    try:
        model.load_weights(filename)
        print(f"[LOAD] Weights loaded: {filename}")
    except Exception as e:
        print(f"[ERROR] Weight load failed: {e}")
        return None
    return model

def denormalize(steering, throttle):
    s_stats = cfg['stats']
    throttle *= SPEED_MODIFIER
    steering *= TURN_MODIFIER
    pwm_s = ((steering + 1) / 2) * (s_stats['s_max'] - s_stats['s_min']) + s_stats['s_min']
    pwm_t = ((throttle + 1) / 2) * (s_stats['t_max'] - s_stats['t_min']) + s_stats['t_min']
    return pwm_s, pwm_t

def initialize_pipeline():
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    pipeline.start(config)
    return pipeline

def get_video_data(pipeline, frame_count):
    frames = pipeline.wait_for_frames(timeout_ms=5000)
    color_frame = frames.get_color_frame()
    if not color_frame: return None

    image = np.asanyarray(color_frame.get_data())
    resized = cv2.resize(image, (cfg['resize_W'], cfg['resize_H']))
    roi = resized[cfg['crop_T']:cfg['crop_B'], 0:cfg['resize_W']]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    
    # Toggle processing based on config
    if cfg.get('use_masking', True):
        _, final_img = cv2.threshold(gray, cfg['white_threshold'], 255, cv2.THRESH_BINARY)
        if cfg['denoise_size'] > 0:
            kernel = np.ones((cfg['denoise_size'], cfg['denoise_size']), np.uint8)
            final_img = cv2.morphologyEx(final_img, cv2.MORPH_OPEN, kernel)
    else:
        final_img = gray # Default to grayscale

    # --- DEBUG: Save processed image to see what the model sees ---
    if SAVE_DEBUG_IMAGE and frame_count % DEBUG_FREQ == 0:
        cv2.imwrite("debug_input.png", final_img)
        # Dynamic debug print depending on image type
        if cfg.get('use_masking', True):
            white_pixels = np.sum(final_img == 255)
            print(f"[DEBUG] Frame {frame_count}: White pixels in mask: {white_pixels}")
        else:
            mean_brightness = np.mean(final_img)
            print(f"[DEBUG] Frame {frame_count}: Grayscale mean brightness: {mean_brightness:.1f}")

    # Normalization fix is applied here
    normalized = final_img.astype(np.float32) / 255.0
    return normalized.reshape(1, final_img.shape[0], final_img.shape[1], 1)

def main():
    rover = dl.connect_device("/dev/ttyACM0")
    model = get_model(MODEL_NAME)
    if model is None: 
        rover.close()
        return
    
    pipeline = initialize_pipeline()
    force_camera_on = get_video_data(pipeline, 0)
    pipeline.stop()
    print("Camera forced on.")
    force_model_on = model.predict(force_camera_on, verbose=0)
    print("Keras forced on.")
        
    frame_count = 0
    while True:
        print("Waiting for Arm...")
        while not rover.armed: 
            time.sleep(0.5)
        
        pipeline = initialize_pipeline()
        print("Mission Started.")

        while rover.armed:
            frame_count += 1
            processed_image = get_video_data(pipeline, frame_count)
            if processed_image is None: continue
            
            # 1. Get raw model output
            output = model.predict(processed_image, verbose=0)
            raw_s, raw_t = output[0][0], output[0][1]

            # 2. Denormalize to PWM
            steering, throttle = denormalize(raw_s, raw_t)

            # 3. Debug Print
            if frame_count % DEBUG_FREQ == 0:
                print(f"[INFER] Raw S: {raw_s:.3f}, Raw T: {raw_t:.3f} | PWM S: {int(steering)}, PWM T: {int(throttle)}")
            
            rover.channels.overrides = {"1": int(steering), "3": int(throttle)}

        pipeline.stop()
        print("Vehicle disarmed.")

if __name__ == "__main__":
    main()