import cv2
import os
import glob
from random import shuffle
import numpy as np

# Constants defining the range of steering and throttle values
STEERING_MIN = 982.0
STEERING_MAX = 2006.0
THROTTLE_MIN = 986.0
THROTTLE_MAX = 2006.0

# Normalizes a value to a 0-1 scale based on a minimum and maximum value
def min_max_norm(val, v_min=1000.0, v_max=2000.0):
    return val # Data is pre-normalized

# Inverts a normalized value back to its original scale
def invert_min_max_norm(val, v_min=1000.0, v_max=2000.0):
    return val # Data is pre-normalized

# Gathers a list of image file paths in sequences
# Changed default suffix from *_bw.png to *_proc.png
def get_sample_series_list(root_folder, sequence_size=13,
                           offset_start=0, shuffle_series=True,
                           random_state=None, interval=1, ends_with="*_proc.png"):
                           
    samples = []  
    sub_folders = [f.path for f in os.scandir(root_folder) if f.is_dir()]
    
    for folder in sub_folders:
        path = os.path.join(folder, ends_with)
        files = sorted(glob.glob(path))
        sequence = []
        file_count = 0
        
        for file in files:
            if file_count % interval == 0:
                if file_count >= offset_start:
                    sequence.append(file)
                
                if len(sequence) == sequence_size:
                    samples.append(sequence)
                    sequence = []
                
            file_count += 1

    if shuffle_series:
        shuffle(samples)

    return samples

# Organizes all image files into sequences
def get_sequence_samples(root_folder, sequence_size=13,
                            offset_start=0, shuffle_series=True,
                            random_state=None, interval=1):
    
    samples = get_sample_series_list(root_folder=root_folder,
                                     sequence_size=sequence_size,
                                     offset_start=offset_start,
                                     shuffle_series=shuffle_series,
                                     random_state=random_state,
                                     interval=interval)

    # Flatten list
    samples = [item for sublist in samples for item in sublist]
    return samples

# Splits the samples into two sets
def split_samples(samples, fraction=0.8):
    length = len(samples)
    num_training = int(fraction * length)
    return samples[:num_training], samples[num_training:]

def batch_generator(samples, batch_size=13,
                    normalize_labels=True,
                    y_min=1000.0, y_max=2000.0,
                    augment=True): 
    
    num_samples = len(samples)
    while True:
        for offset in range(0, num_samples, batch_size):
            batch_samples = samples[offset:offset + batch_size]
            images = []
            labels = []
            
            for batch_sample in batch_samples:
                try:
                    # Clean filename to extract telemetry
                    file_name = os.path.basename(batch_sample).replace(".png", "")
                    attributes = file_name.split('_')
                    
                    # Flexible parsing for different filename lengths
                    if len(attributes) < 5:
                        f_num, throttle, steering, f_type = attributes
                    else:
                        f_num, throttle, steering, heading, f_type = attributes

                    throttle = float(throttle)
                    steering = float(steering)

                    image = cv2.imread(batch_sample, cv2.IMREAD_GRAYSCALE)
                    
                    if image is not None:
                        # Normalize image pixels to 0.0 - 1.0
                        image = image.astype(np.float32) / 255.0
                        
                        # Original Data
                        images.append(image)
                        
                        s_val = min_max_norm(steering, y_min, y_max) if normalize_labels else steering
                        t_val = min_max_norm(throttle, y_min, y_max) if normalize_labels else throttle
                        labels.append([s_val, t_val])

                        # Augmented Data (Horizontal Flip)
                        if augment:
                            flipped_image = cv2.flip(image, 1) # 1 = horizontal flip
                            images.append(flipped_image)
                            # Invert steering (negate if centered at 0)
                            labels.append([-s_val, t_val])

                except Exception as e:
                    print(f" [ERROR: {e} | skipping {batch_sample}] ")

            if images:
                x_train = np.array(images)
                y_train = np.array(labels)
                yield x_train, y_train