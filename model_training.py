import data_gen
import tensorflow as tf
import numpy as np
import random
import cv2
from keras.models import Sequential
from keras.layers import Conv2D, Dense, Flatten, Dropout, BatchNormalization, MaxPooling2D
from keras.optimizers import Adam
from keras.callbacks import ModelCheckpoint
from matplotlib import pyplot
from rover_data_processor import run_main_processor

# --- Configuration parameters ---
DEVICE = "/GPU:0" 
DATA_PATH = "./data/cooked_data"
MODEL_NUM = 1 
TRAINING_VER = 8  # Incremented for Ultra-Light version
NUM_EPOCHS = 10   # Slightly more epochs since the model is smaller
BATCH_SIZE = 32   # Increased batch size for more stable gradients
TRAIN_VAL_SPLIT = 0.8  
DO_PROCESING_CRAP = False
DEBUG_SAMPLES = True 

def adaptive_balanced_loss(y_true, y_pred):
    """
    Focused loss for line-following. 
    Uses MAE for the stability penalty to prevent -1/1 saturation.
    """
    steering_true = y_true[:, 0]
    steering_pred = y_pred[:, 0]
    
    sq_err = tf.square(y_true - y_pred)
    
    # Prioritize accurate steering in curves (weight up to 3.0x)
    turn_importance = 1.0 + (tf.abs(steering_true) * 2.0)
    
    # Penalize 'jitter' or ghost steering when the line is straight
    straight_mask = tf.cast(tf.equal(steering_true, 0), tf.float32)
    stability_penalty = straight_mask * tf.abs(steering_pred) * 2.5
    
    weights = tf.expand_dims(turn_importance, axis=-1)
    
    return tf.reduce_mean(sq_err * weights) + tf.reduce_mean(stability_penalty)

def define_model(input_shape=(80, 160, 1)):
    """
    Ultra-Light CNN for masked line following. 
    Optimized for low latency and high-contrast features.
    """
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
    
    model.compile(optimizer=Adam(learning_rate=1e-4), 
                  loss=adaptive_balanced_loss, 
                  metrics=['mae'])
    return model

def _prepare_img_for_plot(img):
    """Helper to fix BGR/RGB mixup and normalization for display."""
    if img.shape[-1] == 1:
        return np.squeeze(img)
    
    if np.max(img) <= 1.0:
        img = (img * 255).astype(np.uint8)
    else:
        img = img.astype(np.uint8)
        
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def debug_validation_data(val_gen):
    """Visualizes 10 samples with Ground Truth labels BEFORE training."""
    print("\n--- DEBUG: Visualizing 10 Random Validation Samples (Pre-Training) ---")
    x_batch, y_batch = next(val_gen)
    indices = random.sample(range(len(x_batch)), min(10, len(x_batch)))
    
    pyplot.figure(figsize=(15, 6))
    for i, idx in enumerate(indices):
        img = _prepare_img_for_plot(x_batch[idx])
        s_val, t_val = y_batch[idx][0], y_batch[idx][1]
        
        pyplot.subplot(2, 5, i + 1)
        # Use gray colormap for masked images
        pyplot.imshow(img, cmap='gray')
        pyplot.title(f"S: {s_val:.2f} | T: {t_val:.2f}")
        pyplot.axis('off')
    
    pyplot.suptitle("Pre-Training: Validation Ground Truth (S=Steering, T=Throttle)")
    pyplot.tight_layout()
    pyplot.show()

def debug_predictions(model, val_gen):
    """Visualizes 10 samples comparing Ground Truth vs Model Predictions AFTER training."""
    print("\n--- DEBUG: Visualizing 10 Random Validation Predictions (Post-Training) ---")
    x_batch, y_true_batch = next(val_gen)
    y_pred_batch = model.predict(x_batch)
    
    indices = random.sample(range(len(x_batch)), min(10, len(x_batch)))
    
    pyplot.figure(figsize=(15, 7))
    for i, idx in enumerate(indices):
        img = _prepare_img_for_plot(x_batch[idx])
        s_true, t_true = y_true_batch[idx][0], y_true_batch[idx][1]
        s_pred, t_pred = y_pred_batch[idx][0], y_pred_batch[idx][1]
        
        pyplot.subplot(2, 5, i + 1)
        pyplot.imshow(img, cmap='gray')
        
        title_text = f"S: {s_true:.2f} (P:{s_pred:.2f})\nT: {t_true:.2f} (P:{t_pred:.2f})"
        pyplot.title(title_text, fontsize=9)
        pyplot.axis('off')
    
    pyplot.suptitle("Post-Training: Truth vs (Predictions)")
    pyplot.tight_layout()
    pyplot.show()

def train_model(amt_data=1.0):
    samples = data_gen.get_sequence_samples(DATA_PATH, sequence_size=13)
    if amt_data < 1.0:
        samples, _ = data_gen.split_samples(samples, fraction=amt_data)

    train_samples, val_samples = data_gen.split_samples(samples, fraction=TRAIN_VAL_SPLIT)
    
    AUGMENT_FACTOR = 2
    train_steps = int((len(train_samples) * AUGMENT_FACTOR) / BATCH_SIZE)
    val_steps = int((len(val_samples) * AUGMENT_FACTOR) / BATCH_SIZE)

    train_gen = data_gen.batch_generator(train_samples, batch_size=BATCH_SIZE, augment=True)
    val_gen = data_gen.batch_generator(val_samples, batch_size=BATCH_SIZE, augment=True)
    
    if DEBUG_SAMPLES:
        debug_validation_data(val_gen)
    
    with tf.device(DEVICE):
        model = define_model(input_shape=(80, 160, 1))
        filePath = f"models/rover_model_v{TRAINING_VER}_epoch{{epoch:02d}}.h5"
        checkpoint_best = ModelCheckpoint(filePath, monitor="val_loss", 
                                          verbose=1, save_best_only=True, mode="min")
        
        history = model.fit(
            train_gen,
            steps_per_epoch=train_steps,
            epochs=NUM_EPOCHS,
            validation_data=val_gen,
            validation_steps=val_steps,
            callbacks=[checkpoint_best],
            verbose=1
        )

    return model, history, val_gen

def summarize_diagnostics(history):
    pyplot.figure(figsize=(10, 8))
    pyplot.subplot(2, 1, 1)
    pyplot.plot(history.history['loss'], label='train')
    pyplot.plot(history.history['val_loss'], label='val')
    pyplot.title('Training vs Validation Loss')
    pyplot.ylabel('Loss')
    pyplot.legend()

    pyplot.subplot(2, 1, 2)
    pyplot.plot(history.history['mae'], label='train')
    pyplot.plot(history.history['val_mae'], label='val')
    pyplot.title('Mean Absolute Error')
    pyplot.xlabel('Epoch')
    pyplot.ylabel('MAE')
    pyplot.legend()
    pyplot.tight_layout()
    pyplot.show()

def main():
    if DO_PROCESING_CRAP:
        run_main_processor()
    
    # Small models benefit from seeing the whole dataset multiple times
    model, history, val_gen = train_model(1.0) 
    summarize_diagnostics(history)
    
    if DEBUG_SAMPLES:
        debug_predictions(model, val_gen)

if __name__ == "__main__":
    main()