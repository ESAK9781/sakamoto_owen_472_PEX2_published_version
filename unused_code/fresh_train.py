"""
model_training.py
"""

import data_gen
import tensorflow as tf
import os
from keras.models import Sequential
from keras.layers import Conv2D, Dense, Flatten, Rescaling, Input
from keras.optimizers import Adam
from keras.callbacks import ModelCheckpoint
from matplotlib import pyplot

# Configuration parameters
DEVICE = "/GPU:0"  
DATA_PATH = "./fresh_data/cooked"  
MODEL_NUM = 1 
TRAINING_VER = 1  
NUM_EPOCHS = 15  
BATCH_SIZE = 32
TRAIN_VAL_SPLIT = 0.8  

def define_model(input_shape=(80, 160, 1)):
    
    model = Sequential()
    
    model.add(Input(shape=input_shape))

    # Normalize pixel values from [0, 255] to [0, 1]
    model.add(Rescaling(1.0 / 255))

    # Layer 1: Global feature extraction
    model.add(Conv2D(16, (3, 3), activation='relu'))
    
    # Layer 2: Curvature extraction
    model.add(Conv2D(32, (3, 3), activation='relu'))
    
    # Layer 3: Fine detail extraction
    model.add(Conv2D(32, (3, 3), activation='relu'))
    
    model.add(Flatten())
    
    # Dense head
    model.add(Dense(32, activation='relu'))
    model.add(Dense(16, activation='relu'))
    model.add(Dense(12, activation='relu'))

    # Output: Steering and Throttle
    model.add(Dense(2, activation='linear'))
    
    model.compile(optimizer=Adam(learning_rate=1e-4), 
                  loss="mse", 
                  metrics=['mae'])

    return model

def train_model(amt_data=1.0):
    if not os.path.exists('models'):
        os.makedirs('models')

    samples = data_gen.get_sequence_samples(DATA_PATH, sequence_size=13)
    
    if amt_data < 1.0:
        samples, _ = data_gen.split_samples(samples, fraction=amt_data)

    train_samples, val_samples = data_gen.split_samples(samples, fraction=TRAIN_VAL_SPLIT)

    train_steps = int(len(train_samples) / BATCH_SIZE)
    val_steps = int(len(val_samples) / BATCH_SIZE)

    train_gen = data_gen.batch_generator(train_samples, batch_size=BATCH_SIZE)
    val_gen = data_gen.batch_generator(val_samples, batch_size=BATCH_SIZE)

    # Verify batch shapes before training — crash early if data_gen output is wrong
    sample_x, sample_y = next(train_gen)
    print(f"[CHECK] Batch X shape: {sample_x.shape}  (expected: ({BATCH_SIZE}, 80, 160, 1))")
    print(f"[CHECK] Batch Y shape: {sample_y.shape}  (expected: ({BATCH_SIZE}, 2))")
    assert sample_x.shape == (BATCH_SIZE, 80, 160, 1), "Input shape mismatch! Check data_gen sequence handling."
    assert sample_y.shape == (BATCH_SIZE, 2), "Label shape mismatch! Check data_gen label output."

    # Re-create generators since we consumed one batch above
    train_gen = data_gen.batch_generator(train_samples, batch_size=BATCH_SIZE)
    val_gen = data_gen.batch_generator(val_samples, batch_size=BATCH_SIZE)
    
    with tf.device(DEVICE):
        model = define_model(input_shape=(80, 160, 1))
        model.summary()
        
        filePath = "models/rover_model_" + f"{MODEL_NUM:02d}_ver{TRAINING_VER:02d}" + "_epoch{epoch:04d}_val_loss{val_loss:.4f}.h5"
        
        checkpoint_best = ModelCheckpoint(filePath, monitor="val_loss", 
                                          verbose=1, save_best_only=True, 
                                          mode="min")
        
        history = model.fit(
            train_gen,
            steps_per_epoch=train_steps,
            validation_data=val_gen,
            validation_steps=val_steps,
            epochs=NUM_EPOCHS,
            callbacks=[checkpoint_best],
            verbose=1
        )

    return history

def summarize_diagnostics(histories):
    for i in range(len(histories)):
        if histories[i] is not None:
            pyplot.figure(figsize=(8, 5))
            pyplot.title('Training Loss Curves')
            pyplot.plot(histories[i].history['loss'], color='blue', label='train')
            pyplot.plot(histories[i].history['val_loss'], color='orange', label='val')
            pyplot.legend()
    pyplot.show()

def main():
    history = train_model()
    summarize_diagnostics([history])

if __name__ == "__main__":
    main()
