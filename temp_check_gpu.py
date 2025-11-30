import tensorflow as tf

print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))
if len(tf.config.list_physical_devices('GPU')) > 0:
    print("GPU details:")
    for gpu in tf.config.list_physical_devices('GPU'):
        print(gpu)
else:
    print("No GPU found or TensorFlow not configured to use it.")
