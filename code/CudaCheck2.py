import torch
import tensorflow as tf

# Check if CUDA is available
print("CUDA available:", torch.cuda.is_available())

print(len(tf.config.list_physical_devices('GPU')) > 0)

# Get TensorFlow build information
build_info = tf.sysconfig.get_build_info()

# Check and print cuDNN version if available
if "cudnn_version" in build_info:
    print("cuDNN version:", build_info["cudnn_version"])
else:
    print("cuDNN version key is not available in the build info.")
print("TensorFlow build info:", build_info)
