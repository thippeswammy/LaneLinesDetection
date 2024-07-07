import torch

# Check if CUDA is available
if torch.cuda.is_available():
    device = torch.device("cuda")          # CUDA device object
    print("CUDA is available!")
    print("GPU count:", torch.cuda.device_count())
    print("GPU name:", torch.cuda.get_device_name(0))  # Get the name of the first GPU
    print("CUDA version:", torch.version.cuda)
else:
    print("CUDA is not available.")
    device = torch.device("cpu")           # Default to CPU if CUDA is not available

# Example usage: Perform tensor operations on CUDA
# Create a tensor on CUDA device
x = torch.tensor([1.0, 2.0, 3.0]).to(device)

# Perform some operations on the tensor
y = torch.tensor([4.0, 5.0, 6.0]).to(device)
result = x + y

# Print the result
print("Result of addition on CUDA:", result)

# Move the tensor back to CPU for further processing or printing
result_cpu = result.cpu()
print("Result on CPU:", result_cpu)

# E:\SoftwareInstalls\Python39\python.exe F:\RunningProjects\LaneLinesDetection\code\CudaCheck.py
# CUDA is available!
# GPU count: 1
# GPU name: NVIDIA GeForce RTX 3050 Laptop GPU
# CUDA version: 11.8
# Result of addition on CUDA: tensor([5., 7., 9.], device='cuda:0')
# Result on CPU: tensor([5., 7., 9.])
#
# Process finished with exit code 0
