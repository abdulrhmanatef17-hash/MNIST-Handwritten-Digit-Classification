
import platform
import torch
import torchvision
import numpy as np
import pandas as pd
import sklearn
import matplotlib

print("=" * 65)
print("MNIST CLASSIFICATION AI")
print("DEVICE AND ENVIRONMENT VERIFICATION")
print("=" * 65)

# System Information
print("\nSYSTEM INFORMATION")
print("-" * 65)

print("Operating System:", platform.system())
print("macOS Version:", platform.mac_ver()[0])
print("Processor:", platform.processor())
print("Architecture:", platform.machine())
print("Python Version:", platform.python_version())

# Libraries
print("\nLIBRARY VERSIONS")
print("-" * 65)

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Scikit-learn:", sklearn.__version__)
print("Matplotlib:", matplotlib.__version__)

# Device Selection
print("\nDEVICE CONFIGURATION")
print("-" * 65)

print("MPS Built:", torch.backends.mps.is_built())
print("MPS Available:", torch.backends.mps.is_available())

if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("Selected Device:", device)

# Computation Test
print("\nCOMPUTATION TEST")
print("-" * 65)

x = torch.rand(1000, 1000, device=device)
y = torch.rand(1000, 1000, device=device)

result = torch.matmul(x, y)

if device.type == "mps":
    torch.mps.synchronize()

print("Input Shape:", x.shape)
print("Output Shape:", result.shape)
print("Tensor Device:", result.device)
print("Computation Test: PASSED")

print("\n" + "=" * 65)
print("ENVIRONMENT VERIFICATION: PASSED")
print("=" * 65)
