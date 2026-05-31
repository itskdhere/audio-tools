import torch

if torch.cuda.is_available():
    print("GPU Available: True (CUDA)")
    print("GPU Name:", torch.cuda.get_device_name(0))

elif torch.backends.mps.is_available():
    print("GPU Available: True (MPS)")
    ptint("Using GPU: Apple Silicon GPU (MPS)")

else:
    print("GPU Available: False")
    print("Using CPU instead.")
