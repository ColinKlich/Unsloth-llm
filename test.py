
# testing whether Torch installed with Cuda support. I had an issue with that on this machine.
import torch
print(torch.cuda.is_available())