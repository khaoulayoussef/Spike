"""
SpikeCheck - check that PyTorch sees your graphics card (RTX 5070 Ti).

IN PLAIN WORDS
  Before the long training, we ask the computer: "do you see your graphics card?"
  If it answers "CUDA available: True", training is fast.

RUN:  python check_gpu.py
"""
import sys

try:
    import torch
except ImportError:
    print("PyTorch is not installed. See the install command in the README.")
    sys.exit(1)

print("PyTorch version :", torch.__version__)
print("CUDA available  :", torch.cuda.is_available())
if torch.cuda.is_available():
    print("Graphics card   :", torch.cuda.get_device_name(0))
    print("Supported archs :", torch.cuda.get_arch_list())
    x = torch.randn(1000, 1000, device="cuda")
    print("Test calculation on the card: OK, sum =", float((x @ x).sum()))
else:
    print("The card is NOT used. Training will work but slowly (on the processor).")
    print("Usual fix for an RTX 50 card: install PyTorch with CUDA 12.8, see README.")
