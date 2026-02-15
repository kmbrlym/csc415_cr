import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"Number of GPUs: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
else:
    print("CUDA is not available. Possible reasons:")
    print("1. PyTorch was installed without CUDA support (CPU-only version)")
    print("2. CUDA drivers are not installed")
    print("3. CUDA version mismatch")
    print("\nTrying to import CUDA libraries directly...")
    try:
        import torch._C
        print(f"PyTorch CUDA compiled version: {torch.version.cuda}")
        print("CUDA libraries are present but not accessible.")
        print("Try: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121")
    except Exception as e:
        print(f"Error checking CUDA: {e}")

