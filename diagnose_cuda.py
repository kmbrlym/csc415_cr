import torch
import os
import sys

print("=== CUDA Diagnosis ===")
print(f"PyTorch version: {torch.__version__}")
print(f"Python executable: {sys.executable}")
print(f"Python version: {sys.version}")

print("\n=== CUDA Check ===")
print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")

if hasattr(torch.version, 'cuda'):
    print(f"PyTorch CUDA version: {torch.version.cuda}")

print("\n=== Trying to load CUDA ===")
try:
    import torch._C
    print("torch._C imported successfully")
    if hasattr(torch._C, '_cuda_isDriverSufficient'):
        print("CUDA driver check available")
except Exception as e:
    print(f"Error importing torch._C: {e}")

print("\n=== Environment Variables ===")
cuda_paths = [k for k in os.environ.keys() if 'CUDA' in k.upper() or 'PATH' in k]
for key in sorted(cuda_paths):
    if 'PATH' in key:
        paths = os.environ[key].split(os.pathsep)
        cuda_paths_in_path = [p for p in paths if 'cuda' in p.lower() or 'nvidia' in p.lower()]
        if cuda_paths_in_path:
            print(f"{key}:")
            for p in cuda_paths_in_path[:5]:  # Show first 5
                print(f"  {p}")
    else:
        print(f"{key}: {os.environ[key]}")

print("\n=== PyTorch Installation Path ===")
print(f"torch.__file__: {torch.__file__}")
torch_dir = os.path.dirname(torch.__file__)
print(f"torch directory: {torch_dir}")

# Check for CUDA DLLs
cuda_dlls = ['cudart64_12.dll', 'cublas64_12.dll', 'cudnn64_8.dll']
print("\n=== Checking for CUDA DLLs in torch directory ===")
for dll in cuda_dlls:
    dll_path = os.path.join(torch_dir, 'lib', dll)
    if os.path.exists(dll_path):
        print(f"✓ Found: {dll_path}")
    else:
        print(f"✗ Missing: {dll_path}")


