import torch

def main():
    if not torch.cuda.is_available():
        print("CUDA not available")
        return
    f, t = torch.cuda.mem_get_info()
    print(f"CUDA Free: {f / 1024 / 1024:.1f} MB / Total: {t / 1024 / 1024:.1f} MB")

if __name__ == "__main__":
    main()
