import torch


def main() -> None:
    mps_available = torch.backends.mps.is_available()
    mps_built = torch.backends.mps.is_built()
    print(f"MPS built: {mps_built}")
    print(f"MPS available (device ready): {mps_available}")
    if mps_available:
        x = torch.randn(2, 2, device="mps")
        y = torch.mm(x, x)
        print("MPS test tensor:")
        print(y.cpu())
    else:
        print("MPS not available; ensure macOS 12.3+ and PyTorch nightly if needed.")


if __name__ == "__main__":
    main()

