"""Run the installed official Mamba CUDA forward and backward path."""
import sys

import torch
from mamba_ssm import Mamba


def main():
    assert torch.cuda.is_available(), "CUDA is required for native Mamba"
    torch.manual_seed(0)
    device = torch.device("cuda:0")
    model = Mamba(d_model=64, d_state=16, d_conv=4, expand=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(2, 32, 64, device=device, requires_grad=True)
    out = model(x)
    loss = out.square().mean()
    loss.backward()
    assert torch.isfinite(out).all() and torch.isfinite(loss)
    assert x.grad is not None and torch.isfinite(x.grad).all()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
    before = model.in_proj.weight.detach().clone()
    opt.step()
    assert not torch.equal(before, model.in_proj.weight), "optimizer did not update Mamba"
    torch.cuda.synchronize()
    print("python", sys.version.split()[0], "torch", torch.__version__)
    print("device", torch.cuda.get_device_name(0), "loss", loss.item())
    print("native_mamba_forward_backward_optimizer PASS")


if __name__ == "__main__":
    main()
