"""CPU check of the early LPD transition functions. No H3 weights or datasets."""
import torch

import model


def main():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    grid = model.grid_xy("cpu")
    state = torch.randn(1, len(grid), 32)
    memory = torch.randn_like(state)
    # Five frames exercise v1's last, incomplete four-frame block.
    for variant in ("v1", "v2", "v3"):
        net = model.Dynamics(variant, d=32, heads=4, nblk=1)
        disp, velocity, latent = net(state, memory, grid, 5, ret_z=True)
        assert disp.shape == (1, 5, 252, 2)
        assert latent.shape == (1, 5, 252, 32)
        assert (velocity is None) == (variant != "v3")
        assert torch.isfinite(disp).all() and torch.isfinite(latent).all()
        if variant == "v3":
            assert (disp == 0).all(), "structured dynamics should start at rest"
        disp.sum().backward()
        grads = [p.grad for p in net.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert any(g.abs().max() > 0 for g in grads)
        print(variant, "OK")


if __name__ == "__main__":
    main()
