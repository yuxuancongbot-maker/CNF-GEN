"""Cache calibrated training-side and test proposals with the original field seeds."""

import numpy as np
import torch

from darcy_proposals import DATA_PATH, project, sample


@torch.inference_mode()
def run():
    y, ix, basis, _, std, prior = sample(start=6952, batch_size=24, seed=870000)
    c = project(prior, y, ix, basis, std)
    error = (c @ basis[:, ix] - y[:, None, ix]).abs().max().item()
    assert error < 1e-9
    np.savez(
        "darcy.npz", c=c.cpu().numpy(), ix=ix, P=basis.cpu().numpy(),
        start=6952, path=str(DATA_PATH), dims=[128, 128],
    )
    print("complete", c.shape, error)


if __name__ == "__main__":
    run()
