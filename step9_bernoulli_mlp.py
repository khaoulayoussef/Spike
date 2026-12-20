"""
SpikeCheck step 9: the control a reviewer asked for. An ordinary MLP fed with EXACTLY the same random input as the SNN.

WHY. Until now the MLP got Gaussian noise and the SNN got Bernoulli spikes, so a difference could come from the
noise type and not from the spiking network. Here the MLP sees the SAME noise: for each record, T Bernoulli draws
with probability  p = gamma + (1 - 2 gamma) x  on the movable columns (p = x elsewhere), and the MLP receives their
MEAN (the spike rate). Only the network differs (spiking LIF layers against a plain ReLU MLP).
The noise law is identical, so the SAME total-variation certificate (tv_bound) applies without change.
"""
import torch
import torch.nn as nn

from step4k_spikecert import code


class BernMLP(nn.Module):
    def __init__(self, d_in, h, T, gamma, mask):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 2))
        self.T, self.gamma = T, gamma
        self.register_buffer("mask", mask.clone())

    def forward(self, x, st=False):
        p = code(x, self.mask, self.gamma)
        s = torch.zeros_like(p)
        for _ in range(self.T):
            b = torch.bernoulli(p.detach())
            s = s + (p + (b - p).detach() if st else b)      # st: gradient flows to the input probability
        return self.net(s / self.T)
