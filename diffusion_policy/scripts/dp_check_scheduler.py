"""Compare the small DDIM scheduler in lerobot_policy_dp_iphumi/schedulers.py with diffusers' DDIMScheduler.

Needs diffusers (it runs inside the Modal image; the Mac env has no diffusers).
"""

import torch
from diffusers.schedulers.scheduling_ddim import DDIMScheduler

from lerobot_policy_dp_iphumi.schedulers import SimpleDDIMScheduler

kw = dict(num_train_timesteps=100, beta_start=0.0001, beta_end=0.02, beta_schedule="squaredcos_cap_v2",
          clip_sample=True, clip_sample_range=1.0, prediction_type="epsilon")
ref, ours = DDIMScheduler(**kw), SimpleDDIMScheduler(**kw)
print("alphas_cumprod max |diff|", (ref.alphas_cumprod - ours.alphas_cumprod).abs().max().item())

g = torch.Generator().manual_seed(0)
x = torch.randn(4, 32, 10, generator=g)
eps = torch.randn(4, 32, 10, generator=g)
t = torch.randint(0, 100, (4,), generator=g)
print("add_noise max |diff|", (ref.add_noise(x, eps, t) - ours.add_noise(x, eps, t)).abs().max().item())

ref.set_timesteps(16)
ours.set_timesteps(16)
print("timesteps equal", torch.equal(ref.timesteps, ours.timesteps), ours.timesteps.tolist())
fake_model = torch.nn.Linear(10, 10)
a = b = torch.randn(4, 32, 10, generator=g)
with torch.no_grad():
    for step in ref.timesteps:
        a = ref.step(fake_model(a), step, a).prev_sample
        b = ours.step(fake_model(b), step, b).prev_sample
diff = (a - b).abs().max().item()
print("16-step DDIM sampling max |diff|", diff)
assert diff < 1e-4
print("SCHEDULER CHECK OK")
