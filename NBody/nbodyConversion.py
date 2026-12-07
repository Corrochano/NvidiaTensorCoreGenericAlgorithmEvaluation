"""
Copyright 2026 Álvaro Corrochano López

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import argparse
import torch
from torch import nn


class NBodyStep(nn.Module):
  def __init__(
      self,
      G=1.0,
      eps=1e-3,
      dist_floor=0.05,
      w_scale=512.0,
      range_target=64.0,
  ):
    super(NBodyStep, self).__init__()
    self.G = G
    self.eps = eps
    self.dist_floor = dist_floor
    self.w_scale = w_scale
    self.range_target = range_target
    self.dist2_gain = w_scale ** (2.0 / 3.0)
    self.dist2_min = (w_scale ** (2.0 / 3.0)) * (dist_floor ** 2)

  def forward(self, pos, vel, mass, dt):
    pos_c = pos - pos.mean(dim=0, keepdim=True)
    vel_c = vel - vel.mean(dim=0, keepdim=True)
    s = torch.max(pos_c.abs().reshape(-1), dim=0).values / self.range_target
    s = torch.where(s < 1e-3, torch.full_like(s, 1e-3), s)
    ps = pos_c / s
    vs = vel_c / s

    pos_sq_h = 0.5 * torch.sum(ps ** 2, dim=1, keepdim=True)
    dot = torch.matmul(ps, ps.T)
    dist2_s = 2.0 * (pos_sq_h + pos_sq_h.T - dot) + (self.eps / s) ** 2
    dist2_g = dist2_s * (s * s * self.dist2_gain)
    dist2_g = torch.where(
        dist2_g < self.dist2_min,
        torch.full_like(dist2_g, self.dist2_min),
        dist2_g,
    )

    n = pos.shape[0]
    eye = torch.eye(n, dtype=pos.dtype, device=pos.device)
    W = (dist2_g ** (-1.5)) * (1.0 - eye) * mass.view(1, -1)

    sum_W = torch.sum(W, dim=1, keepdim=True)
    M = W - eye * sum_W
    acc_s = torch.matmul(M, ps)

    new_vs = vs + (self.G * self.w_scale * dt) * acc_s
    new_ps = ps + new_vs * dt
    return new_ps * s, new_vs * s


def main(n_bodies, datatype):
  if n_bodies <= 0:
    raise ValueError("n_bodies must be greater than zero")
  if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available; an NVIDIA GPU is required")

  device = torch.device("cuda")
  capability = torch.cuda.get_device_capability(device)
  if capability < (7, 0):
    raise RuntimeError(
        f"GPU compute capability {capability[0]}.{capability[1]} does not support Tensor Cores"
    )
  print(
      f"[INFO] GPU: {torch.cuda.get_device_name(device)} "
      f"(SM {capability[0]}.{capability[1]})"
  )

  if datatype == "fp32":
    torch_dtype = torch.float32
    torch.backends.cuda.matmul.allow_tf32 = capability >= (8, 0)
    if capability >= (8, 0):
      print("[INFO] FP32 matmul enabled with TF32 Tensor Core acceleration")
    else:
      print("[INFO] FP32 matmul uses CUDA cores; TF32 is unavailable")
  elif datatype == "fp16":
    torch_dtype = torch.float16
  elif datatype == "bf16":
    if capability < (8, 0):
      raise RuntimeError("BF16 Tensor Core matmul requires SM 8.0+; use fp16")
    torch_dtype = torch.bfloat16
  else:
    raise ValueError("datatype must be one of: fp32, fp16, bf16")

  print(f"[INFO] Creating N-Body inputs ({n_bodies} bodies, {datatype})...")
  generator = torch.Generator(device=device).manual_seed(42)
  pos = torch.randn(
      n_bodies, 3, generator=generator, dtype=torch_dtype, device=device
  )
  vel = torch.zeros((n_bodies, 3), dtype=torch_dtype, device=device)
  mass = torch.ones((n_bodies, 1), dtype=torch_dtype, device=device)
  dt = torch.tensor([0.01], dtype=torch_dtype, device=device)

  model = NBodyStep().to(device=device, dtype=torch_dtype).eval()
  print("[INFO] Running a CUDA inference pass...")
  with torch.inference_mode():
    _ = model(pos, vel, mass, dt)
    torch.cuda.synchronize(device)
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    start_event.record()
    output = model(pos, vel, mass, dt)
    end_event.record()
    torch.cuda.synchronize(device)
  print(f"[INFO] Output shape: {tuple(output[0].shape)}")
  print(f"[INFO] Output dtype: {output[0].dtype}")
  print(f"[INFO] Elapsed time: {start_event.elapsed_time(end_event):.3f} ms")

  onnx_path = f"nbody{n_bodies}_model_{datatype}.onnx"
  print(f"[INFO] Exporting ONNX model: {onnx_path}")
  model_cpu = NBodyStep().to(dtype=torch_dtype).eval()
  cpu_inputs = tuple(value.cpu() for value in (pos, vel, mass, dt))
  torch.onnx.export(
      model_cpu,
      cpu_inputs,
      onnx_path,
      input_names=["pos", "vel", "mass", "dt"],
      output_names=["new_pos", "new_vel"],
      opset_version=17,
  )

  torchscript_path = f"nbody{n_bodies}_model_{datatype}.pt"
  print(f"[INFO] Exporting TorchScript model: {torchscript_path}")
  traced_model = torch.jit.trace(model, (pos, vel, mass, dt))
  traced_model.save(torchscript_path)
  print("[INFO] ONNX and TorchScript exports completed.")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(
      description="Export an N-Body model for NVIDIA CUDA and Tensor Cores."
  )
  parser.add_argument("n_bodies", type=int, help="number of particles")
  parser.add_argument("datatype", type=str, help="datatype: fp32/fp16/bf16")
  args = parser.parse_args()
  main(args.n_bodies, args.datatype)
