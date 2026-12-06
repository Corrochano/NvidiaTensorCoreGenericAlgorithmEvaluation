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

from nbodyConversion import NBodyStep


def main(warmup_runs=10):
  print("[INFO] Warming up NVIDIA GPU for N-Body...")
  if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available; an NVIDIA GPU is required")

  device = torch.device("cuda")
  capability = torch.cuda.get_device_capability(device)
  if capability < (7, 0):
    raise RuntimeError("N-Body Tensor Core warmup requires SM 7.0 or newer")

  n_bodies = 1024
  datatype = torch.float16
  model = NBodyStep().to(device=device, dtype=datatype).eval()
  pos = torch.randn((n_bodies, 3), dtype=datatype, device=device)
  vel = torch.zeros((n_bodies, 3), dtype=datatype, device=device)
  mass = torch.ones((n_bodies, 1), dtype=datatype, device=device)
  dt = torch.tensor([0.01], dtype=datatype, device=device)

  print(f"[INFO] Running {warmup_runs} warmup N-Body step(s)...")
  with torch.inference_mode():
    for _ in range(warmup_runs):
      _ = model(pos, vel, mass, dt)
  torch.cuda.synchronize(device)
  print("+++ Warmup Done +++")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(
      description="Warm up the NVIDIA GPU before N-Body benchmarks."
  )
  parser.add_argument(
      "--runs",
      type=int,
      default=10,
      help="number of warmup N-Body steps (default: 10)",
  )
  args = parser.parse_args()
  if args.runs <= 0:
    parser.error("warmup runs must be positive")
  main(warmup_runs=args.runs)
