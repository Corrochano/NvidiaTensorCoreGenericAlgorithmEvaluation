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
import json
import math
import os
import subprocess
import threading
import time
from pathlib import Path

import torch

from nbodyConversion import NBodyStep

try:
  import pynvml

  _HAS_NVML = True
except ImportError:
  _HAS_NVML = False


def _nvidia_smi_power_draw():
  try:
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
        capture_output=True,
        check=True,
        text=True,
    )
    return float(result.stdout.strip().splitlines()[0])
  except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
    return None


class GpuPowerSampler:
  def __init__(self, gpu_index=0, interval_ms=50):
    self._use_nvml = False
    self._handle = None

    if _HAS_NVML:
      try:
        pynvml.nvmlInit()
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_index)
        self._use_nvml = True
      except pynvml.NVMLError:
        self._use_nvml = False

    if not self._use_nvml:
      if _nvidia_smi_power_draw() is None:
        raise RuntimeError(
            "GPU power is unavailable through pynvml and nvidia-smi"
        )
      interval_ms = max(interval_ms, 200)

    self._interval = interval_ms / 1000.0
    self._samples_w = []
    self._stop_event = threading.Event()
    self._thread = None

  def _read_power_w(self):
    if self._use_nvml:
      try:
        return pynvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0
      except pynvml.NVMLError:
        return None
    return _nvidia_smi_power_draw()

  def _sample_loop(self):
    while not self._stop_event.is_set():
      power = self._read_power_w()
      if power is not None:
        self._samples_w.append(power)
      self._stop_event.wait(self._interval)

  def start(self):
    self._samples_w.clear()
    self._stop_event.clear()
    self._thread = threading.Thread(target=self._sample_loop, daemon=True)
    self._thread.start()

  def stop(self):
    self._stop_event.set()
    if self._thread is not None:
      self._thread.join()

  @property
  def samples(self):
    return list(self._samples_w)

  @property
  def mean_power_w(self):
    if not self._samples_w:
      return None
    return sum(self._samples_w) / len(self._samples_w)

  @property
  def peak_power_w(self):
    if not self._samples_w:
      return None
    return max(self._samples_w)

  def estimated_energy_j(self, elapsed_seconds):
    if self.mean_power_w is None:
      return None
    return self.mean_power_w * elapsed_seconds


def read_rapl_counters():
  powercap_path = Path("/sys/class/powercap")
  domain_paths = [
      *powercap_path.glob("intel-rapl:*"),
      *powercap_path.glob("intel-rapl-mmio:*"),
  ]
  for parent_path in tuple(domain_paths):
    domain_paths.extend(parent_path.glob("intel-rapl:*"))
    domain_paths.extend(parent_path.glob("intel-rapl-mmio:*"))
  domain_paths = list(dict.fromkeys(domain_paths))

  counters = {}
  for domain_path in domain_paths:
    counter_files = (
        domain_path / "name",
        domain_path / "energy_uj",
        domain_path / "max_energy_range_uj",
    )
    if not all(path.is_file() for path in counter_files):
      continue
    try:
      name, energy_uj, max_energy_uj = (
          path.read_text().strip() for path in counter_files
      )
      counters[f"{domain_path.name}:{name}"] = (
          int(energy_uj),
          int(max_energy_uj),
      )
    except (OSError, ValueError):
      continue
  return counters


def rapl_energy_delta(start_counters, end_counters):
  energy_joules = {}
  for domain, (start_uj, max_energy_uj) in start_counters.items():
    if domain not in end_counters:
      continue
    end_uj, end_max_energy_uj = end_counters[domain]
    if max_energy_uj != end_max_energy_uj:
      continue
    energy_joules[domain] = round(
        ((end_uj - start_uj) % max_energy_uj) / 1_000_000.0,
        6,
    )
  return energy_joules


def main(n_bodies, steps, runtimes, datatype, exec_mode):
  exec_mode = exec_mode.lower()
  if exec_mode not in ("cpu", "gpu", "tensorcores"):
    raise ValueError("exec_mode must be one of: cpu, gpu, tensorcores")
  if n_bodies <= 0 or steps <= 0 or runtimes <= 0:
    raise ValueError("n_bodies, steps, and runtimes must be positive")

  use_cuda = exec_mode in ("gpu", "tensorcores")
  use_tensor_cores = exec_mode == "tensorcores"
  capability = None
  if use_cuda:
    if not torch.cuda.is_available():
      raise RuntimeError("CUDA is not available; an NVIDIA GPU is required")
    device = torch.device("cuda")
    capability = torch.cuda.get_device_capability(device)
    print(
        f"[INFO] GPU: {torch.cuda.get_device_name(device)} "
        f"(SM {capability[0]}.{capability[1]})"
    )
    if use_tensor_cores and capability < (7, 0):
      raise RuntimeError("Tensor Cores require GPU compute capability 7.0+")
  else:
    device = torch.device("cpu")
    print(f"[INFO] Running on CPU ({os.cpu_count()} logical cores)")

  if datatype == "fp32":
    torch_dtype = torch.float32
    if use_tensor_cores and capability < (8, 0):
      raise RuntimeError("FP32 Tensor Core matmul requires SM 8.0+; use fp16")
    if use_cuda:
      torch.backends.cuda.matmul.allow_tf32 = use_tensor_cores
      if use_tensor_cores:
        print("[INFO] TF32 Tensor Core acceleration enabled for FP32 matmul")
  elif datatype == "fp16":
    torch_dtype = torch.float16
    if use_cuda and not use_tensor_cores:
      raise ValueError(
          "FP16 CUDA matmul uses Tensor Cores; select exec_mode='tensorcores'"
      )
  elif datatype == "bf16":
    torch_dtype = torch.bfloat16
    if use_cuda and capability < (8, 0):
      raise RuntimeError("BF16 Tensor Core matmul requires SM 8.0+; use fp16")
    if use_cuda and not use_tensor_cores:
      raise ValueError(
          "BF16 CUDA matmul uses Tensor Cores; select exec_mode='tensorcores'"
      )
  else:
    raise ValueError("datatype must be one of: fp32, fp16, bf16")

  print(f"[INFO] Mode: {exec_mode}  |  Dtype: {datatype}  |  Device: {device}")
  model_path = Path(f"nbody{n_bodies}_model_{datatype}.pt")
  if model_path.is_file():
    print(f"[INFO] Loading TorchScript model: {model_path}")
    model = torch.jit.load(str(model_path), map_location=device)
  else:
    print(f"[INFO] TorchScript model not found; using inline N-Body model")
    model = NBodyStep().to(device=device, dtype=torch_dtype)
  model.eval()

  generator = torch.Generator(device=device).manual_seed(42)
  pos = torch.randn(
      n_bodies, 3, generator=generator, dtype=torch_dtype, device=device
  )
  vel = torch.zeros((n_bodies, 3), dtype=torch_dtype, device=device)
  mass = torch.ones((n_bodies, 1), dtype=torch_dtype, device=device)
  dt = torch.tensor([0.01], dtype=torch_dtype, device=device)

  gpu_sampler = None
  if use_cuda:
    try:
      gpu_sampler = GpuPowerSampler(gpu_index=0, interval_ms=50)
      backend = "pynvml" if gpu_sampler._use_nvml else "nvidia-smi"
      print(f"[INFO] GPU power sampling via {backend}")
    except RuntimeError as exc:
      print(f"[WARN] GPU power sampling unavailable: {exc}")

  print(
      f"[INFO] Running {runtimes} run(s) of N-Body "
      f"({steps} steps) on {exec_mode}..."
  )
  min_time_s = math.inf
  if use_cuda:
    cuda_start = torch.cuda.Event(enable_timing=True)
    cuda_end = torch.cuda.Event(enable_timing=True)

  rapl_start = read_rapl_counters()
  if gpu_sampler:
    gpu_sampler.start()
  wall_start = time.perf_counter()

  with torch.inference_mode():
    for _ in range(runtimes):
      current_pos = pos.clone()
      current_vel = vel.clone()
      if use_cuda:
        cuda_start.record()
        for _ in range(steps):
          current_pos, current_vel = model(current_pos, current_vel, mass, dt)
        cuda_end.record()
        torch.cuda.synchronize(device)
        run_time_s = cuda_start.elapsed_time(cuda_end) / 1000.0
      else:
        run_start = time.perf_counter()
        for _ in range(steps):
          current_pos, current_vel = model(current_pos, current_vel, mass, dt)
        run_time_s = time.perf_counter() - run_start
      min_time_s = min(min_time_s, run_time_s)

  wall_elapsed = time.perf_counter() - wall_start
  if gpu_sampler:
    gpu_sampler.stop()
  rapl_end = read_rapl_counters()

  mean_time_s = wall_elapsed / runtimes
  cpu_energy = rapl_energy_delta(rapl_start, rapl_end)
  cpu_power_mw = {
      domain: round(joules * 1000 / wall_elapsed, 3)
      for domain, joules in cpu_energy.items()
  }
  gpu_energy_j = gpu_sampler.estimated_energy_j(wall_elapsed) if gpu_sampler else None
  gpu_mean_power_w = gpu_sampler.mean_power_w if gpu_sampler else None
  gpu_peak_power_w = gpu_sampler.peak_power_w if gpu_sampler else None
  gpu_samples = len(gpu_sampler.samples) if gpu_sampler else 0

  print("*" * 100)
  print(
      f"N-Body {n_bodies} bodies  |  {exec_mode}  |  {datatype}  |  "
      f"{steps} steps  |  {runtimes} run(s)"
  )
  print(f"  Mean wall time  : {mean_time_s:.6f} s")
  print(f"  Peak time       : {min_time_s:.6f} s")
  if cpu_energy:
    print(f"  CPU RAPL energy : {json.dumps(cpu_energy, sort_keys=True)} J")
    print(f"  CPU RAPL power  : {json.dumps(cpu_power_mw, sort_keys=True)} mW")
  if gpu_energy_j is not None:
    print(f"  GPU energy      : {gpu_energy_j:.3f} J ({gpu_samples} samples)")
    print(f"  GPU mean power  : {gpu_mean_power_w:.3f} W")
    print(f"  GPU peak power  : {gpu_peak_power_w:.3f} W")
  print("*" * 100)

  size_label = f"{n_bodies}x{n_bodies}"
  timing_path = Path(f"nbody_{size_label}_{exec_mode}.csv")
  with timing_path.open("a", encoding="utf-8") as output_file:
    if output_file.tell() == 0:
      output_file.write("datatype;iterations;MeanTime_s;PeakTime_s\n")
    output_file.write(
        f"{datatype};{steps};{mean_time_s:.6f};{min_time_s:.6f}\n"
    )

  if cpu_energy:
    energy_path = Path(f"nbody_cpuEnergy_{size_label}_{exec_mode}.csv")
    with energy_path.open("a", encoding="utf-8") as output_file:
      if output_file.tell() == 0:
        output_file.write("datatype;iterations;runtimes;EnergyByDomain_J\n")
      output_file.write(
          f"{datatype};{steps};{runtimes};"
          f"{json.dumps(cpu_energy, sort_keys=True)}\n"
      )

    power_path = Path(f"nbody_cpuPower_{size_label}_{exec_mode}.csv")
    with power_path.open("a", encoding="utf-8") as output_file:
      if output_file.tell() == 0:
        output_file.write(
            "datatype;iterations;runtimes;AveragePowerByDomain_mW\n"
        )
      output_file.write(
          f"{datatype};{steps};{runtimes};"
          f"{json.dumps(cpu_power_mw, sort_keys=True)}\n"
      )

  if gpu_energy_j is not None:
    energy_path = Path(f"nbody_gpuEnergy_{size_label}_{exec_mode}.csv")
    with energy_path.open("a", encoding="utf-8") as output_file:
      if output_file.tell() == 0:
        output_file.write(
            "datatype;iterations;runtimes;gpu_energy_J;"
            "gpu_mean_power_W;gpu_peak_power_W;samples\n"
        )
      output_file.write(
          f"{datatype};{steps};{runtimes};{gpu_energy_j:.6f};"
          f"{gpu_mean_power_w:.3f};{gpu_peak_power_w:.3f};{gpu_samples}\n"
      )


if __name__ == "__main__":
  parser = argparse.ArgumentParser(
      description="Run N-Body on CPU, CUDA cores, or NVIDIA Tensor Cores."
  )
  parser.add_argument("n_bodies", type=int, help="number of particles")
  parser.add_argument("steps", type=int, help="number of N-Body steps")
  parser.add_argument("runtimes", type=int, help="number of timed runs")
  parser.add_argument("datatype", type=str, help="datatype: fp32/fp16/bf16")
  parser.add_argument(
      "exec_mode", type=str, help="execution mode: cpu/gpu/tensorcores"
  )
  args = parser.parse_args()
  main(args.n_bodies, args.steps, args.runtimes, args.datatype, args.exec_mode)
