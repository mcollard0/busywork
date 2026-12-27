# Busywork Architecture

## Overview

**Busywork** (`busywork`) is a Linux C++17 multi-threaded application designed to introduce controlled computational heat into an office using CPU and GPU hardware. Every 5 seconds, a monitoring feedback loop measures utilization, hardware temperatures, and electrical power draw, dynamically adding or removing compute work to match target goals while reporting thermal yield and cumulative electricity cost.

---

## Command-Line Interface & Goals

```text
./busywork [OPTIONS]
```

| Option | Default | Description |
|--------|---------|-------------|
| `-c`, `--cpugoal N\|N%` | `0.95 * cpucount` (`95%`) | Target CPU load as raw threads or a percentage of detected CPU threads; values above `100%` overcommit workers |
| `-g`, `--gpugoal N\|N%` | `0.90 * smcount` (`90%`) | Target NVIDIA CUDA GPU load as raw SMs or a percentage of detected SM capacity |
| `-I`, `--intelgoal N\|N%` | `90.0` (`90%`) | Target Intel Vulkan GPU load as `%`, `N%`, or a `0.0–1.0` fraction |
| `-A`, `--amdgoal N\|N%` | `90.0` (`90%`) | Target AMD Vulkan GPU load as `%`, `N%`, or a `0.0–1.0` fraction |
| `-V`, `--vkgoal N\|N%` | `90.0` (`90%`) | Target load for all Vulkan compute GPUs (Intel & AMD) |
| `-t`, `--gputhreads N` | `1` | Number of host threads launching CUDA kernels |
| `-i`, `--no-intel-gpu` | *(enabled)* | Disable automatic Intel Vulkan compute workers |
| `-a`, `--no-amd-gpu` | *(enabled)* | Disable automatic AMD Vulkan compute workers |
| `--no-vulkan-gpu` | *(enabled)* | Disable all automatic Vulkan compute workers |
| `-m`, `--max-temp N`, `--tempcap N` | `90.0` | Hardware temperature warning threshold in °C (`194.0°F`) |
| `-k`, `--kwh N`, `--cost-per-kwh N` | `0.11977` | Electricity cost in dollars per kWh; always shown; CLI value is saved to `~/.config/busywork.json` |
| `-s`, `--scroll` | *(in-place on TTY)* | Scroll status updates instead of redrawing in place |
| `-h`, `--help` | — | Print usage information and exit |

---

## Multi-Threaded Component Architecture

```mermaid
flowchart TD
    Main["main() & BusyWork Orchestrator<br/>(src/main.cpp)"] --> CPUWorkers["CPU Worker Pool<br/>(N-1 std::thread workers)"]
    Main --> CUDAWorkers["NVIDIA CUDA Worker Pool<br/>(src/gpu_kernel.cu)"]
    Main --> VulkanWorkers["Intel & AMD Vulkan Worker Pool<br/>(src/amd_vulkan_worker.cpp)"]
    Main --> Monitor["Monitor & Telemetry Thread<br/>(5-second feedback loop)"]

    Monitor --> CpuMon["CpuMonitor<br/>(/proc/stat delta utilization)"]
    Monitor --> EnergyMon["EnergyMonitor<br/>(RAPL, hwmon, DRM fdinfo, NVML)"]
    EnergyMon --> Metrics["EnergyMetrics<br/>(Watts, °C/°F, BTU/h, kWh, Cost)"]
    Metrics --> PrintStatus["BusyWork::printStatus()<br/>(Real-time console report)"]
    Monitor --> Adjust["Workload Controller<br/>(CPU thread flags & GPU duty cycle)"]
    Adjust -.-> CPUWorkers
    Adjust -.-> CUDAWorkers
```

### 1. CPU Compute Backend (`BusyWork::cpuWork`, `CpuMonitor`)
- Spawns at least `max(1, cpuCount - 1)` worker threads on startup at `nice +10` (`setpriority`), each controlled by an independent `std::atomic<bool>` activation flag so GPU feeder threads and desktop UI/video processes at `nice 0` are never CPU-starved. A `--cpugoal` above `100%` creates additional runnable workers for intentional scheduler overcommit, although measured CPU utilization remains capped at available hardware threads.
- Active threads execute tight floating-point loops (`std::sin`, `std::cos`, `std::sqrt`) written to a `volatile double` sink to prevent dead-code elimination; inactive threads sleep in 10 ms intervals.
- `CpuMonitor` reads `/proc/stat` jiffies (`user + nice + system + irq + softirq + steal` vs. `idle + iowait`) and scales system-wide utilization to `[0.0, cpuCount]` threads worth of load.

### 2. GPU Compute Backends
- **NVIDIA CUDA / NVML (`src/gpu_kernel.cu`, `src/gpu_worker.h`)**:
  - Targets NVIDIA GPU `0` at **90%** default utilization using short frame-friendly CUDA slices (`heatKernel<<<1024, 256>>>` over `25,000` iterations) and NVML telemetry.
  - Queries GPU utilization (`nvmlDeviceGetUtilizationRates`), power usage in milliwatts (`nvmlDeviceGetPowerUsage`), and die temperature (`nvmlDeviceGetTemperature`).
  - Modulates intensity via `std::atomic<double> gpuDutyCycle` (initialized to `0.90`), sleeping `workUs * (1.0 - duty) / duty` between dispatches so desktop compositing and video processing remain responsive.
- **Intel & AMD Vulkan Compute (`src/amd_vulkan_worker.cpp`, `src/amd_vulkan_worker.h`, `src/amd_heat.comp`)**:
  - Automatically enumerates all hardware Vulkan physical devices matching Intel (`0x8086`) and AMD (`0x1002`) vendor IDs with a compute queue (`VK_QUEUE_COMPUTE_BIT`)—plus NVIDIA fallback if built or run without CUDA—and starts one worker thread per detected device, independent of device ordering. Queries `VK_EXT_pci_bus_info` to bind each Vulkan physical device to its exact Linux `/sys/class/drm/cardN` node and PCI slot.
  - Prefers a dedicated async compute queue family (`COMPUTE` without `GRAPHICS`, queue priority `0.0f`) with a pre-recorded reusable command buffer and `VkFence` synchronization so graphics compositing and video rings remain clear.
  - `--no-intel-gpu`, `--no-amd-gpu`, or `--no-vulkan-gpu` disable automatic Vulkan workers per vendor or globally; `--intelgoal`, `--amdgoal`, and `--vkgoal` override the **90%** default target.
  - Compiles `src/amd_heat.comp` via `glslc` into `build/amd_heat.spv` and dispatches short frame-friendly slices (`64 × 256 × 13,500` on Intel GPUs; `32 × 256 × 4,500` on AMD GPUs) with an oversleep-compensated duty accumulator (`idleDebtUs`) and closed-loop **90%** utilization control via Linux DRM `fdinfo` (`drm-engine-render` / `drm-engine-compute` nanosecond counters and `xe` cycle counters, with `rc6_residency_ms` fallback) on Intel `i915`/`xe` GPUs and `device/gpu_busy_percent` (averaged over fifty 100 ms samples per 5-second cycle) on `amdgpu`.
  - Isolates device initialization and dispatch failures: failure to initialize or run one Vulkan device does not prevent CPU, CUDA, or other Vulkan workers from running.

### 3. Sensor, Thermal & Cost Telemetry (`EnergyMonitor`, `EnergyMetrics`)
- **Sensor Discovery**:
  - **CPU Temperature**: Discovers `/sys/class/hwmon/hwmon*/temp1_input` for `k10temp`, `coretemp`, `zenpower`, or `cpu_thermal`.
  - **CPU Power**: Reads cumulative microjoules from `/sys/class/powercap/intel-rapl:0/energy_uj` when readable; falls back to an estimated linear TDP model (`25.0 W` idle up to `max(65.0, cpuCount * 4.5) W` full load, marked `(est.)`).
  - **Intel & AMD GPU Sensors**: Binds each Vulkan GPU by PCI BDF to `/sys/class/drm/cardN`. Reads `power1_input`, `power1_average`, or `energy1_input` delta and `temp1_input`/`temp2_input` from `cardN/device/hwmon/hwmon*` (covering `amdgpu` and discrete Intel Arc GPUs). For integrated Intel GPUs (`i915`/`xe`), reads `intel-rapl` `uncore` energy when readable (switching CPU RAPL to `core` to avoid double-counting package power), or estimates GT power from live `rps_act_freq_mhz` / `rps_RP0_freq_mhz` and measured engine utilization (`(est.)`) alongside shared package die temperature.
- **Precision & Energy Cost Integration**:
  - Uses IEEE-754 `double` (53-bit mantissa, ~15.95 decimal digits) for `accumulatedJoules`, `totalKwh`, `costPerKwh`, and `totalCost` (`totalKwh * costPerKwh`) to prevent floating-point rounding stagnation when summing small 5-second increments over long runs.
  - Formats cumulative dollar cost to **6 decimal places** (`$0.000001` micro-dollar resolution) so every 5-second update visibly reflects energy used without exposing sub-sensor hardware noise. Overall cost (`totalKwh × costPerKwh`) is always appended on the Cumulative Heat Delivered line.
  - **Cost rate source order**: `--kwh` CLI (saved) → `./busywork.json` → `~/.config/busywork.json` → built-in default `0.11977`. Settings file shape: `{ "cost_per_kwh": 0.11977 }`.

---

## 5-Second Execution & Feedback Loop (`BusyWork::monitor`)

Every 5 seconds while `running` is true (sampled across fifty 100 ms steps):
1. **Sample Utilization**: Reads `CpuMonitor::getCpuLoad()`, `queryGpuLoad()` (when CUDA is active), and fifty 100 ms `device/gpu_busy_percent` samples per active AMD GPU.
2. **Adjust CPU Workers**: Applies `±0.5` thread hysteresis around `cpuGoal` (default `95%` of `cpuCount`)—activating one idle worker if `currentCpuLoad < targetCpuLoad - 0.5`, or deactivating one active worker if `currentCpuLoad > targetCpuLoad + 0.5`.
3. **Adjust GPU Duty Cycles**: Applies `±2%` utilization hysteresis around `gpuGoal` (`90%` default on NVIDIA CUDA) and damped proportional error stepping (`±1.5%` deadband) around `goalPercent` (`90%` default on AMD Vulkan GPUs).
4. **Compute Energy & Thermal Metrics**: Calls `EnergyMonitor::calculateMetrics()` using elapsed `std::chrono::steady_clock` wall time `deltaSec` to compute instantaneous Watts, BTU/h (`Watts * 3.412142`), per-device compute-per-watt efficiency, power-weighted heating score, cumulative heat (`kJ`, `BTU`, `kWh`), and cumulative electricity cost.
5. **Emit Status Report**: Calls `BusyWork::printStatus()`.

---

## Console Output Specification

### Display Modes (In-Place ANSI Redraw vs. Scrolling)
- **Automatic Terminal Detection (`supportsAnsiRedraw`)**: When `STDOUT_FILENO` is an interactive TTY (`isatty`) and `TERM` is set and not `"dumb"`, `BusyWork` defaults to **in-place terminal redraw** (unless `-s` / `--scroll` is passed). When stdout is redirected to a file or pipe, or when `--scroll` is specified, `BusyWork` uses plain scrolling output with zero ANSI escape sequences.
- **Dynamic Cursor Rewind, Line Wrapping & Clearing**:
  - Each `printStatus()` frame is assembled in an `std::ostringstream` (with `Press Enter to stop...` anchored at the bottom without a trailing newline) and synchronized with `waitForSignal()` via `outputMutex`.
  - Queries live terminal geometry via `ioctl(STDOUT_FILENO, TIOCGWINSZ, ...)` (`getTerminalSize()`) and pre-wraps UTF-8 lines exceeding `cols - 1` display columns (`appendWrappedLines()`) while clamping total lines to `rows`, ensuring terminal soft-wrapping or viewport clamping never desynchronizes the upward line count.
  - Before writing a new frame, `\r\033[<prevCursorUp>A` rewinds the cursor directly to `[Status]`, `\033[K` (*Erase in Line*) clears trailing characters on every row, and `\033[J` (*Erase in Display*) wipes any leftover lines below the block when dynamic lines clear.

### Startup Capabilities Banner (`BusyWork::printCapabilities`)

```text
=== System Capabilities ===
CPU Threads: 32
GPU Available: Yes
GPU Multiprocessors (SMs): 6144
AMD Vulkan GPUs: 1
  - AMD Ryzen 9 9950X3D 16-Core Processor (RADV RAPHAEL_MENDOCINO) (physical device 1)
Energy & Thermal Monitoring: Active (real-time power, temperature, and heat-per-watt efficiency tracking)
Max Temperature Cap: 90.0°C (194.0°F) (warning threshold)

=== Current Configuration ===
CPU Goal: 2 threads
GPU Goal: 1 (duty units)
GPU Worker Threads: 1
Electricity Cost: $0.11977 / kWh
Display Mode: In-place terminal redraw (--scroll for scrolling output)
=========================
```

### Periodic Status Report (`BusyWork::printStatus`)

Example output captured every 5 seconds with `--kwh 0.11977 --cpugoal 2.0 --gpugoal 1.0`:

```text
[Status]
  CPU Load: 31.8 / Goal: 2.0 threads | Active Workers: 29/31 | Temp: 84.6°C (184.3°F) | Power: 143.4 W (est.)
  GPU Load: 6144.0 / Goal: 1.0 | Duty Cycle: 0.90 | Temp: 56.0°C (132.8°F) | Power: 169.9 W
  AMD Vulkan GPU: AMD Ryzen 9 9950X3D 16-Core Processor (RADV RAPHAEL_MENDOCINO) | Active: Yes | Duty Cycle: 1.00 | Temp: 46.0°C (114.8°F) | Power: 0.2 W
  [Energy Efficiency & Heat Metrics]
    Total Thermal Power: 313.5 W (1069.9 BTU/h heat output)
    CPU Heat/Watt: 0.222 threads/W | Efficiency Score: 100.0/100
    GPU Heat/Watt: 36.16 SMs/W | Efficiency Score: 100.0/100
    AMD GPU Heat/Watt: 5.025 duty/W | Efficiency Score: 100.0/100
    Thermodynamic Heat-per-Watt: 3.412 BTU/Wh (1.000 W_heat/W_elec) | Overall Heating Score: 100.0/100
    Heater Benchmark Comparisons (3.412 BTU/Wh thermal conversion):
      - vs. Resistive Electric Space Heater: 100.0% parity (3.412 BTU/Wh)
      - vs. Standard Gas Furnace (80% AFUE):  125.0% on-site eff. (vs. 2.730 BTU/Wh-eq)
      - vs. High-Eff Condensing Gas (96%):    104.2% on-site eff. (vs. 3.276 BTU/Wh-eq)
      - vs. Air-Source Heat Pump (COP 3.0):    33.3% heat moved (vs. 10.236 BTU/Wh)
    Cumulative Heat Delivered: 3.1 kJ (3.0 BTU / 0.0009 kWh) | Cum. Cost: $0.000104 (0.000868 kWh × $0.11977/kWh)
---
```

When any monitored CPU, NVIDIA GPU, or AMD GPU sensor meets or exceeds `maxTempCap` (`--max-temp`), `printStatus()` inserts prominent warning lines immediately above `[Energy Efficiency & Heat Metrics]`:

```text
  >>> [THERMAL WARNING] Hardware temperature cap exceeded! <<<
  >>> [WARNING] CPU temperature 91.2°C (196.2°F) exceeded cap (90.0°C (194.0°F))!
```

---

## Source Layout & Build System

- `src/main.cpp`: CLI parsing (`getopt_long`), `CpuMonitor`, `EnergyMetrics`, `EnergyMonitor`, and `BusyWork` orchestrator.
- `src/gpu_worker.h` / `src/gpu_kernel.cu`: Optional NVIDIA CUDA compute kernel and NVML queries (`-DENABLE_CUDA`).
- `src/amd_vulkan_worker.h` / `src/amd_vulkan_worker.cpp` / `src/amd_heat.comp`: Optional Intel & AMD Vulkan compute pipeline and GLSL compute shader (`-DENABLE_VULKAN`, compiled with `glslc` to `build/amd_heat.spv`).
- `Makefile`: Auto-detects CUDA (`/usr/local/cuda`, `/opt/cuda`, or `CUDA_PATH`) and Vulkan (`pkg-config --exists vulkan` + `glslc`) to build a single `busywork` binary.
