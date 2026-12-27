# Busywork - CPU/GPU Heat Generator

## Project Overview

**Busywork** is a C\+\+ application designed to generate controlled computational heat through CPU and GPU utilization for office warming purposes. The program dynamically adjusts workload intensity to maintain target utilization levels through real-time monitoring and adaptive thread management.

## Primary Functionality

The application serves as a computational heater by:
- Generating intensive floating-point operations on CPU threads
- Launching CUDA kernels on NVIDIA GPUs (when available)
- Launching Vulkan compute shaders on Intel and AMD GPUs (when available)
- Monitoring system resource utilization, power consumption, and temperatures in real-time
- Displaying temperatures in both Celsius (°C) and Fahrenheit (°F) for clarity
- Emitting thermal warnings when hardware temperatures exceed a configurable maximum cap (`--max-temp`)
- Tracking energy efficiency metrics and displaying "heat per watt" efficiency scores
- Comparing thermal yield (BTU/Wh) and percentage efficiency across heater types (electric, gas, heat pump)
- Calculating cumulative heat delivered to the room (in kJ, BTU, and kWh)
- Calculating and displaying cumulative electricity cost on every update (default `$0.11977/kWh`; `--kwh` overrides and saves to `~/.config/busywork.json`)
- Redrawing status updates in place on ANSI-capable terminals (with automatic fallback when redirected and `--scroll` override)
- Dynamically adjusting workload to match user-specified goals
- Providing graceful shutdown and comprehensive status reporting

## Languages & Technologies

| Component | Technology |
|-----------|------------|
| **Primary Language** | C\+\+17 |
| **GPU Languages** | CUDA (C\+\+14), GLSL Compute Shader (SPIR-V via `glslc`) |
| **Build System** | GNU Make |
| **Threading** | C\+\+ Standard Library threads, pthread |
| **GPU APIs** | CUDA Runtime, NVML (NVIDIA Management Library), Vulkan Compute |
| **Platform** | Linux (`/proc/stat`, `hwmon`, and `intel-rapl` sysfs) |

## Architecture

### System Design

The application follows a multi-threaded producer-consumer pattern with monitoring feedback loops:

1. **Main Thread**: Handles user input and program lifecycle
2. **Monitor Thread**: Periodically samples system load and adjusts worker activity
3. **CPU Worker Threads**: Execute intensive mathematical computations (N-1 cores by default)
4. **GPU Worker Threads**: Launch CUDA kernels with duty cycle control (configurable count)
5. **Intel & AMD Vulkan Workers**: Automatically launch one compute worker for every detected Intel or AMD Vulkan device with a compute queue

### Hardware Detection & Worker Routine Pipeline

```mermaid
flowchart TD
    Start(["./busywork startup"]) --> DetectHardware["Hardware Enumeration & Initialization"]

    subgraph Detection["Hardware Detection Phase"]
        DetectHardware --> DetectCPU["Query CPU Core Count<br/>(std::thread::hardware_concurrency)"]
        DetectHardware --> DetectCUDA["Check CUDA & NVML<br/>(initGpu, queryGpuCoreCount)"]
        DetectHardware --> DetectVulkan["Enumerate Vulkan Devices<br/>(enumerateAmdVulkanDevices)"]
        DetectHardware --> DetectSensors["Discover Sensors<br/>(hwmon, RAPL, NVML)"]
    end

    subgraph Workers["Worker Provisioning & Busy Routines"]
        DetectCPU --> SpawnCPU["Spawn N-1 CPU Worker Threads"]
        SpawnCPU --> RoutineCPU["Busy Routine: BusyWork::cpuWork()<br/>Per-thread loop: sin, cos, sqrt operations<br/>Controlled via atomic active flags"]

        DetectCUDA -- "CUDA Available" --> SpawnCUDA["Spawn GPU Threads (--gputhreads)"]
        DetectCUDA -- "No CUDA GPU" --> SkipCUDA["CUDA Workers Disabled"]
        SpawnCUDA --> RoutineCUDA["Busy Routine: heatKernel<<<...>>><br/>CUDA FP math: sinf, cosf, sqrtf, fmaf<br/>Controlled via gpuDutyCycle work/sleep"]

        DetectVulkan -- "AMD GPU found & enabled" --> SpawnAMD["Spawn AMD Vulkan Worker Threads"]
        DetectVulkan -- "--no-amd-gpu or none found" --> SkipAMD["AMD Vulkan Workers Disabled"]
        SpawnAMD --> RoutineAMD["Busy Routine: launchAmdVulkanKernel()<br/>Dispatches SPIR-V compute shader (amd_heat.spv)<br/>Controlled via dutyCycle work/sleep"]
    end

    subgraph Monitor["Monitoring & Feedback Loop"]
        Start --> SpawnMonitor["Spawn Monitor Thread (5s interval)"]
        SpawnMonitor --> MonitorLoop{"5-Second Monitor Loop"}

        RoutineCPU -.-> MonitorLoop
        RoutineCUDA -.-> MonitorLoop
        RoutineAMD -.-> MonitorLoop

        MonitorLoop --> SampleMetrics["Sample Load, Power & Temperatures<br/>(CPU, NVIDIA NVML, AMD hwmon)"]
        SampleMetrics --> CheckThermal{"Any Temp >= Max Cap?<br/>(Default: 90.0°C / 194.0°F)"}
        CheckThermal -- "Yes" --> EmitWarning["Emit [THERMAL WARNING] Alerts<br/>Display temps in °C and °F"]
        CheckThermal -- "No" --> CalcScores["Calculate Heat-per-Watt & Energy Cost<br/>CPU threads/W, GPU SMs/W, BTU/Wh, Cost ($)"]
        EmitWarning --> CalcScores
        CalcScores --> PrintStatus["Print [Status] & Energy Metrics<br/>Temps (°C/°F), Power, Heat & Cumulative Cost"]
        PrintStatus --> Feedback["Adjust Active CPU Threads & GPU Duty Cycles<br/>(±0.5 thread / ±5% hysteresis)"]
        Feedback --> MonitorLoop
    end
```

### Key Components

#### CpuMonitor
Reads Linux `/proc/stat` to calculate system-wide CPU utilization:
- Tracks total CPU time vs. idle time deltas
- Returns load as "number of threads worth" (0.0 to `cpu_count`)
- Maintains state between measurements for accurate delta calculations

#### BusyWork
Main orchestrator managing all workers and monitoring:
- Initializes thread pools with atomic state flags
- Runs 5-second monitoring loop
- Adjusts CPU thread activation with ±0.5 thread hysteresis
- Adjusts GPU duty cycle with ±5% hysteresis
- Handles graceful shutdown coordination

#### GpuContext
Per-GPU-worker state structure:
- Device memory allocation for kernel output
- NVML device handle for load queries
- Initialization status tracking

#### AMD Vulkan Context
Per-device AMD compute state:
- Enumerates every Vulkan physical device and selects AMD devices with a compute queue, regardless of device index
- Creates an independent Vulkan device, queue, descriptor set, storage buffer, pipeline, and command buffer per AMD GPU
- Dispatches a SPIR-V compute shader with the same bounded floating-point workload pattern used by the CUDA backend
- Falls back per device: an unavailable AMD device does not disable CPU or CUDA workloads

#### EnergyMonitor & EnergyMetrics
Continuously samples hardware sensors and tracks power dissipation, temperatures, and heating efficiency:
- **CPU Monitoring**: Reads package temperature from Linux `hwmon` (`k10temp`, `coretemp`, `zenpower`) and power from `intel-rapl` sysfs (with automatic fallback to a dynamic TDP load model).
- **NVIDIA GPU Monitoring**: Queries live milliwatt power draw via NVML `nvmlDeviceGetPowerUsage` and GPU die temperature via `nvmlDeviceGetTemperature`.
- **AMD GPU Monitoring**: Reads power and temperature directly from `amdgpu` sysfs `hwmon`.
- **"Heat per Watt" Efficiency Scores**:
  - **Computational Efficiency**: Measures active compute workload delivered per watt of power (CPU `threads/W`, NVIDIA `SMs/W`, AMD `duty/W`) along with normalized 0–100 efficiency scores.
  - **Thermodynamic Heating Rating**: Formally verifies electrical-to-thermal dissipation rating ($1.000\text{ W}_{\text{heat}}/\text{W}_{\text{elec}} = 3.412\text{ BTU/Wh}$).
  - **Overall Heating Score**: Computes a power-weighted composite efficiency score (0–100) reflecting target heat fulfillment across all active components.
  - **Cumulative Thermal Energy**: Integrates instantaneous thermal power over elapsed time to display total heat delivered in kJ, BTU, and kWh.
  - **Cumulative Electricity Cost**: Always tracks cumulative cost (`totalKwh * costPerKwh`) in IEEE-754 `double` precision (53-bit mantissa), formatted to micro-dollar (`$0.000001`) precision on every 5-second update. Rate defaults to `0.11977`, loads from `./busywork.json` or `~/.config/busywork.json`, and is saved when `--kwh` is passed.

### Control Algorithms

#### CPU Load Control
```
Every 5 seconds:
  1. Read /proc/stat counters
  2. Calculate utilization = (active_time) / (total_time) × cpu_count
  3. If current < target - 0.5: Activate one idle CPU thread
  4. If current > target + 0.5: Deactivate one active CPU thread
  5. Hysteresis prevents oscillation
```

#### GPU Load Control
```
Continuous per-worker loop (90% default target):
  1. Launch short CUDA kernel slice (gridSize=1024, blockSize=256, iterations=25000) and measure duration workUs
  2. Sleep for workUs × (1 - duty_cycle) / duty_cycle so desktop paint and video decode never stall
  3. Every 5s, query GPU utilization via NVML and step duty_cycle by ±0.03 (±2% hysteresis)
```

The GPU duty cycle ranges from 0.0 (idle) to 1.0 (continuous work), controlling the exact measured work/sleep ratio.

#### AMD Vulkan Control
AMD Vulkan workers are automatic when eligible devices are found (default target **90%**, overrideable via `--amdgoal`). Each worker selects a dedicated async compute queue family when available, reuses a pre-recorded command buffer with `VkFence` waits, paces dispatches (`32 × 256 × 4500`) using an oversleep-compensated duty accumulator (`idleDebtUs`), and adjusts `dutyCycle` every 5 seconds using fifty 100 ms samples from `amdgpu` sysfs `device/gpu_busy_percent`.

## Build System

The Makefile implements conditional compilation:
- **CUDA Detection**: Auto-detects `/usr/local/cuda` or `/opt/cuda` (or `CUDA_PATH`)
- **CPU-Only Build**: Always produces `busywork` executable
- **CUDA Build**: Conditionally includes GPU kernel compilation if CUDA toolkit present
- **Vulkan Build**: Conditionally includes Intel & AMD compute workers and SPIR-V shader compilation when Vulkan and `glslc` are available
- **Flags**: `-O3` optimization, `-std=c++17` for main, `-std=c++14` for CUDA
- **Libraries**: pthread, math (always); cudart and nvidia-ml (when CUDA enabled); Vulkan loader (when Vulkan enabled)

## Usage Patterns

### Command-Line Interface

```bash
# Default: 95% CPU load, 90% load on all detected NVIDIA and AMD GPUs
./busywork

# Specify CPU goal in "threads worth" (load average style)
./busywork --cpugoal 4.0   # Target 4 threads worth of CPU load

# Specify CPU and NVIDIA GPU goals as percentages of detected capacity
./busywork --cpugoal 80% --gpugoal 80% --amdgoal 80%

# Specify NVIDIA GPU goal in SMs worth (duty cycle controlled)
./busywork --gpugoal 1.0

# Multiple GPU worker threads
./busywork --gputhreads 4 --gpugoal 1.5

# Disable automatic AMD Vulkan workers
./busywork --no-amd-gpu

# Set max temperature warning cap in °C (default: 90.0°C)
./busywork --max-temp 80.0

# Track electricity cost with cost per kWh
./busywork --kwh 0.11977

# Force classic scrolling output in an interactive terminal
./busywork --scroll
```

**Parameter Notes**:
- `--cpugoal`: Load goal as raw threads (e.g. `4.0`) or a percentage of detected CPU threads (e.g. `80%`; default 95%). Values over `100%` intentionally overcommit CPU worker threads (e.g. `120%` on 32 threads creates 39 runnable workers), while measured CPU utilization remains physically capped at 32 threads.
- `--gpugoal`: NVIDIA GPU goal as raw SM-equivalent units (e.g. `800`) or a percentage of detected SM capacity (e.g. `80%`; default 90%)
- `--intelgoal`: Intel Vulkan GPU load goal as a percentage (e.g. `80` or `80%`) or `0.0–1.0` fraction (float, default 90%)
- `--amdgoal`: AMD Vulkan GPU load goal as a percentage (e.g. `80` or `80%`) or `0.0–1.0` fraction (float, default 90%)
- `--vkgoal`: Vulkan compute GPU load goal across all detected Intel and AMD Vulkan GPUs (default 90%)
- `--gputhreads`: Number of host threads launching GPU work (integer, default 1)
- `--no-intel-gpu`: Disable automatic Vulkan workers for detected Intel compute-capable GPUs
- `--no-amd-gpu`: Disable automatic Vulkan workers for detected AMD compute-capable GPUs
- `--no-vulkan-gpu`: Disable all automatic Vulkan compute workers
- `-m`, `--max-temp`, `--tempcap`: Maximum temperature threshold in °C before thermal warnings are triggered (float, default 90.0)
- `-k`, `--kwh`, `--cost-per-kwh`: Electricity cost per kWh in dollars (float, e.g. `0.11977`) to calculate and display cumulative energy cost on every update
- `-s`, `--scroll`: Force scrolling status output instead of redrawing the `[Status]` block in place on interactive terminals

### Real-Time Status & Energy Efficiency Metrics

At startup, `BusyWork::printCapabilities()` summarizes detected hardware, thermal monitoring, and active configuration (including electricity rate and display mode):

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

Every 5 seconds during execution, `BusyWork::printStatus()` samples system utilization, temperatures, and power draw to output real-time workload status, efficiency benchmarks, cumulative heat, and cumulative electricity cost. On interactive terminals (`isatty(STDOUT_FILENO)` with a non-`"dumb"` `TERM`), `printStatus()` rewinds the cursor (`\033[<N>A`) and erases to end-of-line/screen (`\033[K`, `\033[J`) to update the block in place without scrolling; when piped/redirected or started with `--scroll`, each block is appended normally:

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
    Cumulative Heat Delivered: 3.1 kJ (3.0 BTU / 0.0009 kWh)
    Cumulative Energy Cost:    $0.000104 (@ $0.11977/kWh)
---
```

When any monitored sensor reaches or exceeds `--max-temp`, `printStatus()` also emits `[THERMAL WARNING]` lines directly above `[Energy Efficiency & Heat Metrics]`:

```text
  >>> [THERMAL WARNING] Hardware temperature cap exceeded! <<<
  >>> [WARNING] CPU temperature 91.2°C (196.2°F) exceeded cap (90.0°C (194.0°F))!
```

**Metrics Explained**:
- **Total Thermal Power**: Instantaneous thermal heat generation rate in Watts and BTU/h ($1\text{ W} = 3.412142\text{ BTU/h}$).
- **CPU Heat/Watt**: Computational heating load per Watt of CPU power draw (`threads/W`) with normalized efficiency score.
- **GPU Heat/Watt**: Compute density per Watt of GPU power (`SMs/W` for CUDA, `duty/W` for AMD Vulkan) with normalized score.
- **Thermodynamic Heat-per-Watt**: Space-heater resistive heating coefficient ($1.000\text{ W}_{\text{heat}}/\text{W}_{\text{elec}} = 3.412\text{ BTU/Wh}$) and composite overall heating score reflecting goal fulfillment.
- **Cumulative Heat Delivered**: Total thermal energy produced since startup in kilojoules (kJ), British Thermal Units (BTU), and kilowatt-hours (kWh).
- **Cumulative Energy Cost**: Total dollar cost of energy consumed since startup ($E_{\text{kWh}} \times \text{Cost}_{\text{kWh}}$) formatted with micro-dollar ($10^{-6}$) precision to show real-time increments on every update cycle.
- **Dual Temperature Display**: Real-time die temperatures in both Celsius (°C) and Fahrenheit (°F) via NVML (NVIDIA) and Linux hwmon (`k10temp`/`coretemp` for CPU, `amdgpu` for AMD).
- **Thermal Warnings**: Prominent `[THERMAL WARNING]` alerts displayed when any monitored CPU or GPU component temperature equals or exceeds the configured `--max-temp` threshold.

#### Heating Efficiency Benchmark Comparisons (BTU/Wh & Percentage vs. Other Heater Types)

How does computational heating in Busywork compare against traditional household and office heating appliances?

| Heating Technology | Thermal Yield | Conversion Efficiency / COP | Busywork Relative Yield (%) | Comparison Analysis |
|--------------------|--------------|-----------------------------|-----------------------------|---------------------|
| **Busywork (CPU/GPU)** | **3.412 BTU/Wh** | **100% (COP 1.00)** | **100.0%** (Baseline) | All electrical power consumed by CPU/GPU is converted to thermal dissipation into the room |
| **Resistive Electric Space Heater** | 3.412 BTU/Wh | 100% (COP 1.00) | **100.0%** (Parity) | Direct Joule resistance wire heating ($P = I^2 R$); identical thermal output per kWh consumed |
| **Standard Gas Furnace** | 2.730 BTU/Wh-eq | 80% AFUE | **125.0%** | Conventional gas combustion exhausts ~20% of fuel energy out the chimney/flue |
| **High-Efficiency Condensing Gas** | 3.276 BTU/Wh-eq | 96% AFUE | **104.2%** | Modern condensing heat exchanger recaptures water vapor latent heat; Busywork delivers 104.2% on-site room yield |
| **Air-Source Heat Pump** | 10.236 BTU/Wh | 300% (COP 3.00) | **33.3%** | Heat pumps move existing outdoor ambient heat indoors; resistive heating (and Busywork) delivers ~1/3 the heat per electrical Wh |

### Shutdown
Press Enter to initiate graceful shutdown. All worker threads are joined before exit.

## Testing Strategy

### Manual Verification
1. **CPU Testing**: Run with `--cpugoal 0.5`, monitor with `htop` or `mpstat 5` to verify ~50% utilization
2. **GPU Testing**: Run `--gpugoal 0.8 --gputhreads 2`, monitor with `nvidia-smi -l 1` or `nvtop`
3. **Dynamic Adjustment**: Start with low goal, observe thread activation in status output
4. **AMD Vulkan Testing**: Run normally, confirm each detected AMD Vulkan worker is listed at startup, then use `--no-amd-gpu` to verify the opt-out path
5. **Electricity Cost Testing**: Run `./busywork --kwh 0.11977`, confirm `Electricity Cost: $0.11977 / kWh` appears in startup configuration and `Cumulative Energy Cost` increments every 5 seconds in `printStatus()`

### No Automated Tests
The project currently lacks unit/integration tests. Testing is performed via:
- Visual monitoring of system utilization tools
- Status output validation
- Build verification on target platforms

## Enhancement Ideas

### High Priority
1. **Cross-Platform Support**: Abstract CPU monitoring for Windows (`GetSystemTimes`) and macOS (`host_processor_info`)
2. **Multi-GPU Support**: Extend to support multiple NVIDIA GPUs with per-device targeting
3. **Configuration File**: Support YAML/JSON config for persistent settings
4. **Temperature Monitoring**: *(Implemented)* Real-time hardware temperature monitoring via NVML and Linux hwmon (`k10temp`/`coretemp`/`amdgpu`)

### Medium Priority
5. **Web Dashboard**: Real-time monitoring via embedded HTTP server (e.g., using Crow or Pistache)
6. **Adaptive Kernel Sizing**: Dynamically adjust CUDA grid/block based on GPU architecture
7. **Power Consumption Display**: *(Implemented)* Live wattage measurement via NVML and Linux sysfs / RAPL with thermal model fallback
8. **Scheduled Operation**: Time-based activation profiles (e.g., "warm office 8-10am weekdays")

### Low Priority / Experimental
9. **Additional AMD GPU Backends**: Optional ROCm/HIP support beyond the built-in Vulkan backend
10. **Intel GPU Support**: Level Zero or OpenCL backend
11. **Distributed Heating**: Network coordination of multiple machines
12. **Machine Learning Workloads**: Replace synthetic math with real ML inference for dual-purpose heating

### Code Quality
13. **Unit Tests**: Google Test framework for CpuMonitor, configuration parsing
14. **Integration Tests**: End-to-end scenarios with mocked `/proc/stat` and NVML
15. **CI/CD Pipeline**: GitHub Actions for multi-platform builds
16. **Static Analysis**: clang-tidy, cppcheck integration
17. **Documentation**: Doxygen-generated API docs

## Suggestions for Improvement

### Functionality
- **Safety Limits**: Hard caps on temperature to prevent hardware damage (via `nvmlDeviceGetTemperature`)
- **Energy Efficiency Metrics**: *(Implemented)* Real-time "heat per watt" efficiency scores, thermal dissipation ratings (BTU/Wh), and cumulative heat delivered
- **Profile Presets**: Named profiles like `--profile office-morning` for common scenarios
- **Logging**: Structured logs to `logs/` directory with timestamps and utilization history

### Architecture
- **Plugin System**: Modular backend selection (CUDA, ROCm, OpenCL) via runtime loading
- **State Machine**: Explicit FSM for startup → active → cooldown → shutdown states
- **Configuration Validation**: Schema validation for config files with helpful error messages
- **Resource Cleanup**: RAII wrappers for CUDA and NVML resources to prevent leaks

### Developer Experience
- **CMake Migration**: More portable build system than Makefile
- **Containerization**: Docker image with CUDA support for reproducible builds
- **Documentation**: Architecture diagrams using Mermaid or PlantUML
- **Code Style**: Enforce consistent style with `.clang-format`

## Code Reference Table

| Class/Function | File | Line | Description |
|----------------|------|------|-------------|
| `CpuMonitor` (class) | src/main.cpp | 29 | Monitors system-wide CPU utilization via `/proc/stat`, calculates load as "threads worth" |
| `CpuMonitor::getCpuLoad` | src/main.cpp | 39 | Reads `/proc/stat`, calculates delta utilization since last call, returns float representing "N threads worth" |
| `supportsAnsiRedraw` | src/main.cpp | 80 | Checks `isatty(STDOUT_FILENO)` and `TERM` to determine whether ANSI in-place redraw is supported |
| `getTerminalSize` | src/main.cpp | 92 | Queries live terminal row/column geometry via `ioctl(STDOUT_FILENO, TIOCGWINSZ, ...)` |
| `appendWrappedLines` | src/main.cpp | 112 | Pre-wraps UTF-8 status lines to `cols - 1` display columns so soft-wraps never desynchronize cursor rewind |
| `EnergyMetrics` (struct) | src/main.cpp | 183 | Data container for power, temperature, heat-per-watt efficiency scores, cumulative heat, and electricity cost |
| `EnergyMonitor` (class) | src/main.cpp | 217 | Scans hwmon/sysfs/RAPL sensors, queries GPU power & temps, computes efficiency and cost metrics |
| `EnergyMonitor::setCostPerKwh` | src/main.cpp | 269 | Configures electricity cost rate per kWh for cumulative energy cost calculations |
| `EnergyMonitor::calculateMetrics` | src/main.cpp | 344 | Samples sensors, integrates Joules/BTU/kWh, and calculates `totalCost = totalKwh * costPerKwh` |
| `BusyWork` (class) | src/main.cpp | 451 | Main orchestrator managing CPU/GPU workers, monitoring loop, terminal redraw state, and lifecycle |
| `BusyWork::cpuWork` | src/main.cpp | 488 | CPU worker thread function: performs intensive sin/cos/sqrt operations when active flag is set |
| `BusyWork::monitor` | src/main.cpp | 507 | Monitoring loop: runs every 5 seconds, samples load & energy metrics, adjusts threads, prints status |
| `BusyWork::printStatus` | src/main.cpp | 587 | Renders status & energy metrics (redrawing in place via `TIOCGWINSZ` wrapping + `\033[<N>A`/`\033[K`/`\033[J` or scrolling) |
| `BusyWork::gpuWorker` | src/main.cpp | 734 | GPU worker thread function: launches CUDA kernels with duty cycle control based on atomic `gpuDutyCycle` |
| `BusyWork::getGpuLoad` | src/main.cpp | 766 | Wrapper for `queryGpuLoad()` from GPU module |
| `BusyWork::amdGpuWorker` | src/main.cpp | 772 | AMD Vulkan worker thread function: dispatches SPIR-V compute shader per detected AMD GPU |
| `BusyWork::BusyWork` | src/main.cpp | 810 | Constructor: initializes goals, temperature cap, electricity rate, redraw mode, and GPU capabilities |
| `BusyWork::printCapabilities` | src/main.cpp | 859 | Prints system CPU/GPU capabilities, active monitoring, temperature cap, cost rate, and display mode |
| `BusyWork::~BusyWork` | src/main.cpp | 894 | Destructor: calls `stop()` to ensure graceful shutdown |
| `BusyWork::start` | src/main.cpp | 898 | Starts all CPU worker threads, CUDA/Vulkan GPU worker threads, and monitor thread |
| `BusyWork::stop` | src/main.cpp | 939 | Sets running flag to false and joins all worker threads |
| `BusyWork::waitForSignal` | src/main.cpp | 967 | Prints prompt, blocks on stdin, synchronizes `running = false` under `outputMutex`, and calls `stop()` |
| `printUsage` | src/main.cpp | 989 | Displays command-line help text with available options (including `-k, --kwh` and `-s, --scroll`) |
| `main` | src/main.cpp | 1004 | Entry point: parses arguments, validates `--kwh`, instantiates BusyWork, and awaits shutdown |
| `GpuContext` (struct) | src/gpu_kernel.cu | 26 | Per-worker GPU state: device memory pointer, NVML device handle, initialization flag |
| `heatKernel` (GPU kernel) | src/gpu_kernel.cu | 33 | CUDA kernel: each thread performs `iterations` floating-point operations (sin, cos, sqrt, FMA) |
| `initGpu` | src/gpu_kernel.cu | 50 | Allocates device memory, initializes NVML, returns GpuContext or nullptr on failure |
| `cleanupGpu` | src/gpu_kernel.cu | 71 | Frees device memory, shuts down NVML, deletes GpuContext |
| `launchGpuKernel` | src/gpu_kernel.cu | 85 | Launches `heatKernel` with specified grid/block dimensions and iteration count, synchronizes device |
| `queryGpuLoad` | src/gpu_kernel.cu | 121 | Queries current GPU utilization percentage via NVML, converts to "SMs worth" (percentage × SM count) |
| `queryGpuPowerWatts` | src/gpu_kernel.cu | 137 | Queries live GPU power consumption in Watts via NVML `nvmlDeviceGetPowerUsage` |
| `queryGpuTemperature` | src/gpu_kernel.cu | 151 | Queries live GPU die temperature in °C via NVML `nvmlDeviceGetTemperature` |
| `queryGpuCoreCount` | src/gpu_kernel.cu | 168 | Returns number of GPU streaming multiprocessors via NVML or CUDA runtime property query |
| `GpuContext` (declaration) | src/gpu_worker.h | 6 | Forward declaration for GPU worker state structure |
| `AmdVulkanContext` (struct) | src/amd_vulkan_worker.cpp | 111 | Per-device Vulkan compute state: instance, device, queue, descriptor set, pipeline, command buffer |
| `enumerateAmdVulkanDevices` | src/amd_vulkan_worker.cpp | 129 | Enumerates Vulkan physical devices and selects AMD GPUs exposing a compute queue |
| `initAmdVulkan` | src/amd_vulkan_worker.cpp | 162 | Creates Vulkan logical device, storage buffer, SPIR-V pipeline, and command buffer for an AMD GPU |
| `cleanupAmdVulkan` | src/amd_vulkan_worker.cpp | 348 | Waits for idle device and destroys Vulkan compute resources |
| `launchAmdVulkanKernel` | src/amd_vulkan_worker.cpp | 371 | Records and submits SPIR-V compute dispatch (`amd_heat.spv`) and waits for queue completion |

---

**Document Metadata**
- **Updated**: 2026-11-27
- **Source Repository**: `/run/media/michael/FAST_ARCHIVE/Programming/busywork`
- **Source Files Analyzed**: 6 (`main.cpp`, `gpu_kernel.cu`, `gpu_worker.h`, `amd_vulkan_worker.cpp`, `amd_vulkan_worker.h`, `amd_heat.comp`)
- **Total Lines of Code**: ~1,746 (including comments/whitespace)
- **Build System**: Makefile with CUDA and Vulkan auto-detection
- **Platform**: Linux (CachyOS)

