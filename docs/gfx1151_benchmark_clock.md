# gfx1151 benchmark clock

Machine-specific clock control for the gfx1151 APU (Strix Halo, Sixunited AXB35-02 / GMKtec EVO-X2). The hardware itself - CU count, DPM tables, memory geometry - is described in `gfx1151_reference.md`.

Two timing protocols use this machine, and both need a pinned shader clock:
- Calibration (simulator work in `~/mgpusim/`): fixed `1500 MHz`, conservative, cycle comparisons.
- Throughput records (kernel work in `~/torch-ggml-ops/`): fixed `2500 MHz`, the highest point the APU sustains under its power cap, plus EC power mode `performance`.

## Why a fixed clock

gfx1151 has workload-dependent DPM clocks. Wall-clock comparisons across runs can move by several times even when the microarchitecture does the same work, and a short run lands in the boost window while a long one settles on the sustained cap. The same kernel, buffers and events read `27.2` TFLOPS cold and `25.4` TFLOPS warm - a `7 %` swing from the boost window alone. At the pin the same two runs agree to `0.13 %` (`24.549` against `24.518`). Every timing record that does not say otherwise is measured at the pin.

`2500 MHz` is the throughput target because the part sustains it at `92-106 W`, under its `~120 W` sustained cap. `2900 MHz` needs `125-128 W` and throttles back to about `2550 MHz` anyway, so it buys nothing but heat. `1500 MHz` remains the calibration target: it is far from the power limit and keeps the simulator comparison clean.

## Install the privileged helper

The repository scripts are user-writable and must not receive passwordless sudo. Install a root-owned copy of the small helper instead:

```bash
sudo install -o root -g root -m 0755 \
  ~/mgpusim/amd/tests/deterministic/gfx1151/gpu_clock_helper.sh \
  /usr/local/sbin/gfx1151-clock-helper
```

The helper only controls `/sys/class/drm/card0/device` clock files. It does not run user commands and does not accept arbitrary paths. The repository copy and the installed copy are kept byte-identical. There are no other copies.

## Configure passwordless sudo

Add this line in `visudo`:

```text
<username> ALL=(root) NOPASSWD: /usr/local/sbin/gfx1151-clock-helper
```

Validate it without a password prompt:

```bash
sudo -n -l /usr/local/sbin/gfx1151-clock-helper
sudo -n /usr/local/sbin/gfx1151-clock-helper status
```

Do not add a passwordless rule for `~/venv_torch/bin/amd-smi`, the repository script itself, `tee`, or a shell. Those paths are user-writable or provide a broader escape than the fixed helper.

## Usage

All commands run as the normal user through the wrapper in the mgpusim repository:

```bash
CLOCK=~/mgpusim/amd/tests/deterministic/gfx1151/gpu_clock.sh

$CLOCK status                 # DPM level, clocks, OD range, sensors
$CLOCK fixed 2500             # throughput protocol
$CLOCK fixed 1500             # simulator calibration
$CLOCK run --target 2500 -- <command>   # pin, run, restore dynamic on exit
$CLOCK dynamic                # restore auto, reload amdgpu, verify idle at 600 MHz
$CLOCK verify-auto            # check that dynamic DPM is restored
$CLOCK watch 1                # sample level/clock/sensors every second
```

`fixed`, `stable`, `auto`, `dynamic` and `run` use `sudo -n` against the installed helper. `fixed` verifies the `OD_SCLK` request. It does not prove the clock has already arrived.

## Restoring the machine

`auto` alone is not a restore. It rewrites the overdrive values and forces automatic DPM, but the SMU keeps the pstate table that the last `fixed` installed: `pp_dpm_sclk` stays at `600/<pin>/2900` and the APU keeps idling on the pinned point, so the chip sits at `2500 MHz` and a few watts even with no work queued.

`dynamic` restores auto, reloads the `amdgpu` module, and verifies the table is back to the platform's `600/1100/2900` with idle SCLK at `600 MHz`:

```text
0: 600Mhz *
1: 1100Mhz
2: 2900Mhz
```

That is the state to leave the machine in. `run -- ...` performs it on exit through its `EXIT`/`INT`/`TERM` traps.

## Verifying the pin

A high reading is not proof of a pin: a dynamic ramp reaches `2524-2678 MHz` for a couple of seconds, so a harness that only checks "clock above 2400 MHz" will happily record boost numbers. Verify the state instead:
- `power_dpm_force_performance_level` must be `manual`, and
- `pp_od_clk_voltage` must show both `OD_SCLK` points at the target.

The `torch-ggml-ops` sweep harness checks exactly this and prints `WARNING: ... (clock not pinned)` otherwise. Measured cost of getting it wrong: an unpinned row read `0.168 ms / 25.6 TFLOPS` where the pinned row reads `0.195 ms / 22.0 TFLOPS`.

## Clock ramp

The APU does not jump to the requested SCLK immediately. In a 20-workgroup WMMA load, `pp_dpm_sclk` rose from about `600 MHz` to about `1480 MHz` over roughly four seconds. Once the pin is active a `2 s` ramp per process is enough - the SMU only has to arrive, there is no plateau to search - and each harness then relies on its own per-configuration warm-up (the tracked protocol uses `warmup=3` iterations and `warmup_seconds=0.5`).

A ramp loop must synchronize every launch. An unsynchronized loop only enqueues: the host runs thousands of launches ahead, the queue fills, and the first timed measurement afterwards pays for draining the backlog (observed: `45.8 s` of wall clock for `0.1 s` of kernel time).

Temperature and power during a pinned throughput run: about `37-45 C` at idle, `92-106 W` under load, no throttling.

## Memory and fabric clocks

`fixed` changes SCLK only. It does not write MCLK, FCLK, or SOCCLK. Those remain under automatic DPM control. `pp_dpm_mclk` reports `400/800/1000 MHz` and `pp_dpm_fclk` reports `400-2000 MHz`, but their `pp_dpm_*` files do not carry a current-level star - use `amd-smi metric --clock` when the current UCLK/FCLK values are needed.

For the register-only WMMA probe, leaving MCLK/FCLK dynamic is intentional: the loop has no VMEM or LDS traffic, and the instruction stream is warm in L1I. For memory-heavy kernels, record the dynamic UCLK/FCLK values. Under the dense MMQ bodies they sit at their `1000 MHz` maximum and do not move. Fixing them should be a separate opt-in because it changes the APU power budget and can alter the SCLK ramp.

## EC power mode

The throughput protocol also requires the embedded-controller power mode at `performance` (`0x01` at EC register 49), which is what the vendor tool sets. It is independent of the clock pin and is not something this script changes.

## Harness consistency

The `~/torch-ggml-ops` sweep harnesses and the tracked protocol in `bench/` share `bench.benchmark_common.measure`, the same `2 M N K` logical flops, the same `warmup=3` / `warmup_seconds=0.5` / `repeats=10` / `blocks=2` defaults, and the same `torch.mm` BF16 baseline, so they agree where they overlap: on `(2048,8192,2048)` at the pin, `bench/benchmark.py` reads `19.557` TFLOPS for the baseline and the sweep reads `19.537`, with a `0.40 %` block spread.

Sample counts are sized by measured time, not by a fixed repeat count: `n = clamp(60 ms / (blocks * kernel_time), 10, 200)` per arm. Noise on this machine is dominated by launch jitter (about `4-7 us`), so `0.2 ms` kernels need ~300 samples to resolve a 1 % gap while `40 ms` kernels resolve it with a handful.

## Safety and validation

- The helper accepts `600-2600 MHz`. The wrapper agrees. Both refuse `2900`.
- `fixed` checks the target against the overdrive range and restores auto if the `OD_SCLK` write cannot be verified.
- `stable` selects `profile_standard` and rejects it if the reported clock exceeds the ceiling. On this machine that state is about `607-700 MHz` and is not a useful fixed target.
- `run` installs `EXIT`, `INT`, and `TERM` traps before running the workload.
- After `auto`, a clock pinned at `2900 MHz` or a performance level other than `auto` means the restore did not succeed. After `dynamic`, check the pstate table.

## Relation to the timing model

A fixed clock reduces wall-clock variance. It does not replace cycle-normalized validation: record the measured clock with every run, and compare the simulator and hardware in cycles or same-clock ratios. Fixed-clock results are calibration and throughput-protocol data, not production-throughput claims.
