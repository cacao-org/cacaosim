# cacaosim Developer & Agent Guidelines (AGENTS.md)

`cacaosim` (`libmilkcacaosim.so`) is a high-throughput (HT) modular multi-stage Adaptive Optics
hardware and optical simulation plugin for the `milk` framework (`feat/bash-engine` branch) and
`cacao`.

---

## 1. Architecture & Compute Units

All **14** `MILK_RUNNABLE` compute units live under `src/` and export standalone
`milk-fpsexec-cacaosim-*` binaries plus unified registration in `src/milkcacaosim.c`:

- **`src/common/`**: Aligned memory, monotonic `TIMER_ABSTIME` pacing, thread-local `xoshiro128++`
  CPU PRNG, Philox-style CUDA PRNG, 32-bin (`0.40..2.40 um`) spectral photometry & dichroic
  beamsplitters, atmospheric dispersion (`cacaosim_disp`), stochastic perturbations
  (`cacaosim_perturb`), 2D affine pupil registration, SHM beam keyword serialization, 2D/3D
  polychromatic `.fits`/`.fits.gz`/`.fits.fz`/SHM WCS mask cube I/O (`cacaosim_mask`), detector
  readout, shared FPS I/O (`cacaosim_fps_io`), shared terminal theme & CLI helpers
  (`cacaosim_term_theme`, `cacaosim_cli_util`), wavefront statistics engine
  (`cacaosim_wfstat_{core,ctrl,io,cuda}`), and native 2D RGB24 rasterizer/FreeType/PNG/H.264/plot
  engines (`cacaosim_raster`, `cacaosim_font`, `cacaosim_video`, `cacaosim_plot`).
- **`src/pupil/`**: Anti-aliased telescope pupil and static NCPA generator (`cacaosim.mkpupil`,
  `milk-fpsexec-cacaosim-mkpupil`).
- **`src/beam/`**: Optical beam `[OPD_um, Amplitude]` source (`cacaosim.mkbeam`), inline static
  wavefront error `[meter]` OPD element (`cacaosim.wfe`), gray / LP / SP / band-reflect dichroic
  beamsplitter (`cacaosim.beamsplit`), and synchronized wavefront/PSF telemetry collector
  (`cacaosim.wfstat`).
- **`src/adc/`**: Atmospheric dispersion compensator (`cacaosim.adc`,
  `milk-fpsexec-cacaosim-adc`) with analytic/Snell prism pair, LUT tracking, and manual control.
- **`src/optic/`**: Transmissive dispersive optical element (`cacaosim.optic`,
  `milk-fpsexec-cacaosim-optic`) for HWPs, beamsplitter substrates, windows, and wedges.
- **`src/dm/`**: DM & 2-axis Tip-Tilt mirror (`dm_mode = 1`) hardware simulator (`cacaosim.dmsim`,
  `milk-fpsexec-cacaosim-dmsim`) with fractional-frame delay, 1st/2nd-order exact discrete ZOH
  dynamics, DAC quantization, stroke saturation, 2D registration, and in-line `in_beam -> out_beam`.
- **`src/coro/`**: Coronagraphic focal-plane & pupil-plane unit (`cacaosim.coro`,
  `milk-fpsexec-cacaosim-coro`) supporting analytic (Lyot spot, phase dimple, Optical Vortex, 4QPM)
  and custom FITS/SHM amplitude and/or phase masks in pupil, focal (`custom_mft`, `custom_fft`),
  and Lyot planes, including 3D `[Nx, Ny, Nlambda]` polychromatic cubes and dual `out_lowfs`
  pickoff modes (`fpm_refl` with `lowfs_pup_diam` aperture stop, or `lyot_refl` reflective Lyot).
- **`src/pyrwfs/`**: 4-sided Pyramid WFS (`cacaosim.pyrwfs`, `milk-fpsexec-cacaosim-pyrwfs`) using
  precomputed shifted focal masks, `N_mod + 1` FFT reduction, multi-subframe `navg`, and CUDA
  Graphs.
- **`src/shwfs/`**: Diffractive Shack-Hartmann lenslet WFS (`cacaosim.shwfs`,
  `milk-fpsexec-cacaosim-shwfs`) using OpenMP L1 FFTW3f and batched `cufftPlanMany`.
- **`src/zwfs/`**: Babinet Matrix-DFT Zernike phase-contrast WFS (`cacaosim.zwfs`,
  `milk-fpsexec-cacaosim-zwfs`) using `cblas_cgemm` / `cublasCgemm`.
- **`src/fpcam/`**: Focal-plane science camera (`cacaosim.fpcam`, `milk-fpsexec-cacaosim-fpcam`)
  supporting Soummer Matrix-DFT and padded FFT across polychromatic channels, dynamic `in_beam`
  amplitude/OPD, subframe integration, and Strehl telemetry.
- **`src/bench/` & `src/fused/`**: Declarative `.bench` parser/serializer (`bench_cfg_*`),
  presets & topological optical-splicing editor (`bench_presets.c`, `bench_edit.c`), zero-FFT
  spectral/DAG analyzer and runner (`bench_dag_*`), `fpspipe` deployment-plan compiler
  (`bench_plan_*`), canonical option schema (`bench_schema_*`), and multi-rate fused optical bench
  engine (`cacaosim.htsim`, `milk-fpsexec-cacaosim-htsim`).
- **`src/tui/` & `src/view/`**: `milk-CTRL`-style flicker-free hardware configurator & live SHM
  status GUI (`cacaosim-CTRL`, `cacaosim-bench gui`), direct cell-grid PNG screenshot renderer
  (`tui_screenshot.c`), and one-shot CLI schematic visualizer (`cacaosim-bench-view`).
- **`src/tools/` & `src/report/`**: High-speed native C + OpenMP visualization & diagnostic tools
  (`cacaosim-gui-screenshot`, `cacaosim-dm-ripple-video`, `cacaosim-telemetry-video`,
  `cacaosim-dm-poke-sim`, and `cacaosim-report-plots` for AO report image grids & 3D EOF plots).
- **`scripts/` & `tests/`**: `milk-script` orchestration (`scripts/commands.d/cacaosim.bash`:
  `cacaosim.deploy`, `cacaosim.stop`, `cacaosim.status`, `cacaosim.teardown`,
  `cacaosim.screenshot`, `cacaosim.video`, `cacaosim.ripple_video`, `cacaosim.report`), modular
  AO report package (`scripts/ao_report/` + `scripts/cacaosim-ao-report`), thin bash shims for
  legacy `scripts/cacaosim-*` paths, modular validation suite (`tests/validate/`, 112 checks),
  closed-loop integration test (`tests/test_closed_loop.sh`), and throughput benchmark
  (`tests/cacaosim_benchmark.c`).

---

## 2. Coding & Performance Rules

1. **Template Style**: Follow `milk_module_example` (`milk_runnable.h`, `MILK_PARAMS_DEFINE`,
   `MILK_MODULE_RUNNABLES`, `EXPORT_FPSEXEC(milk, ...)`). Never include `CLIcore.h` directly and
   never link `CLIcore` into `fpsexec` executables.
2. **Formatting**: Allman braces, `<= 100` characters per line across all `.c`, `.h`, `.cu`, `.md`,
   `.bench`, and script files, explicit header includes, and Kernel-Doc comments.
3. **Hot-Loop Invariants**:
   - Zero `malloc()` / `calloc()` / `free()` or FFT plan creation inside per-frame loops.
   - Single-precision float math (`sqrtf`, `sinf`, `cosf`, `expf`, `0.5f`) in float kernels.
   - Use `MILK_HOT`, `MILK_COLD`, `restrict`, `MILK_ASSUME_ALIGNED`, and `if (parallel: ...)` on
     OpenMP `parallel for simd` directives.
   - Set `outimg.md->write = 1` before modifying stream pixels and finalize with
     `processinfo_update_output_stream()`.

---

## 3. Build & Verification

```bash
cmake -S . -B _build -DCMAKE_BUILD_TYPE=Release -DCACAOSIM_ENABLE_CUDA=ON
cmake --build _build -j$(nproc)
cmake --install _build
ctest --test-dir _build --output-on-failure
CACAOSIM_SRC_DIR=$PWD ./_build/cacaosim-benchmark
```
