// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    bench_api.h
 * @brief   Public functional API for `.bench` parsing, editing, DAG execution, and plan emission
 */

#ifndef CACAOSIM_BENCH_API_H
#define CACAOSIM_BENCH_API_H

#include "bench/bench_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * cacaosim_bench_cfg_defaults() - Populate a top-level .bench configuration with VLT/Subaru-class
 *                                 AO defaults
 * @cfg: Caller-owned destination configuration struct (must not be NULL; zeroed and initialized).
 *
 * Role:
 *   Establishes a canonical baseline [bench] state (128x128 pupil, 8.2 m primary, V=8.0 G2V star
 *   at 5778 K, 2 kHz master clock, phase radians at 0.50 um on "outarraypha", auto GPU/CPU
 *   backend, n_nodes = 0) prior to parsing a .bench file or programmatically adding nodes.
 *
 * Rationale:
 *   Centralizing physical defaults ensures omitted keys in user .bench files always resolve to
 *   consistent, physically meaningful telescope and stellar parameters across CLI, TUI, and C API
 *   callers.
 */
void cacaosim_bench_cfg_defaults(cacaosim_bench_cfg_t *cfg);

/**
 * cacaosim_bench_node_defaults() - Initialize a single optical node configuration with physically
 *                                  realistic defaults
 * @nd:     Caller-owned destination node configuration (ignored safely if NULL).
 * @kind:   Optical node category (cacaosim_node_kind_t) to configure.
 * @id:     Section identifier string copied into @nd->id (falls back to "node" if NULL).
 * @is_ttm: Non-zero to configure a 2-axis Tip-Tilt mirror (dm_mode = 1, 2x1 actuators) when
 *          @kind == CACAOSIM_NODE_DM; 0 for a zonal actuator grid (16x16).
 * @idx:    0-based node slot index used to salt deterministic per-node PRNG seeds so sibling
 *          detectors and synthesized WFE maps are statistically independent.
 *
 * Role:
 *   Zero-initializes @nd and populates kind-specific optical, mechanical, photometric, and
 *   detector parameters along with default SHM stream names derived from @id.
 *
 * Rationale:
 *   Sharing a single default factory between the .bench parser (when opening a new [<type>.<id>]
 *   section) and the interactive editor (when inserting a node) guarantees identical out-of-the-box
 *   behavior and deterministic seed decorrelation across both code paths.
 */
void cacaosim_bench_node_defaults(
    cacaosim_node_cfg_t *nd,
    cacaosim_node_kind_t kind,
    const char          *id,
    int                  is_ttm,
    uint32_t             idx);

/**
 * cacaosim_bench_parse_str() - Parse an INI/TOML-subset .bench text buffer into @cfg
 * @text:    NUL-terminated configuration text (must not be NULL; caller retains ownership).
 * @cfg:     Caller-owned destination configuration struct (must not be NULL; reset to defaults).
 * @err_buf: Optional caller-owned diagnostic buffer receiving a human-readable line-numbered
 *           error message on failure (may be NULL).
 * @err_cap: Capacity of @err_buf in bytes (0 if @err_buf is NULL).
 *
 * Role:
 *   Translates declarative [bench] and [<type>.<id>] sections (supporting '#' and ';' comments,
 *   quoted or unquoted values, symbolic enum names, and physical-unit aliases) into an in-memory
 *   cacaosim_bench_cfg_t AST and validates basic invariants (unique node IDs, nwf >= 8, n_nodes>0).
 *
 * Rationale:
 *   Operating purely on an in-memory const char* buffer allows presets, unit tests, and file
 *   loaders to share the exact same zero-dependency parser with thread-safe, caller-scoped error
 *   reporting and zero global state.
 *
 * Return: 0 on success, -1 on syntax, bounds, or validation error.
 */
int cacaosim_bench_parse_str(
    const char           *text,
    cacaosim_bench_cfg_t *cfg,
    char                 *err_buf,
    size_t                err_cap);

/**
 * cacaosim_bench_load_file() - Read a .bench file from disk and parse it into @cfg
 * @path:    Filesystem path to the .bench file (must be non-NULL and non-empty; <= 1 MiB).
 * @cfg:     Caller-owned destination configuration struct (must not be NULL).
 * @err_buf: Optional caller-owned error message buffer (may be NULL).
 * @err_cap: Capacity of @err_buf in bytes.
 *
 * Role:
 *   Slurps a bounded .bench file from disk into a temporary heap buffer and delegates parsing and
 *   validation to cacaosim_bench_parse_str().
 *
 * Rationale:
 *   Enforcing a strict 1 MiB file size cap guards against accidental binary/FITS paths passed on
 *   the command line while keeping I/O atomic and single-pass.
 *
 * Return: 0 on success, -1 on I/O, size, or parse error (populates @err_buf).
 */
int cacaosim_bench_load_file(
    const char           *path,
    cacaosim_bench_cfg_t *cfg,
    char                 *err_buf,
    size_t                err_cap);

/**
 * cacaosim_bench_format_str() - Serialize a .bench AST into canonical INI/TOML-subset text
 * @cfg: Read-only source bench configuration (must not be NULL).
 * @buf: Optional caller-owned destination character buffer (may be NULL when @cap == 0 to compute
 *       exact required byte length via dry-run sizing).
 * @cap: Capacity of @buf in bytes including trailing NUL.
 *
 * Role:
 *   Emits a clean, human-readable .bench document containing a usage header, the [bench] section,
 *   and every [<type>.<id>] node in declaration order while eliding redundant default-valued
 *   optional keys (e.g. identity 2D registration or unused NCPA stream names).
 *
 * Rationale:
 *   Following snprintf() sizing semantics allows cacaosim_bench_save_file() to measure exact
 *   output length in pass 1 and format without truncation in pass 2, ensuring lossless round-trip
 *   persistence from cacaosim-CTRL and programmatic editors.
 *
 * Return: Total characters that would be written (excluding NUL), or -1 if @cfg is NULL.
 */
int cacaosim_bench_format_str(
    const cacaosim_bench_cfg_t *cfg,
    char                       *buf,
    size_t                      cap);

/**
 * cacaosim_bench_save_file() - Format and write a .bench configuration file to disk
 * @path:    Destination filesystem path (must be non-NULL and non-empty).
 * @cfg:     Read-only source bench configuration (must not be NULL).
 * @err_buf: Optional caller-owned diagnostic buffer populated on failure (may be NULL).
 * @err_cap: Capacity of @err_buf in bytes.
 *
 * Role:
 *   Serializes @cfg into a dynamically sized buffer via cacaosim_bench_format_str() and writes
 *   the complete text to @path, verifying full byte count and stream flush/close status.
 *
 * Rationale:
 *   Formatting into memory first avoids leaving half-written .bench files if configuration
 *   validation fails and guarantees exact byte-count verification on disk write.
 *
 * Return: 0 on success, -1 on invalid arguments, allocation failure, or disk I/O error.
 */
int cacaosim_bench_save_file(
    const char                 *path,
    const cacaosim_bench_cfg_t *cfg,
    char                       *err_buf,
    size_t                      err_cap);

/**
 * cacaosim_bench_preset_name() - Return short human-readable title for built-in preset @preset_id
 * @preset_id: Enumerator in [0 .. CACAOSIM_PRESET_COUNT - 1] (cacaosim_preset_t).
 *
 * Role:
 *   Supplies concise menu labels for preset pickers in cacaosim-CTRL and CLI help listings.
 *
 * Rationale:
 *   Returning static string literals avoids allocation and keeps UI labels synchronized with the
 *   preset table; out-of-range IDs safely return "Unknown Preset".
 *
 * Return: Static NUL-terminated title string (never NULL).
 */
const char *cacaosim_bench_preset_name(int preset_id);

/**
 * cacaosim_bench_preset_desc() - Return one-line optical chain summary for preset @preset_id
 * @preset_id: Enumerator in [0 .. CACAOSIM_PRESET_COUNT - 1] (cacaosim_preset_t).
 *
 * Role:
 *   Describes the optical path, wavelengths, and cadences of a preset for TUI/CLI tooltips.
 *
 * Rationale:
 *   Gives users immediate visibility into corrector counts, dichroic splits, and WFS types before
 *   overwriting their active bench configuration; out-of-range IDs safely return "".
 *
 * Return: Static NUL-terminated summary string (never NULL).
 */
const char *cacaosim_bench_preset_desc(int preset_id);

/**
 * cacaosim_bench_preset() - Populate @cfg from a built-in reference AO bench template
 * @cfg:       Caller-owned destination bench configuration (must not be NULL).
 * @preset_id: Preset selector in [0 .. CACAOSIM_PRESET_COUNT - 1] (cacaosim_preset_t).
 *
 * Role:
 *   Loads a complete, ready-to-run single-stage, two-stage, coronagraphic ExAO, dual-WFS, or
 *   minimal bench architecture into @cfg.
 *
 * Rationale:
 *   Implemented by parsing embedded canonical .bench INI strings through cacaosim_bench_parse_str()
 *   so built-in presets exercise the exact same parser defaults and syntax rules as user files.
 *
 * Return: 0 on success, -1 if @cfg is NULL or @preset_id is out of range.
 */
int cacaosim_bench_preset(
    cacaosim_bench_cfg_t *cfg,
    int                   preset_id);

/**
 * cacaosim_bench_list_beams() - Enumerate all distinct optical beam names produced in @cfg
 * @cfg:       Read-only bench configuration to inspect (safe if NULL -> returns 0).
 * @beams:     Caller-allocated 2D character array [max_beams][CACAOSIM_BENCH_NAME_LEN] (or NULL).
 * @max_beams: Maximum entries to write into @beams.
 *
 * Role:
 *   Collects the root entrance beam (@cfg->out_beam) followed by every unique beam produced by
 *   inline, splitter, and coronagraph nodes in declaration order.
 *
 * Rationale:
 *   Powers interactive beam-selector cycling in cacaosim-CTRL so users can re-route sensors or
 *   optics across valid produced beams without typing raw identifiers.
 *
 * Return: Number of unique beam names written to @beams [0..max_beams].
 */
uint32_t cacaosim_bench_list_beams(
    const cacaosim_bench_cfg_t *cfg,
    char                        beams[][CACAOSIM_BENCH_NAME_LEN],
    uint32_t                    max_beams);

/**
 * cacaosim_bench_add_node() - Insert an optical element into @cfg and splice its beam connections
 * @cfg:            Bench configuration to mutate in-place (must not be NULL).
 * @kind:           Optical node type to create (cacaosim_node_kind_t).
 * @is_ttm:         Non-zero to create a 2-axis Tip-Tilt mirror when @kind == CACAOSIM_NODE_DM.
 * @after_node_idx: Anchor node index [0..n_nodes-1] after which to insert, or -1 to splice at the
 *                  telescope entrance beam.
 * @target_beam:    Explicit upstream beam name to attach to, or NULL/"" to infer automatically
 *                  from @after_node_idx and @kind.
 *
 * Role:
 *   Mints a unique node ID, unique output beam names, and unique SHM stream names; splices inline
 *   optics (DM, WFE, CORO) or splitters into the target beam by rewiring existing downstream
 *   consumers onto the newly created output/transmitted arm; auto-tunes new sensor wavelengths to
 *   match upstream dichroic passbands; and inserts the node at a causally valid array position.
 *
 * Rationale:
 *   Encapsulates optical graph surgery so interactive "Add DM / Splitter / WFS" actions never
 *   create duplicate beam producers, SHM stream collisions, or orphaned downstream branches.
 *
 * Return: Array index [0..n_nodes-1] of the newly inserted node, or -1 if @cfg is NULL or full.
 */
int cacaosim_bench_add_node(
    cacaosim_bench_cfg_t *cfg,
    cacaosim_node_kind_t  kind,
    int                   is_ttm,
    int                   after_node_idx,
    const char           *target_beam);

/**
 * cacaosim_bench_clone_node() - Duplicate node @src_idx with collision-free IDs, beams, and SHMs
 * @cfg:     Bench configuration to mutate in-place (must not be NULL).
 * @src_idx: Source node index [0..n_nodes-1] to duplicate.
 *
 * Role:
 *   Copies all optical, dynamical, and detector settings of `cfg->nodes[src_idx]` into a newly
 *   spliced sibling/downstream node while preserving freshly minted unique node IDs, beam names,
 *   SHM stream names, and an offset WFE PRNG seed.
 *
 * Rationale:
 *   Allows rapid construction of multi-DM or multi-WFS benches from an already tuned component
 *   without inadvertently sharing actuator command streams, camera output streams, or static WFE
 *   realizations.
 *
 * Return: Index [0..n_nodes-1] of the cloned node, or -1 on invalid index or full node table.
 */
int cacaosim_bench_clone_node(
    cacaosim_bench_cfg_t *cfg,
    uint32_t              src_idx);

/**
 * cacaosim_bench_remove_node() - Delete node @node_idx and heal upstream-to-downstream continuity
 * @cfg:      Bench configuration to mutate in-place (must not be NULL).
 * @node_idx: Target node index [0..n_nodes-1] to remove.
 *
 * Role:
 *   Redirects every downstream node that consumed any output beam of `nodes[node_idx]`
 *   (out_beam, out_trans, out_refl, out_lowfs) back onto its upstream input beam (`in_beam`),
 *   then compacts `cfg->nodes[]`.
 *
 * Rationale:
 *   Healing beam edges upon removal ensures deleting an inline DM, static WFE, coronagraph, or
 *   beamsplitter preserves a connected, compile-ready optical bench rather than stranding all
 *   downstream sensors on a non-existent beam name.
 *
 * Return: 0 on success, -1 if @cfg is NULL or @node_idx >= cfg->n_nodes.
 */
int cacaosim_bench_remove_node(
    cacaosim_bench_cfg_t *cfg,
    uint32_t              node_idx);

/**
 * cacaosim_bench_move_node() - Reorder node @node_idx by @dir (-1 up/upstream, +1 down/downstream)
 * @cfg:      Bench configuration to mutate in-place (must not be NULL).
 * @node_idx: Target node index [0..n_nodes-1] to move.
 * @dir:      Step direction: -1 to swap with predecessor, +1 to swap with successor.
 *
 * Role:
 *   Swaps `nodes[node_idx]` with its adjacent neighbor and, when the two nodes form a connected
 *   inline chain (Inline->Inline, Inline->Splitter, or Splitter->Inline), rewires their input and
 *   downstream consumer beams so physical optical causality swaps cleanly with declaration order.
 *
 * Rationale:
 *   In a beam-named DAG, merely swapping array slots without rewiring beams would leave physical
 *   optical order unchanged; splicing beam edges during adjacent moves makes "move up/down" in
 *   cacaosim-CTRL genuinely commute optical elements (e.g. moving a DM before vs after a splitter
 *   or WFE).
 *
 * Return: New index [0..n_nodes-1] of the moved node, or -1 if out of bounds.
 */
int cacaosim_bench_move_node(
    cacaosim_bench_cfg_t *cfg,
    uint32_t              node_idx,
    int                   dir);

/**
 * cacaosim_bench_swap_branches() - Exchange downstream consumers between dual output arms
 * @cfg:      Bench configuration to mutate in-place (must not be NULL).
 * @node_idx: Index [0..n_nodes-1] of a CACAOSIM_NODE_SPLITTER or dual-arm CACAOSIM_NODE_CORO node.
 *
 * Role:
 *   Swaps all downstream references between `out_refl` and `out_trans` (for a splitter) or
 *   between `out_beam` and `out_lowfs` (for a coronagraph).
 *
 * Rationale:
 *   Lets users flip which optical train sits on the reflected vs transmitted arm of a dichroic
 *   in one atomic operation without manually editing every downstream node's `in_beam`.
 *
 * Return: 0 on success, -1 if @cfg is NULL, @node_idx is invalid, or node lacks two active arms.
 */
int cacaosim_bench_swap_branches(
    cacaosim_bench_cfg_t *cfg,
    uint32_t              node_idx);

/**
 * cacaosim_bench_rename_node() - Rename node @node_idx to a validated unique identifier @new_id
 * @cfg:      Bench configuration to mutate in-place (must not be NULL).
 * @node_idx: Index [0..n_nodes-1] of the node to rename.
 * @new_id:   Proposed identifier string (must match `[A-Za-z0-9_-]{1,63}` and be unique).
 * @err_buf:  Optional caller-owned diagnostic buffer populated on rejection (may be NULL).
 * @err_cap:  Capacity of @err_buf in bytes.
 *
 * Role:
 *   Validates character set, length, and bench-wide uniqueness of @new_id before updating
 *   `cfg->nodes[node_idx].id`.
 *
 * Rationale:
 *   Restricting identifiers to `[A-Za-z0-9_-]` guarantees clean `[<type>.<id>]` INI section
 *   headers without dots, brackets, or whitespace that would break round-trip serialization.
 *
 * Return: 0 on success, -1 on validation or uniqueness failure.
 */
int cacaosim_bench_rename_node(
    cacaosim_bench_cfg_t *cfg,
    uint32_t              node_idx,
    const char           *new_id,
    char                 *err_buf,
    size_t                err_cap);

/**
 * cacaosim_bench_rewire_beam_out() - Redirect all consumers of @old_beam onto @new_beam
 * @cfg:      Bench configuration to mutate in-place (must not be NULL).
 * @old_beam: Existing produced beam name whose consumers should be updated (must not be NULL).
 * @new_beam: Replacement non-empty beam name.
 *
 * Role:
 *   Updates `in_beam` across every node in @cfg that previously referenced @old_beam so renaming
 *   an upstream producer's output beam preserves graph connectivity.
 *
 * Rationale:
 *   Keeps producer output-beam renames atomic in interactive editors so downstream nodes never
 *   break due to stale beam names.
 *
 * Return: 0 on success, -1 if arguments are NULL or @new_beam is empty.
 */
int cacaosim_bench_rewire_beam_out(
    cacaosim_bench_cfg_t *cfg,
    const char           *old_beam,
    const char           *new_beam);

/**
 * cacaosim_bench_init() - Compile, validate, and allocate a runnable CPU/CUDA multi-stage DAG
 * @ctx:         Caller-owned runtime context to initialize (must not be NULL; zeroed on entry).
 * @cfg:         Read-only parsed bench configuration to compile (must not be NULL).
 * @ext_pup:     Optional caller-owned host pupil amplitude [nwf * nwf] overriding SHM/fallback
 *               pupil generation when non-NULL (caller must keep alive if CPU mode reads it).
 * @connect_shm: Non-zero to connect/create live ImageStreamIO SHM streams; 0 for standalone
 *               in-memory execution using internal host buffers (`cmd_buf`, `cam_u16`, `cam_f32`).
 * @err_buf:     Optional caller-owned diagnostic buffer populated on failure (may be NULL).
 * @err_cap:     Capacity of @err_buf in bytes.
 *
 * Role:
 *   1. Registers all produced beams, verifies single-producer uniqueness and valid inputs, and
 *      topologically sorts nodes via Kahn's algorithm;
 *   2. Creates the shared CUDA stream (when CUDA is requested and available) and initializes
 *      entrance pupil, NCPA, and named beam CPU/GPU buffers;
 *   3. Computes multi-rate `eff_navg` factors and propagates the 32-bin stellar photon budget;
 *   4. Initializes every DM, splitter, coronagraph (loading optional FITS/SHM masks and promoting
 *      downstream polychromatic beam cubes), static WFE, WFS, and science camera context, rolling
 *      back all partial allocations via cacaosim_bench_free() on any error.
 *
 * Rationale:
 *   Front-loading all topological validation, FFTW/cuFFT plan creation, CUDA Graph capture, mask
 *   loading, and SHM binding into a single transactional setup routine guarantees that
 *   cacaosim_bench_step() executes with zero dynamic memory allocation or setup jitter.
 *
 * Return: 0 on success, -1 on topology, allocation, mask I/O, or SHM error.
 */
int cacaosim_bench_init(
    cacaosim_bench_ctx_t       *ctx,
    const cacaosim_bench_cfg_t *cfg,
    const float                *ext_pup,
    int32_t                     connect_shm,
    char                       *err_buf,
    size_t                      err_cap);

/**
 * cacaosim_bench_analyze() - Perform zero-allocation topological validation & spectral dry-run
 * @ctx:     Caller-owned context receiving sorted nodes, beam table, cadences, and 32-bin spectra
 *           (must not be NULL; safe to pass to cacaosim_bench_free(), though owns zero heap).
 * @cfg:     Read-only parsed bench configuration to analyze (must not be NULL).
 * @err_buf: Optional caller-owned diagnostic buffer populated on topology error (may be NULL).
 * @err_cap: Capacity of @err_buf in bytes.
 *
 * Role:
 *   Runs the exact same single-producer beam registration, Kahn topological sort, DM/sensor slot
 *   indexing, `eff_navg` multi-rate quantization, and 32-bin Planck blackbody + dichroic + LOWFS
 *   spectral photometry integration as cacaosim_bench_init(), without allocating pixel buffers,
 *   FFT plans, CUDA streams, or ImageStreamIO handles.
 *
 * Rationale:
 *   Enables sub-100-microsecond live validation, schematic layout, and per-sensor photon/frame
 *   readout previews inside `cacaosim-CTRL` and `cacaosim-bench-view` without touching GPU drivers
 *   or `/milk/shm`.
 *
 * Return: 0 on success, -1 on NULL input, cycle detection, duplicate beam, or missing beam error.
 */
int cacaosim_bench_analyze(
    cacaosim_bench_ctx_t       *ctx,
    const cacaosim_bench_cfg_t *cfg,
    char                       *err_buf,
    size_t                      err_cap);

/**
 * cacaosim_bench_free() - Release all compute-unit, host, CUDA, and SHM resources owned by @ctx
 * @ctx: Bench context previously populated by cacaosim_bench_init() or cacaosim_bench_analyze()
 *       (safe no-op if NULL or already zeroed; zeroed before return).
 *
 * Role:
 *   Destroys per-node DM/coro/WFS/FPCAM contexts, frees aligned host buffers, device allocations,
 *   and the shared CUDA stream, disconnects all valid ImageStreamIO `IMGID` handles, and zeroes
 *   @ctx so repeated calls are idempotent.
 *
 * Rationale:
 *   Provides a single deterministic teardown path used both for normal shutdown and for clean
 *   mid-initialization rollback inside cacaosim_bench_init().
 */
void cacaosim_bench_free(cacaosim_bench_ctx_t *ctx);

/**
 * cacaosim_bench_print_summary() - Format a concise topology and photon-budget table to @fp
 * @ctx: Analyzed or initialized bench context (ignored safely if NULL).
 * @fp:  Destination stdio stream such as `stdout` or `stderr` (ignored safely if NULL).
 *
 * Role:
 *   Prints bench geometry, stellar magnitude, master clock, active compute backend, total
 *   0.40..2.40 um entrance photon rate, and one line per topologically sorted node showing beam
 *   routing, SHM streams, effective readout rate [Hz], `eff_navg`, and integrated photons/frame.
 *
 * Rationale:
 *   Gives non-TTY daemon logs (`cacaosim.htsim`), CLI runs, and benchmark harnesses a compact,
 *   greppable record of the compiled optical graph and photometric operating point.
 */
void cacaosim_bench_print_summary(
    const cacaosim_bench_ctx_t *ctx,
    FILE                       *fp);

/**
 * cacaosim_bench_step() - Advance the entire compiled optical bench DAG by one master-clock tick
 * @ctx:       Initialized runtime bench context from cacaosim_bench_init() (no-op if NULL).
 * @ext_wf:    Optional caller-supplied host input wavefront [nwf * nwf] overriding `img_wf` SHM
 *             when non-NULL (unit governed by `ctx->cfg.wf_unit`).
 * @ext_amp:   Optional caller-supplied host input scintillation amplitude [nwf * nwf] overriding
 *             `img_amp` SHM when non-NULL.
 * @turb_gain: Live dimensionless multiplier applied to the incoming atmospheric wavefront (set to
 *             0.0f to freeze/disable turbulence during interaction-matrix calibration).
 * @procinfo:  Optional `PROCESSINFO *` handle passed to `processinfo_update_output_stream()` when
 *             publishing updated SHM streams (may be NULL).
 *
 * Role:
 *   Synthesizes the entrance pupil beam `[OPD_um, Amplitude]` for tick `ctx->tick_cnt`, traverses
 *   all topologically sorted nodes without intermediate host/GPU synchronization (stepping DM ZOH
 *   dynamics, applying static WFE maps with automatic SHM `cnt0` hot-reload, relaying dichroic
 *   arms, propagating coronagraphs, and accumulating sensor subframes), and triggers noisy
 *   detector readout + SHM semaphore publication on sensors reaching `subframe_cnt >= eff_navg`.
 *
 * Rationale:
 *   Executing every optical element and multi-rate subframe accumulator sequentially on a single
 *   thread / single `cudaStream_t` eliminates inter-thread locking, semaphore latency, and PCIe
 *   round-trips while faithfully modeling fractional-frame DM delays and finite-exposure WFS /
 *   science PSF integration.
 */
void cacaosim_bench_step(
    cacaosim_bench_ctx_t *ctx,
    const float          *ext_wf,
    const float          *ext_amp,
    float                 turb_gain,
    void                 *procinfo);

/**
 * cacaosim_bench_find_dm() - Look up sequential DM slot index [0..n_dms-1] by node section @id
 * @ctx: Analyzed or initialized bench context (safe if NULL -> returns -1).
 * @id:  Node section identifier string, e.g. "dm0" or "woofer" (safe if NULL -> returns -1).
 *
 * Role:
 *   Maps a human-readable `.bench` DM/TTM identifier to the dense `dm_slot` index accepted by
 *   cacaosim_bench_dm_cmd_ptr().
 *
 * Rationale:
 *   Allows C/C++ test harnesses and closed-loop benchmarks to resolve named DMs once at setup and
 *   address command buffers in O(1) inside the real-time loop regardless of topological sort order.
 *
 * Return: DM slot index in `[0 .. ctx->n_dms - 1]`, or -1 if not found.
 */
int cacaosim_bench_find_dm(
    const cacaosim_bench_ctx_t *ctx,
    const char                 *id);

/**
 * cacaosim_bench_find_sensor() - Look up sequential sensor slot [0..n_sensors-1] by section @id
 * @ctx: Analyzed or initialized bench context (safe if NULL -> returns -1).
 * @id:  Node section identifier string, e.g. "wfs0" or "sci" (safe if NULL -> returns -1).
 *
 * Role:
 *   Maps a human-readable `.bench` WFS or FPCAM identifier to the dense `sensor_slot` index
 *   accepted by cacaosim_bench_sensor_f32() and cacaosim_bench_sensor_u16().
 *
 * Rationale:
 *   Decouples caller code from topological node reordering when inspecting camera readouts in
 *   standalone C simulations and unit tests.
 *
 * Return: Sensor slot index in `[0 .. ctx->n_sensors - 1]`, or -1 if not found.
 */
int cacaosim_bench_find_sensor(
    const cacaosim_bench_ctx_t *ctx,
    const char                 *id);

/**
 * cacaosim_bench_dm_cmd_ptr() - Obtain writable actuator command array for DM slot @dm_slot
 * @ctx:     Initialized bench context (safe if NULL -> returns NULL).
 * @dm_slot: DM slot index in `[0 .. ctx->n_dms - 1]` from cacaosim_bench_find_dm().
 *
 * Role:
 *   Returns a direct pointer to the `[nact_x * nact_y]` float32 actuator command buffer--either
 *   the live SHM `img_cmd.im->array.F` when `connect_shm == 1` or the internal host `cmd_buf`
 *   when `connect_shm == 0`.
 *
 * Rationale:
 *   Unifies actuator command injection across SHM-backed and pure-C standalone execution modes
 *   with zero extra buffer copies.
 *
 * Return: Writable float32 actuator command pointer, or NULL if @ctx or @dm_slot is invalid.
 */
float *cacaosim_bench_dm_cmd_ptr(
    cacaosim_bench_ctx_t *ctx,
    int                   dm_slot);

/**
 * cacaosim_bench_sensor_f32() - Obtain read-only pointer to latest float32 frame for @sensor_slot
 * @ctx:         Initialized bench context (safe if NULL -> returns NULL).
 * @sensor_slot: Sensor slot index in `[0 .. ctx->n_sensors - 1]` from cacaosim_bench_find_sensor().
 *
 * Role:
 *   Returns the `[ncam * ncam]` float32 detector buffer for a sensor configured with
 *   `out_dtype == CACAOSIM_DTYPE_F32` (backed by SHM when `connect_shm == 1` or `cam_f32` when 0).
 *
 * Rationale:
 *   Provides zero-copy inspection of floating-point WFS / PSF frames in unit tests and embedded
 *   controllers without requiring ImageStreamIO when `connect_shm == 0`.
 *
 * Return: Read-only float32 frame pointer, or NULL if invalid slot or unallocated in U16 SHM mode.
 */
const float *cacaosim_bench_sensor_f32(
    const cacaosim_bench_ctx_t *ctx,
    int                         sensor_slot);

/**
 * cacaosim_bench_sensor_u16() - Obtain read-only pointer to latest uint16 frame for @sensor_slot
 * @ctx:         Initialized bench context (safe if NULL -> returns NULL).
 * @sensor_slot: Sensor slot index in `[0 .. ctx->n_sensors - 1]` from cacaosim_bench_find_sensor().
 *
 * Role:
 *   Returns the `[ncam * ncam]` uint16 ADU detector buffer for a sensor configured with
 *   `out_dtype == CACAOSIM_DTYPE_U16` (backed by SHM when `connect_shm == 1` or `cam_u16` when 0).
 *
 * Rationale:
 *   Provides direct zero-copy access to realistic quantized camera frames in standalone C loops
 *   and test suites.
 *
 * Return: Read-only uint16 frame pointer, or NULL if invalid slot or unallocated in F32 SHM mode.
 */
const uint16_t *cacaosim_bench_sensor_u16(
    const cacaosim_bench_ctx_t *ctx,
    int                         sensor_slot);

/**
 * struct cacaosim_plan_opts_t - Deployment-plan compiler options for `fpspipe` orchestration
 * @modular_mode:     `0` for fused zero-hop `cacaosim.htsim`, `1` for modular multi-process FPS.
 * @flat_mode:        `1` for zero-config single-stage flat mode, `0` for declarative `.bench` DAG.
 * @with_atmturb:     Non-zero to include `csim_atmturb` (`atmturb-mkwfs`) when available in `PATH`.
 * @seeing_arcsec:    Zenith seeing FWHM `[arcsec]` at `ref_lambda` when `@with_atmturb != 0`.
 * @atm_master_size:  Master turbulence screen size `[pixels]` (`0` queries `ATMTURB_MASTER_SIZE`).
 * @rate_override:    Master hardware clock override `[Hz]` when `> 0.1f`, else `[bench]` rate.
 * @backend:          Backend override (`-1` inherits `[bench]` backend, `0..2` overrides).
 * @flat_nwf:         Flat-mode pupil grid size `[pixels]` (default: `128`).
 * @flat_nact:        Flat-mode linear DM actuator count (default: `20`).
 * @flat_wfs_ncam:    Flat-mode WFS camera dimension `[pixels]` (default: `64`).
 * @flat_fp_ncam:     Flat-mode science camera dimension `[pixels]` (default: `128`).
 * @flat_mod_rad:     Flat-mode Pyramid modulation radius `[lambda/D]` (default: `3.0`).
 * @staged_bench:     Optional output path for the SHM-rewritten `.bench` snapshot.
 * @active_bench_arg: Value assigned to `csim_htsim.bench_file` in fused `.bench` mode.
 *
 * Role:
 *   Parameterizes `cacaosim_bench_emit_plan()` so both `.bench` multi-stage DAGs and zero-config
 *   flat single-stage benches compile through a single validated C implementation.
 */
typedef struct
{
    int32_t  modular_mode;
    int32_t  flat_mode;
    int32_t  with_atmturb;
    float    seeing_arcsec;
    uint32_t atm_master_size;
    float    rate_override;
    uint32_t oversample_override;
    int32_t  backend;
    uint32_t flat_nwf;
    uint32_t flat_nact;
    uint32_t flat_wfs_ncam;
    uint32_t flat_fp_ncam;
    float    flat_mod_rad;
    char     staged_bench[1024];
    char     active_bench_arg[CACAOSIM_BENCH_NAME_LEN];
} cacaosim_plan_opts_t;

/**
 * cacaosim_plan_opts_defaults() - Initialize `cacaosim_plan_opts_t` with standard CLI defaults
 * @opts: Caller-owned plan options struct (safe no-op if `NULL`).
 *
 * Role:
 *   Sets fused `.bench` mode (`modular_mode = 0`, `flat_mode = 0`), `backend = -1` (inherit),
 *   `seeing_arcsec = 0.7f`, `atm_master_size = 0` (env/1024), standard flat single-stage sizes,
 *   and `active_bench_arg = "csim_active.bench"`.
 */
void cacaosim_plan_opts_defaults(cacaosim_plan_opts_t *opts);

/**
 * cacaosim_bench_emit_plan() - Validate a bench and emit declarative `fpspipe` deployment files
 * @bench_file: Path to input `.bench` file (ignored when `opts->flat_mode != 0`).
 * @plan_dir:   Destination directory created/populated with `meta.tsv`, `loadfits.tsv`,
 *              `units.manifest`, `params.batch`, `waves.tsv`, `units.list`, and `streams.list`.
 * @opts:       Optional plan compiler options (`NULL` uses `cacaosim_plan_opts_defaults()`).
 * @err_buf:    Optional caller-owned diagnostic buffer populated on failure.
 * @err_cap:    Capacity of `@err_buf` in bytes.
 *
 * Role:
 *   Compiles a `.bench` DAG (via `cacaosim_bench_load_file()` + `cacaosim_bench_analyze()`) or
 *   flat single-stage setup into batched `milk-fps-init`, `milk-fps-set -b`, topological-wave
 *   `milk-fps-runstart`, and `milk-stream-wait` specifications consumed by `cacaosim.bash`.
 *   Resolves any FITS / `.fits.gz` / `.fits.fz` mask paths into `loadfits.tsv` and rewrites
 *   long filesystem paths into compact SHM stream stems inside `opts->staged_bench`.
 *
 * Return: `0` on success, `-1` on syntax, DAG topology, missing mask file, or I/O error.
 */
int cacaosim_bench_emit_plan(
    const char                 *bench_file,
    const char                 *plan_dir,
    const cacaosim_plan_opts_t *opts,
    char                       *err_buf,
    size_t                      err_cap);

/**
 * cacaosim_bench_bind_export_beams() - Bind/create SHM streams for selective intermediate export
 * @ctx:       Initialized bench context (`connect_shm` must be 1 for SHM creation).
 * @csv_beams: Comma-separated beam names (or `"*"` / `"all"`) to export to SHM each tick.
 * @err_buf:   Optional caller-owned diagnostic buffer populated on unknown beam / SHM error.
 * @err_cap:   Capacity of `@err_buf` in bytes.
 *
 * Return: `0` on success, `-1` if `@ctx` is NULL, an unknown beam is named, or SHM creation fails.
 */
int cacaosim_bench_bind_export_beams(
    cacaosim_bench_ctx_t *ctx,
    const char           *csv_beams,
    char                 *err_buf,
    size_t                err_cap);

/**
 * cacaosim_bench_find_beam() - Resolve a named optical beam to its slot index in ctx->beams[]
 * @ctx:  Analyzed or initialized bench context (may be NULL).
 * @name: Beam identifier (e.g. "b_pup", "b_post_stg2").
 *
 * Return: Beam slot index in `[0, ctx->n_beams - 1]`, or `-1` if not found / NULL args.
 */
int cacaosim_bench_find_beam(const cacaosim_bench_ctx_t *ctx, const char *name);

/**
 * cacaosim_bench_find_dm_stream() - Resolve a DM stream name or node id to its bound SHM IMAGE
 * @ctx:  Initialized bench context with `connect_shm == 1` (may be NULL).
 * @spec: DM node id or `in_cmd` stream name (e.g. `"dm01disp"`; `"none"` / empty returns NULL).
 *
 * Return: Pointer to the bound `IMAGE` handle, or `NULL` if unavailable / not found.
 */
IMAGE *cacaosim_bench_find_dm_stream(const cacaosim_bench_ctx_t *ctx, const char *spec);

/**
 * cacaosim_bench_reset_wfs_accum() - Reset subframe accumulators across all sensor nodes
 * @ctx: Initialized bench context (no-op if NULL).
 */
void cacaosim_bench_reset_wfs_accum(cacaosim_bench_ctx_t *ctx);

/**
 * cacaosim_bench_reset_fpcam_accum() - Reset subframe accumulators across all FPCAM nodes
 * @ctx: Initialized bench context (no-op if NULL).
 */
void cacaosim_bench_reset_fpcam_accum(cacaosim_bench_ctx_t *ctx);


#ifdef __cplusplus
}
#endif

#endif /* CACAOSIM_BENCH_API_H */
