// SPDX-FileCopyrightText: 2026 Olivier Guyon et al
//
// SPDX-License-Identifier: LGPL-3.0-or-later

/**
 * @file    tui_actions.c
 * @brief   Undo/redo ring, file save/editor hooks, arranger actions, and modal/mouse handlers
 */

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <unistd.h>

#include "tui/tui_internal.h"

/* ── Undo / Redo History Ring ─────────────────────────────────────────────── */

/**
 * cs_tui_push_undo() - Snapshot the current bench configuration and selection onto the undo history
 * @app: Master TUI application state (non-NULL)
 *
 * Role:
 *   Saves `app->cfg` and `app->sel_item` at `app->undo.pos` prior to any mutating action,
 *   truncating any forward redo branch (`count = pos`) and evicting the oldest snapshot if the
 *   `CS_UNDO_CAP` (24-step) buffer is full.
 *
 * Rationale:
 *   Capturing full value snapshots of `cacaosim_bench_cfg_t` before mutations makes every
 *   topological and parameter edit atomically reversible without maintaining complex per-operation
 *   inverse deltas, and also allows callers (`action_swap_arms`, inline parameter parser) to
 *   cleanly pop a speculative undo entry if validation rejects the edit.
 */
void cs_tui_push_undo(cs_tui_app_t *app)
{
    cs_undo_ring_t *u = &app->undo;
    /* Discard invalidated forward redo states when branching onto a new edit */
    if (u->pos < u->count)
    {
        u->count = u->pos;
    }
    if (u->count >= CS_UNDO_CAP)
    {
        memmove(&u->snaps[0], &u->snaps[1], (size_t) (CS_UNDO_CAP - 1) * sizeof(u->snaps[0]));
        memmove(&u->sel_item[0], &u->sel_item[1],
                (size_t) (CS_UNDO_CAP - 1) * sizeof(u->sel_item[0]));
        u->count = CS_UNDO_CAP - 1;
    }
    u->snaps[u->count]    = app->cfg;
    u->sel_item[u->count] = app->sel_item;
    u->count++;
    u->pos = u->count;
}

/**
 * cs_tui_do_undo() - Step backward one snapshot in the undo history ring
 * @app: Master TUI application state (non-NULL)
 *
 * Role:
 *   Restores the preceding `cacaosim_bench_cfg_t` and `sel_item` from `app->undo`, stashing the
 *   live tip state at `snaps[u->count]` when undoing from the newest state so
 *   `cs_tui_do_redo()` can recover it.
 *
 * Rationale:
 *   Stashing the live tip lazily on the first `u` press avoids keeping a duplicate copy of the
 *   current state on every edit while guaranteeing lossless round-trip `Undo` <-> `Redo` (`Ctrl+R`
 *   / `U`) across both parameter tweaks and multi-node topological splices.
 */
void cs_tui_do_undo(cs_tui_app_t *app)
{
    cs_undo_ring_t *u = &app->undo;
    if (u->pos <= 0)
    {
        cs_tui_log(app, 2, "Nothing to undo");
        return;
    }
    /* Preserve live post-edit state at the tail slot so Redo can return to it */
    if (u->pos == u->count && u->count < CS_UNDO_CAP)
    {
        u->snaps[u->count]    = app->cfg;
        u->sel_item[u->count] = app->sel_item;
    }
    u->pos--;
    app->cfg       = u->snaps[u->pos];
    app->sel_item  = u->sel_item[u->pos];
    app->dirty     = 1;
    app->ana_dirty = 1;
    cs_tui_log(app, 0, "Undo (%d/%d)", u->pos, u->count);
}

/**
 * cs_tui_do_redo() - Step forward one snapshot in the undo/redo history ring
 * @app: Master TUI application state (non-NULL)
 *
 * Role:
 *   Advances `app->undo.pos` and restores the stashed forward `cacaosim_bench_cfg_t` and
 *   `sel_item`, marking both disk state and optical analysis dirty.
 *
 * Rationale:
 *   Complements `cs_tui_do_undo()` so operators experimenting with alternative optical layouts
 *   or WFS samplings can toggle back and forth (`u` / `Ctrl+R`) while comparing flux and
 *   pixel-scale readouts in real time.
 */
void cs_tui_do_redo(cs_tui_app_t *app)
{
    cs_undo_ring_t *u = &app->undo;
    if (u->pos >= u->count)
    {
        cs_tui_log(app, 2, "Nothing to redo");
        return;
    }
    u->pos++;
    if (u->pos < CS_UNDO_CAP)
    {
        app->cfg       = u->snaps[u->pos];
        app->sel_item  = u->sel_item[u->pos];
        app->dirty     = 1;
        app->ana_dirty = 1;
        cs_tui_log(app, 0, "Redo (%d/%d)", u->pos, u->count);
    }
}

/* ── File Save / Load / External $EDITOR ──────────────────────────────────── */

/**
 * cs_tui_save_current_file() - Serialize and write `app->cfg` to disk and clear the modified flag
 * @app:  Master TUI application state (non-NULL)
 * @path: Destination `.bench` filesystem path (non-NULL)
 *
 * Role:
 *   Persists the active optical bench configuration via `cacaosim_bench_save_file()`, updates
 *   `app->file_path` and `app->disk_mtime_ns`, clears `app->dirty`, and logs a success or error
 *   toast.
 *
 * Rationale:
 *   Refreshing `app->disk_mtime_ns` immediately after writing prevents the main loop's external
 *   file watcher from misinterpreting the TUI's own save as an external modification.
 *
 * Return: 0 on success, -1 on file I/O or serialization failure.
 */
int cs_tui_save_current_file(cs_tui_app_t *app, const char *path)
{
    char ebuf[160] = { 0 };
    if (cacaosim_bench_save_file(path, &app->cfg, ebuf, sizeof(ebuf)) != 0)
    {
        cs_tui_log(app, 3, "Save failed: %s", ebuf);
        return -1;
    }
    snprintf(app->file_path, sizeof(app->file_path), "%s", path);
    app->disk_mtime_ns = cs_tui_stat_mtime_ns(path);
    app->dirty         = 0;
    cs_tui_log(app, 1, "Saved '%s' (%u optical elements)", path, app->cfg.n_nodes);
    return 0;
}

/**
 * cs_tui_trigger_save() - Save directly to the bound `.bench` path or open the Save-As path prompt
 * @app:     Master TUI application state (non-NULL)
 * @save_as: Non-zero (`A` hotkey) to force the `CS_MODAL_SAVE` path dialog; 0 (`s` / `Ctrl+S`)
 *           to overwrite `app->file_path` directly when already bound
 *
 * Role:
 *   Implements both quick save (`s` / `Ctrl+S` / `[s:Save]`) and explicit Save-As (`A`), seeding
 *   the modal text field with `"custom_ao.bench"` when working from an unnamed in-memory preset.
 *
 * Rationale:
 *   Eliminates repetitive confirmation dialogs during iterative parameter tuning once a file path
 *   is established, while still prompting cleanly before creating the first file on disk.
 */
void cs_tui_trigger_save(cs_tui_app_t *app, int save_as)
{
    if (!save_as && app->file_path[0] != '\0')
    {
        cs_tui_save_current_file(app, app->file_path);
        return;
    }
    app->modal = CS_MODAL_SAVE;
    snprintf(app->modal_input, sizeof(app->modal_input), "%s",
             app->file_path[0] ? app->file_path : "custom_ao.bench");
    app->modal_cursor = (int) strlen(app->modal_input);
}

/**
 * cs_tui_trigger_external_editor() - Hand off the `.bench` file to `$VISUAL` / `$EDITOR` and
 *   reload it
 * @app:    Master TUI application state (non-NULL)
 * @tty_fd: In/out pointer to the active controlling TTY file descriptor (reopened on return)
 *
 * Role:
 *   Flushes `app->cfg` to disk, exits raw alternate-screen terminal mode (`cs_tui_term_exit()`),
 *   invokes `$VISUAL`, `$EDITOR`, or `"vi"` synchronously on the `.bench` file, re-enters raw
 *   SGR-mouse TUI mode (`cs_tui_term_enter()`), and parses the edited file onto the undo stack.
 *
 * Rationale:
 *   Interactive GUI builders excel at visual wiring and stepping single parameters, whereas text
 *   editors excel at bulk search-and-replace or commenting sections. Cleanly releasing and
 *   reacquiring raw `termios` + alternate screen state lets both workflows coexist seamlessly,
 *   while keeping the pre-edit `app->cfg` intact if the user introduces a syntax error in Vim.
 */
void cs_tui_trigger_external_editor(cs_tui_app_t *app, int *tty_fd)
{
    char target[512];
    if (app->file_path[0] != '\0')
    {
        snprintf(target, sizeof(target), "%s", app->file_path);
    }
    else
    {
        snprintf(target, sizeof(target), "custom_ao.bench");
    }
    if (cs_tui_save_current_file(app, target) != 0)
    {
        return;
    }

    const char *ed = getenv("VISUAL");
    if (ed == NULL || ed[0] == '\0')
    {
        ed = getenv("EDITOR");
    }
    if (ed == NULL || ed[0] == '\0')
    {
        ed = "vi";
    }

    /* Leave raw/alt-screen mode so the interactive text editor owns the terminal cleanly */
    cs_tui_term_exit();
    char cmd[1200];
    snprintf(cmd, sizeof(cmd), "%.256s \"%.500s\"", ed, target);
    int rc = system(cmd);
    (void) rc;

    /* Re-enter raw TUI mode and query potentially resized terminal dimensions */
    int cols = app->scr.cols, rows = app->scr.rows;
    *tty_fd = cs_tui_term_enter(&cols, &rows);
    cs_scr_resize(&app->scr, cols, rows);

    cacaosim_bench_cfg_t loaded;
    char                 ebuf[160] = { 0 };
    if (cacaosim_bench_load_file(target, &loaded, ebuf, sizeof(ebuf)) == 0)
    {
        cs_tui_push_undo(app);
        app->cfg           = loaded;
        app->disk_mtime_ns = cs_tui_stat_mtime_ns(target);
        app->dirty         = 0;
        app->ana_dirty     = 1;
        if (app->sel_item > (int) app->cfg.n_nodes)
        {
            app->sel_item = (int) app->cfg.n_nodes;
        }
        cs_tui_log(app, 1, "Reloaded '%s' from editor", target);
    }
    else
    {
        cs_tui_log(app, 3, "Syntax error in edited file: %s", ebuf);
    }
}

/* ── Arranger & Inspector Actions ─────────────────────────────────────────── */

/**
 * cs_tui_action_open_add_modal() - Open the 9-type `ADD OPTICAL ELEMENT` wizard modal
 * @app: Master TUI application state (non-NULL)
 *
 * Role:
 *   Activates `CS_MODAL_ADD` with the cursor on item `0` (`[dm]`) and `modal_beam_idx = -1`
 *   (`AUTO` smart topological splice downstream of the currently selected element).
 *
 * Rationale:
 *   Defaulting `modal_beam_idx` to `-1` (`AUTO`) enables two-keystroke hardware insertion (`a`
 *   followed by `1`..`9`) that splices inline optics into the active beam chain automatically,
 *   while still letting the user press `Tab` to target any explicit named beam arm.
 */
void cs_tui_action_open_add_modal(cs_tui_app_t *app)
{
    app->modal          = CS_MODAL_ADD;
    app->modal_sel      = 0;
    app->modal_beam_idx = -1;
}

/**
 * cs_tui_action_commit_add() - Instantiate and splice a newly chosen optical element into the bench
 * @app:    Master TUI application state (non-NULL)
 * @choice: Catalog row index `[0..8]` selected in `CS_MODAL_ADD` (`1` selects 2-axis TTM mode)
 *
 * Role:
 *   Translates the 9-entry UI catalog index into `(cacaosim_node_kind_t, submode)`, records an
 *   undo snapshot, invokes `cacaosim_bench_add_node()` with either automatic downstream splicing
 *   or the user-selected override beam, and focuses the newly inserted element.
 *
 * Rationale:
 *   Exposing 2-axis Tip-Tilt Mirrors (`choice == 1`, `CACAOSIM_NODE_DM` with `submode = 1`) as a
 *   first-class peer alongside zonal DMs (`choice == 0`) matches physical AO bench mental models
 *   without requiring users to add a generic DM and manually toggle `dm_mode` afterward.
 */
void cs_tui_action_commit_add(cs_tui_app_t *app, int choice)
{
    static const cacaosim_node_kind_t kinds[11] = {
        CACAOSIM_NODE_DM,     CACAOSIM_NODE_DM,     CACAOSIM_NODE_SPLITTER,
        CACAOSIM_NODE_CORO,   CACAOSIM_NODE_PYRWFS, CACAOSIM_NODE_SHWFS,
        CACAOSIM_NODE_ZWFS,   CACAOSIM_NODE_FPCAM,  CACAOSIM_NODE_WFE,
        CACAOSIM_NODE_ADC,    CACAOSIM_NODE_OPTIC,
    };
    if (choice < 0 || choice >= 11)
    {
        return;
    }
    char     beams[CACAOSIM_BENCH_MAX_BEAMS][CACAOSIM_BENCH_NAME_LEN];
    uint32_t nb    = cacaosim_bench_list_beams(&app->cfg, beams, CACAOSIM_BENCH_MAX_BEAMS);
    const char *tb = (app->modal_beam_idx >= 0 && (uint32_t) app->modal_beam_idx < nb)
                         ? beams[app->modal_beam_idx]
                         : NULL;

    cs_tui_push_undo(app);
    int after = (app->sel_item <= 0) ? -1 : (app->sel_item - 1);
    int idx   = cacaosim_bench_add_node(&app->cfg, kinds[choice], (choice == 1) ? 1 : 0, after, tb);
    app->modal = CS_MODAL_NONE;
    if (idx < 0)
    {
        cs_tui_log(app, 3, "Bench node table full (max %d elements)", CACAOSIM_BENCH_MAX_NODES);
        return;
    }
    app->sel_item  = idx + 1;
    app->dirty     = 1;
    app->ana_dirty = 1;
    cs_tui_log(app, 1, "Inserted [%s] (in=%s)", app->cfg.nodes[idx].id,
               app->cfg.nodes[idx].in_beam);
}

/**
 * cs_tui_action_clone_selected() - Duplicate the currently selected optical element with fresh
 *   IDs/streams
 * @app: Master TUI application state (non-NULL)
 *
 * Role:
 *   Validates that a concrete node `[1..n_nodes]` (not `[0]` entrance telescope) is selected,
 *   pushes an undo snapshot, and delegates to `cacaosim_bench_clone_node()` to create an
 *   auto-numbered copy spliced in series (for inline elements) or parallel (for sensors).
 *
 * Rationale:
 *   Multi-stage benches frequently pair nearly identical woofer/tweeter DMs, dual science cameras,
 *   or twin WFS arms; cloning preserves custom detector/servo settings while automatically minting
 *   collision-free section IDs and `MILK_SHM_DIR` stream names.
 */
void cs_tui_action_clone_selected(cs_tui_app_t *app)
{
    if (app->sel_item <= 0 || (uint32_t) (app->sel_item - 1) >= app->cfg.n_nodes)
    {
        cs_tui_log(app, 2, "Select an optical element [1..N] to duplicate");
        return;
    }
    cs_tui_push_undo(app);
    int idx = cacaosim_bench_clone_node(&app->cfg, (uint32_t) (app->sel_item - 1));
    if (idx >= 0)
    {
        app->sel_item  = idx + 1;
        app->dirty     = 1;
        app->ana_dirty = 1;
        cs_tui_log(app, 1, "Duplicated -> [%s]", app->cfg.nodes[idx].id);
    }
}

/**
 * cs_tui_action_delete_selected() - Remove the selected element and heal upstream/downstream
 *   beam links
 * @app: Master TUI application state (non-NULL)
 *
 * Role:
 *   Guards the mandatory entrance `[bench]` root and the last remaining optical node against
 *   deletion, records an undo snapshot, and calls `cacaosim_bench_remove_node()` to delete the
 *   element while re-bridging downstream consumers onto its `in_beam`.
 *
 * Rationale:
 *   Without automatic beam bridging, deleting an inline DM or WFE map in the middle of an optical
 *   relay would orphan every downstream beamsplitter, coronagraph, and camera. Healing links
 *   inside `cacaosim_bench_remove_node()` keeps the bench DAG valid after single-key (`d` / `Del`)
 *   deletions.
 */
void cs_tui_action_delete_selected(cs_tui_app_t *app)
{
    if (app->sel_item <= 0 || (uint32_t) (app->sel_item - 1) >= app->cfg.n_nodes)
    {
        cs_tui_log(app, 2, "Entrance [bench] telescope cannot be deleted");
        return;
    }
    if (app->cfg.n_nodes <= 1u)
    {
        cs_tui_log(app, 2, "Bench must retain at least 1 optical element");
        return;
    }
    char rem_id[64];
    snprintf(rem_id, sizeof(rem_id), "%s", app->cfg.nodes[app->sel_item - 1].id);
    cs_tui_push_undo(app);
    if (cacaosim_bench_remove_node(&app->cfg, (uint32_t) (app->sel_item - 1)) == 0)
    {
        if (app->sel_item > (int) app->cfg.n_nodes)
        {
            app->sel_item = (int) app->cfg.n_nodes;
        }
        app->dirty     = 1;
        app->ana_dirty = 1;
        cs_tui_log(app, 1, "Removed [%s] and bridged downstream beams", rem_id);
    }
}

/**
 * cs_tui_action_move_selected() - Reorder the selected element upstream (`-1`) or downstream (`+1`)
 * @app: Master TUI application state (non-NULL)
 * @dir: Direction to move (`< 0` for upstream `[K / Shift+Up]`, `> 0` for downstream `[J]`)
 *
 * Role:
 *   Attempts to move the selected optical node via `cacaosim_bench_move_node()` (which optically
 *   swaps inline serial neighbors' beam links as well as array order) and commits an undo entry
 *   only when a valid move actually occurred (`nidx >= 0`).
 *
 * Rationale:
 *   Holding a temporary `before` copy so `cs_tui_push_undo()` is recorded only when `nidx >= 0`
 *   prevents no-op boundary presses (e.g., pressing `Shift+Up` on the very first element) from
 *   polluting the 24-step undo ring with duplicate snapshots.
 */
void cs_tui_action_move_selected(cs_tui_app_t *app, int dir)
{
    if (app->sel_item <= 0 || (uint32_t) (app->sel_item - 1) >= app->cfg.n_nodes)
    {
        return;
    }
    cacaosim_bench_cfg_t before = app->cfg;
    int                  prev_s = app->sel_item;
    int nidx = cacaosim_bench_move_node(&app->cfg, (uint32_t) (app->sel_item - 1), dir);
    if (nidx >= 0)
    {
        cacaosim_bench_cfg_t moved = app->cfg;
        app->cfg                   = before;
        app->sel_item              = prev_s;
        cs_tui_push_undo(app);
        app->cfg       = moved;
        app->sel_item  = nidx + 1;
        app->dirty     = 1;
        app->ana_dirty = 1;
        cs_tui_log(app, 1, "Moved [%s] %s", app->cfg.nodes[nidx].id,
                   (dir < 0) ? "upstream" : "downstream");
    }
}

/**
 * cs_tui_action_swap_arms() - Swap the two downstream output arms of a Beamsplitter or Coronagraph
 * @app: Master TUI application state (non-NULL)
 *
 * Role:
 *   Invokes `cacaosim_bench_swap_branches()` on the selected node (`x` hotkey or `[Swp]` button)
 *   to exchange `out_refl` <-> `out_trans` on a splitter or `out_beam` <-> `out_lowfs` on a
 *   coronagraph, rolling back the speculative undo snapshot if the element is single-output.
 *
 * Rationale:
 *   When flipping a shortpass/longpass dichroic between WFS Reflection vs. Science Transmission,
 *   manually renaming two beam strings across multiple downstream nodes is tedious and error-prone
 *   due to intermediate collision states; atomic branch swapping completes it in one keystroke.
 */
void cs_tui_action_swap_arms(cs_tui_app_t *app)
{
    if (app->sel_item <= 0 || (uint32_t) (app->sel_item - 1) >= app->cfg.n_nodes)
    {
        cs_tui_log(app, 2, "Select a Beamsplitter or Coronagraph to swap output arms");
        return;
    }
    cs_tui_push_undo(app);
    if (cacaosim_bench_swap_branches(&app->cfg, (uint32_t) (app->sel_item - 1)) == 0)
    {
        app->dirty     = 1;
        app->ana_dirty = 1;
        cs_tui_log(app, 1, "Swapped downstream output arms on [%s]",
                   app->cfg.nodes[app->sel_item - 1].id);
    }
    else
    {
        app->undo.pos--;
        app->undo.count--;
        cs_tui_log(app, 2, "Selected element has only one output arm");
    }
}

/**
 * cs_tui_action_open_wire_modal() - Open the `WIRE UPSTREAM OPTICAL BEAM` picker for the selected
 *   node
 * @app: Master TUI application state (non-NULL)
 *
 * Role:
 *   Enumerates all available optical beams in `app->cfg`, pre-highlights the selected element's
 *   current `in_beam`, and activates `CS_MODAL_WIRE` (`w` hotkey or `[w:Wire Beam]` button).
 *
 * Rationale:
 *   Presenting every upstream beam alongside its live 32-bin spectrum bar, mean wavelength, and
 *   total photon flux (`ph/s`) eliminates typos when re-routing sensors across beamsplitter arms
 *   and immediately shows whether the target arm carries light in the sensor's passband.
 */
void cs_tui_action_open_wire_modal(cs_tui_app_t *app)
{
    if (app->sel_item <= 0 || (uint32_t) (app->sel_item - 1) >= app->cfg.n_nodes)
    {
        cs_tui_log(app, 2, "Select an optical element [1..N] to rewire its input beam");
        return;
    }
    char     beams[CACAOSIM_BENCH_MAX_BEAMS][CACAOSIM_BENCH_NAME_LEN];
    uint32_t nb = cacaosim_bench_list_beams(&app->cfg, beams, CACAOSIM_BENCH_MAX_BEAMS);
    app->modal_sel = 0;
    for (uint32_t i = 0; i < nb; i++)
    {
        if (strcmp(beams[i], app->cfg.nodes[app->sel_item - 1].in_beam) == 0)
        {
            app->modal_sel = (int) i;
            break;
        }
    }
    app->modal = CS_MODAL_WIRE;
}

/**
 * cs_tui_start_param_edit() - Activate parameter editing, enum/boolean cycling, or beam wiring
 * @app: Master TUI application state (non-NULL)
 *
 * Role:
 *   Handles `Enter`, `Space`, or second-click activation on the highlighted row in the Parameter
 *   Inspector:
 *     - `CS_PTYPE_BEAM`: Opens `CS_MODAL_WIRE` via `cs_tui_action_open_wire_modal()`.
 *     - `CS_PTYPE_BOOL` / `CS_PTYPE_ENUM`: Immediately steps/toggles to the next valid discrete
 *       option with undo support.
 *     - Numeric / String / ID fields: Populates `app->edit_buf` with the formatted current value
 *       and enters inline text editing mode (`app->editing = 1`).
 *
 * Rationale:
 *   Dispatching by `cs_ptype_t` avoids forcing users to type `"true"` or memorize enum strings
 *   such as `"dichroic_lp"`, while giving full free-form numeric and SHM-name text entry where
 *   needed.
 */
void cs_tui_start_param_edit(cs_tui_app_t *app)
{
    if (app->param_sel < 0 || app->param_sel >= app->n_params)
    {
        return;
    }
    const cs_param_desc_t *pd = &app->params[app->param_sel];
    if (pd->type == CS_PTYPE_BEAM)
    {
        cs_tui_action_open_wire_modal(app);
        return;
    }
    if (pd->type == CS_PTYPE_BOOL || pd->type == CS_PTYPE_ENUM)
    {
        char ebuf[128] = { 0 };
        cs_tui_push_undo(app);
        if (cs_param_step(&app->cfg, app->sel_item, pd, 1, 0, ebuf, sizeof(ebuf)) == 0)
        {
            app->dirty     = 1;
            app->ana_dirty = 1;
        }
        return;
    }
    cs_param_format_val(&app->cfg, app->sel_item, pd, app->edit_buf, sizeof(app->edit_buf));
    app->edit_cursor = (int) strlen(app->edit_buf);
    app->editing     = 1;
}

/* ── Modal & Keyboard / Mouse Event Dispatch ──────────────────────────────── */

/**
 * cs_tui_handle_modal_event() - Process keyboard and synthesized modal input while a popup is
 *   active
 * @app: Master TUI application state with `app->modal != CS_MODAL_NONE` (non-NULL)
 * @ev:  Decoded keyboard, paste, or right-click dismiss event (non-NULL)
 *
 * Role:
 *   Captures all input while a modal dialog (`CS_MODAL_ADD`, `CS_MODAL_WIRE`, `CS_MODAL_PRESET`,
 *   `CS_MODAL_SAVE`, `CS_MODAL_OPEN`, `CS_MODAL_THEME`, `CS_MODAL_CONFIRM`, or `CS_MODAL_HELP`)
 *   is open, handling `Esc` / right-click cancellation, path text entry + bracketed paste, `1..9`
 *   quick-select hotkeys, `Tab` target-beam cycling, and `Enter` confirmation.
 *
 * Rationale:
 *   Isolating modal event handling into a dedicated state-machine handler prevents modal keystrokes
 *   (such as typing `'d'` or `'q'` inside a `.bench` filename prompt) from leaking through to
 *   destructive global workspace shortcuts. In `CS_MODAL_WIRE`, candidate beam connections are
 *   trial-analyzed on a scratch `cacaosim_bench_cfg_t` copy via `cacaosim_bench_analyze()` before
 *   committing, actively rejecting topological feedback cycles with an explanatory error toast.
 */
void cs_tui_handle_modal_event(cs_tui_app_t *app, const cs_input_ev_t *ev)
{
    /* Universal modal cancel: Escape key or SGR right mouse click */
    if (ev->key == CS_KEY_ESC || (ev->key == CS_KEY_MOUSE && ev->mbtn == CS_MOUSE_RIGHT))
    {
        app->modal = CS_MODAL_NONE;
        return;
    }

    /* Single-line path prompt modals: Save (.bench) and Open (.bench) */
    if (app->modal == CS_MODAL_SAVE || app->modal == CS_MODAL_OPEN)
    {
        if (ev->key == CS_KEY_ENTER)
        {
            if (app->modal == CS_MODAL_SAVE)
            {
                cs_tui_save_current_file(app, app->modal_input);
            }
            else
            {
                cacaosim_bench_cfg_t loaded;
                char                 ebuf[160] = { 0 };
                if (cacaosim_bench_load_file(app->modal_input, &loaded, ebuf, sizeof(ebuf)) == 0)
                {
                    cs_tui_push_undo(app);
                    app->cfg = loaded;
                    snprintf(app->file_path, sizeof(app->file_path), "%s", app->modal_input);
                    app->disk_mtime_ns = cs_tui_stat_mtime_ns(app->file_path);
                    app->dirty         = 0;
                    app->sel_item      = 0;
                    app->ana_dirty     = 1;
                    cs_tui_log(app, 1, "Loaded '%s'", app->file_path);
                }
                else
                {
                    cs_tui_log(app, 3, "Open failed: %s", ebuf);
                }
            }
            app->modal = CS_MODAL_NONE;
        }
        else if (ev->key == CS_KEY_BACKSPACE)
        {
            size_t l = strlen(app->modal_input);
            if (l > 0u)
            {
                app->modal_input[l - 1u] = '\0';
            }
        }
        else if (ev->key == CS_KEY_PASTE)
        {
            size_t l = strlen(app->modal_input);
            snprintf(app->modal_input + l, sizeof(app->modal_input) - l, "%s", ev->paste);
        }
        else if (ev->key >= 32 && ev->key < 127)
        {
            size_t l = strlen(app->modal_input);
            if (l + 1u < sizeof(app->modal_input))
            {
                app->modal_input[l]      = (char) ev->key;
                app->modal_input[l + 1u] = '\0';
            }
        }
        return;
    }

    /* Unsaved-changes confirmation gate before quitting (act=1) or loading a preset (act=2) */
    if (app->modal == CS_MODAL_CONFIRM)
    {
        if (ev->key == 'y' || ev->key == 'Y' || ev->key == CS_KEY_ENTER)
        {
            int act    = app->confirm_action;
            app->modal = CS_MODAL_NONE;
            if (act == 1)
            {
                app->running = 0;
            }
            else if (act == 2)
            {
                cs_tui_push_undo(app);
                cacaosim_bench_preset(&app->cfg, app->pending_preset);
                app->sel_item  = 0;
                app->dirty     = 1;
                app->ana_dirty = 1;
                cs_tui_log(app, 1, "Loaded preset '%s'",
                           cacaosim_bench_preset_name(app->pending_preset));
            }
        }
        else if (ev->key == 'n' || ev->key == 'N')
        {
            app->modal = CS_MODAL_NONE;
        }
        return;
    }

    if (app->modal == CS_MODAL_HELP)
    {
        if (ev->key == '?')
        {
            app->opt_search[0] = '\0';
            app->opt_scroll    = 0;
            app->opt_sel       = 0;
            app->modal         = CS_MODAL_OPTIONS;
        }
        else if (ev->key == 'h' || ev->key == 'H' || ev->key == 'q' || ev->key == CS_KEY_F1 ||
                 ev->key == CS_KEY_ENTER)
        {
            app->modal = CS_MODAL_NONE;
        }
        return;
    }

    if (app->modal == CS_MODAL_OPTIONS)
    {
        if (ev->key == CS_KEY_ENTER)
        {
            app->modal = CS_MODAL_NONE;
        }
        else if (ev->key == CS_KEY_UP)
        {
            if (app->opt_sel > 0)
            {
                app->opt_sel--;
            }
        }
        else if (ev->key == CS_KEY_DOWN)
        {
            app->opt_sel++;
        }
        else if (ev->key == CS_KEY_PGUP)
        {
            app->opt_sel = (app->opt_sel > 10) ? (app->opt_sel - 10) : 0;
        }
        else if (ev->key == CS_KEY_PGDN)
        {
            app->opt_sel += 10;
        }
        else if (ev->key == 21) /* Ctrl+U: clear filter */
        {
            app->opt_search[0] = '\0';
            app->opt_sel       = 0;
            app->opt_scroll    = 0;
        }
        else if (ev->key == CS_KEY_BACKSPACE)
        {
            size_t l = strlen(app->opt_search);
            if (l > 0u)
            {
                app->opt_search[l - 1u] = '\0';
                app->opt_sel            = 0;
                app->opt_scroll         = 0;
            }
        }
        else if (ev->key >= 32 && ev->key < 127)
        {
            size_t l = strlen(app->opt_search);
            if (l + 1u < sizeof(app->opt_search))
            {
                app->opt_search[l]      = (char) ev->key;
                app->opt_search[l + 1u] = '\0';
                app->opt_sel            = 0;
                app->opt_scroll         = 0;
            }
        }
        return;
    }

    /* List-selection modals: Add Element, Wire Beam, Preset Gallery, and Color Theme */
    int max_items = 1;
    if (app->modal == CS_MODAL_ADD)
    {
        max_items = 11;
    }
    else if (app->modal == CS_MODAL_PRESET)
    {
        max_items = CACAOSIM_PRESET_COUNT;
    }
    else if (app->modal == CS_MODAL_THEME)
    {
        max_items = CACAOSIM_THEME_COUNT;
    }
    else if (app->modal == CS_MODAL_WIRE)
    {
        char beams[CACAOSIM_BENCH_MAX_BEAMS][CACAOSIM_BENCH_NAME_LEN];
        max_items = (int) cacaosim_bench_list_beams(&app->cfg, beams, CACAOSIM_BENCH_MAX_BEAMS);
    }

    if (ev->key == CS_KEY_UP || ev->key == 'k')
    {
        app->modal_sel = (app->modal_sel + max_items - 1) % max_items;
    }
    else if (ev->key == CS_KEY_DOWN || ev->key == 'j')
    {
        app->modal_sel = (app->modal_sel + 1) % max_items;
    }
    else if (app->modal == CS_MODAL_ADD && ev->key == CS_KEY_TAB)
    {
        /* Cycle target input beam override: AUTO (-1) -> beam[0] -> ... -> beam[nb-1] -> AUTO */
        char     beams[CACAOSIM_BENCH_MAX_BEAMS][CACAOSIM_BENCH_NAME_LEN];
        uint32_t nb = cacaosim_bench_list_beams(&app->cfg, beams, CACAOSIM_BENCH_MAX_BEAMS);
        app->modal_beam_idx++;
        if (app->modal_beam_idx >= (int) nb)
        {
            app->modal_beam_idx = -1;
        }
    }
    else if (app->modal == CS_MODAL_THEME && (ev->key == 'a' || ev->key == 'A'))
    {
        app->scr.ascii_only = !app->scr.ascii_only;
        app->scr.force_full = 1;
    }
    else if (ev->key >= '1' && ev->key <= '9' && (ev->key - '1') < max_items)
    {
        /* Numeric accelerator 1..9 selects and immediately confirms the corresponding row */
        app->modal_sel = ev->key - '1';
        cs_input_ev_t enter_ev;
        memset(&enter_ev, 0, sizeof(enter_ev));
        enter_ev.key = CS_KEY_ENTER;
        cs_tui_handle_modal_event(app, &enter_ev);
    }
    else if (ev->key == CS_KEY_ENTER)
    {
        if (app->modal == CS_MODAL_ADD)
        {
            cs_tui_action_commit_add(app, app->modal_sel);
        }
        else if (app->modal == CS_MODAL_WIRE)
        {
            char     beams[CACAOSIM_BENCH_MAX_BEAMS][CACAOSIM_BENCH_NAME_LEN];
            uint32_t nb = cacaosim_bench_list_beams(&app->cfg, beams, CACAOSIM_BENCH_MAX_BEAMS);
            if (app->sel_item > 0 && (uint32_t) app->modal_sel < nb)
            {
                /* Trial-validate candidate beam connection so DAG cycles are caught cleanly */
                cacaosim_bench_cfg_t trial = app->cfg;
                snprintf(trial.nodes[app->sel_item - 1].in_beam,
                         sizeof(trial.nodes[app->sel_item - 1].in_beam), "%s",
                         beams[app->modal_sel]);
                cacaosim_bench_ctx_t tctx;
                char                 ebuf[160] = { 0 };
                if (cacaosim_bench_analyze(&tctx, &trial, ebuf, sizeof(ebuf)) != 0)
                {
                    cs_tui_log(app, 3, "Invalid wiring (%s)", ebuf);
                }
                else
                {
                    cs_tui_push_undo(app);
                    app->cfg       = trial;
                    app->dirty     = 1;
                    app->ana_dirty = 1;
                    cs_tui_log(app, 1, "Connected [%s].in -> '%s'",
                               app->cfg.nodes[app->sel_item - 1].id, beams[app->modal_sel]);
                }
            }
            app->modal = CS_MODAL_NONE;
        }
        else if (app->modal == CS_MODAL_PRESET)
        {
            int pid    = app->modal_sel;
            app->modal = CS_MODAL_NONE;
            if (app->dirty)
            {
                app->pending_preset = pid;
                app->confirm_action = 2;
                app->modal          = CS_MODAL_CONFIRM;
            }
            else
            {
                cs_tui_push_undo(app);
                cacaosim_bench_preset(&app->cfg, pid);
                app->sel_item  = 0;
                app->dirty     = 1;
                app->ana_dirty = 1;
                cs_tui_log(app, 1, "Loaded preset '%s'", cacaosim_bench_preset_name(pid));
            }
        }
        else if (app->modal == CS_MODAL_THEME)
        {
            app->opts.theme     = app->modal_sel;
            app->scr.force_full = 1;
            app->modal          = CS_MODAL_NONE;
            cs_tui_log(app, 0, "Theme set to '%s'", cs_tui_get_palette(app->opts.theme)->name);
        }
    }
}

/**
 * cs_tui_handle_mouse_event() - Dispatch SGR 1006 mouse motion, wheel scroll, drag, and click
 *   events
 * @app: Master TUI application state containing the latest frame's `app->hits[]` table (non-NULL)
 * @ev:  Decoded mouse event with 0-based `(mx, my)` cell coordinates and `mbtn` / `mrelease`
 *
 * Role:
 *   Updates hover coordinates `(app->mouse_x, app->mouse_y)` for tooltip rendering, resizes split
 *   pane dividers (`left_w`, `schem_h_pct`) during left-drag gestures, routes scroll-wheel ticks
 *   to whichever pane or modal lies beneath the pointer, and resolves left-button clicks against
 *   `app->hits[]` in front-to-back z-order.
 *
 * Rationale:
 *   Routing wheel scrolling by pointer position (`ev->mx < app->left_w` vs. Schematic vs.
 *   Inspector) lets users scroll any pane without clicking to change keyboard focus first.
 *   Scanning `app->hits[]` from `n_hits - 1` down to `0` ensures floating modal buttons and rows
 *   intercept clicks before underlying panes, and clicking outside modal buttons while a modal is
 *   open never triggers background actions.
 */
void cs_tui_handle_mouse_event(cs_tui_app_t *app, const cs_input_ev_t *ev)
{
    app->mouse_x = ev->mx;
    app->mouse_y = ev->my;

    /* Pure pointer motion only updates hover tooltip coordinates */
    if (ev->mbtn == CS_MOUSE_MOVE)
    {
        return;
    }
    if (ev->mrelease)
    {
        app->drag_split = 0;
        return;
    }
    /* Active pane-splitter drag: clamp widths/percentages so no pane collapses below usability */
    if (ev->mbtn == CS_MOUSE_DRAG_LEFT && app->drag_split != 0)
    {
        if (app->drag_split == 1)
        {
            int nw = ev->mx + 1;
            if (nw >= 26 && nw <= app->scr.cols - 42)
            {
                app->left_w = nw;
            }
        }
        else if (app->drag_split == 2)
        {
            int bh  = app->scr.rows - 4;
            int pct = ((ev->my - 2) * 100) / (bh > 1 ? bh : 1);
            if (pct >= 28 && pct <= 72)
            {
                app->schem_h_pct = pct;
            }
        }
        return;
    }

    /* Scroll wheel: dispatch contextually to active modal, view, or pane under cursor */
    if (ev->mbtn == CS_MOUSE_WHEEL_UP || ev->mbtn == CS_MOUSE_WHEEL_DOWN)
    {
        int d = (ev->mbtn == CS_MOUSE_WHEEL_UP) ? -1 : 1;
        if (app->modal != CS_MODAL_NONE)
        {
            cs_input_ev_t kev = { .key = (d < 0) ? CS_KEY_UP : CS_KEY_DOWN };
            cs_tui_handle_modal_event(app, &kev);
            return;
        }
        if (app->view == CACAOSIM_TUI_VIEW_SOURCE)
        {
            app->source_scroll += d * 3;
            return;
        }
        if (app->view == CACAOSIM_TUI_VIEW_TABLES)
        {
            int nt            = app->table_scroll + d * 2;
            app->table_scroll = (nt > 0) ? nt : 0;
            return;
        }
        if (app->view == CACAOSIM_TUI_VIEW_STATUS)
        {
            int ns             = app->status_scroll + d * 2;
            app->status_scroll = (ns > 0) ? ns : 0;
            return;
        }
        if (app->view == CACAOSIM_TUI_VIEW_SCHEMATIC)
        {
            app->schem_scroll_y = (app->schem_scroll_y + d * 2 > 0) ? (app->schem_scroll_y + d * 2)
                                                                    : 0;
            return;
        }
        if (app->view == CACAOSIM_TUI_VIEW_BUILDER)
        {
            if (ev->mx < app->left_w)
            {
                int ni = app->sel_item + d;
                if (ni >= 0 && ni <= (int) app->cfg.n_nodes)
                {
                    app->sel_item = ni;
                }
            }
            else
            {
                int sh = ((app->scr.rows - 4) * app->schem_h_pct) / 100;
                if (ev->my < 2 + sh)
                {
                    int ny              = app->schem_scroll_y + d * 2;
                    app->schem_scroll_y = (ny > 0) ? ny : 0;
                }
                else if (app->n_params > 0)
                {
                    int np = app->param_sel + d;
                    if (np >= 0 && np < app->n_params)
                    {
                        app->param_sel = np;
                    }
                }
            }
        }
        return;
    }

    if (ev->mbtn != CS_MOUSE_LEFT)
    {
        return;
    }

    /* Hit-test from frontmost (latest drawn) to backmost (earliest drawn) */
    for (int i = app->n_hits - 1; i >= 0; i--)
    {
        const cs_hit_t *h = &app->hits[i];
        if (ev->mx < h->x || ev->mx >= h->x + h->w || ev->my < h->y || ev->my >= h->y + h->h)
        {
            continue;
        }

        if (app->modal != CS_MODAL_NONE)
        {
            if (h->kind == CS_HIT_MODAL_ROW)
            {
                if (app->modal == CS_MODAL_OPTIONS)
                {
                    app->opt_sel = h->arg;
                }
                else
                {
                    app->modal_sel = h->arg;
                    cs_input_ev_t kev = { .key = CS_KEY_ENTER };
                    cs_tui_handle_modal_event(app, &kev);
                }
            }
            else if (h->kind == CS_HIT_MODAL_OK)
            {
                cs_input_ev_t kev = { .key = CS_KEY_ENTER };
                cs_tui_handle_modal_event(app, &kev);
            }
            else if (h->kind == CS_HIT_MODAL_CANCEL)
            {
                app->modal = CS_MODAL_NONE;
            }
            else if (h->kind == CS_HIT_MODAL_EXTRA)
            {
                cs_input_ev_t kev = { .key = CS_KEY_TAB };
                cs_tui_handle_modal_event(app, &kev);
            }
            return;
        }

        switch (h->kind)
        {
        case CS_HIT_VIEW_TAB:
            app->editing = 0;
            app->view    = h->arg;
            break;
        case CS_HIT_HELP_BTN:
            app->modal = CS_MODAL_HELP;
            break;
        case CS_HIT_ACT_OPTREF:
            app->opt_search[0] = '\0';
            app->opt_scroll    = 0;
            app->opt_sel       = 0;
            app->modal         = CS_MODAL_OPTIONS;
            break;
        case CS_HIT_ACT_ADVANCED:
            app->editing       = 0;
            app->show_advanced = !app->show_advanced;
            app->param_sel     = 0;
            app->param_scroll  = 0;
            cs_tui_log(app, 0, "Inspector Advanced options %s",
                       app->show_advanced ? "SHOWN" : "HIDDEN");
            break;
        case CS_HIT_ELEM_ROW:
            app->editing  = 0;
            app->sel_item = h->arg;
            app->focus    = CS_FOCUS_ELEMS;
            break;
        case CS_HIT_SCHEM_NODE:
            app->editing  = 0;
            app->sel_item = h->arg;
            app->focus    = CS_FOCUS_SCHEM;
            break;
        case CS_HIT_SUBTAB:
            app->editing   = 0;
            app->subtab    = h->arg;
            app->param_sel = 0;
            app->focus     = CS_FOCUS_PARAMS;
            break;
        case CS_HIT_PARAM_ROW:
            /* First click selects parameter row; clicking an already-selected row edits/steps it */
            app->focus = CS_FOCUS_PARAMS;
            if (app->param_sel == h->arg && !app->editing)
            {
                cs_tui_start_param_edit(app);
            }
            else
            {
                app->editing   = 0;
                app->param_sel = h->arg;
            }
            break;
        case CS_HIT_ACT_ADD:
            cs_tui_action_open_add_modal(app);
            break;
        case CS_HIT_ACT_CLONE:
            cs_tui_action_clone_selected(app);
            break;
        case CS_HIT_ACT_UP:
            cs_tui_action_move_selected(app, -1);
            break;
        case CS_HIT_ACT_DOWN:
            cs_tui_action_move_selected(app, 1);
            break;
        case CS_HIT_ACT_SWAP:
            cs_tui_action_swap_arms(app);
            break;
        case CS_HIT_ACT_WIRE:
            cs_tui_action_open_wire_modal(app);
            break;
        case CS_HIT_ACT_DEL:
            cs_tui_action_delete_selected(app);
            break;
        case CS_HIT_ACT_PRESET:
            app->modal     = CS_MODAL_PRESET;
            app->modal_sel = 0;
            break;
        case CS_HIT_ACT_SAVE:
            cs_tui_trigger_save(app, 0);
            break;
        case CS_HIT_ACT_DEPLOY_F:
            cs_tui_exec_deploy(app, "fused");
            break;
        case CS_HIT_ACT_DEPLOY_M:
            cs_tui_exec_deploy(app, "modular");
            break;
        case CS_HIT_ACT_STOP:
            cs_tui_exec_stop(app);
            break;
        case CS_HIT_ACT_MKPUP:
            cs_tui_exec_mkpupil(app);
            break;
        case CS_HIT_ACT_ATMTURB:
            app->opts.with_atmturb = !app->opts.with_atmturb;
            cs_tui_log(app, 0, "AtmTurb %s for next deployment",
                       app->opts.with_atmturb ? "ENABLED" : "DISABLED");
            break;
        case CS_HIT_THEME_BTN:
            app->modal     = CS_MODAL_THEME;
            app->modal_sel = app->opts.theme;
            break;
        case CS_HIT_TOOLTIP_BTN:
            app->show_tooltips = !app->show_tooltips;
            break;
        case CS_HIT_EXIT_BTN:
            if (app->dirty)
            {
                app->confirm_action = 1;
                app->modal          = CS_MODAL_CONFIRM;
            }
            else
            {
                app->running = 0;
            }
            break;
        case CS_HIT_SPLIT_LEFT:
            app->drag_split = 1;
            break;
        case CS_HIT_SPLIT_SCHEM:
            app->drag_split = 2;
            break;
        default:
            break;
        }
        return;
    }
}

