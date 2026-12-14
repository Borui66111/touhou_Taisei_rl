/* Compiled only into the full game executable. Share the pinned simulator's
 * read-only snapshot code, never its input, initialization or stage hooks. */
#include "taisei_sim.c"
#include "fullgame_hn107.h"
#include <SDL3/SDL_process.h>
#include <SDL3/SDL_timer.h>

static TaiseiSim snapshot;
static SDL_Process *worker;
static SDL_IOStream *input, *output;
static bool ready, active, broken;

bool fullgame_hn107_available(void) {
    return SDL_getenv("TAISEI_HN107_PYTHON") && SDL_getenv("TAISEI_HN107_WORKER") &&
           SDL_getenv("TAISEI_HN107_MODEL") && global.stage &&
           global.stage->type == STAGE_STORY && global.stage->id >= 1 && global.stage->id <= 6 &&
           global.plr.mode && global.plr.mode->character->id == 0 && global.plr.mode->shot_mode == 0;
}
bool fullgame_hn107_active(void) { return active; }

static void stop_worker(void) {
    active = ready = false;
    if(worker) {
        if(!SDL_WaitProcess(worker, false, NULL)) {
            SDL_KillProcess(worker, true);
        }
        /* Do not wait indefinitely on the game thread. */
        SDL_DestroyProcess(worker);
        worker = NULL;
    }
    input = output = NULL;
}
void fullgame_hn107_stop(void) {
    active = false;
    free_arrays(&snapshot.arr);
    snapshot = (TaiseiSim){0};
}

static void fail_worker(const char *reason) {
    log_warn("HN-107: %s; returning to normal input", reason);
    broken = true;
    stop_worker();
}

static bool ensure_worker(void) {
    if(broken) {
        return false;
    }
    if(!worker) {
        const char *args[] = { SDL_getenv("TAISEI_HN107_PYTHON"),
            SDL_getenv("TAISEI_HN107_WORKER"), SDL_getenv("TAISEI_HN107_MODEL"), NULL };
        SDL_PropertiesID props = SDL_CreateProperties();
        SDL_SetPointerProperty(props, SDL_PROP_PROCESS_CREATE_ARGS_POINTER, (void*)args);
        SDL_SetNumberProperty(props, SDL_PROP_PROCESS_CREATE_STDIN_NUMBER, SDL_PROCESS_STDIO_APP);
        SDL_SetNumberProperty(props, SDL_PROP_PROCESS_CREATE_STDOUT_NUMBER, SDL_PROCESS_STDIO_APP);
        SDL_SetNumberProperty(props, SDL_PROP_PROCESS_CREATE_STDERR_NUMBER, SDL_PROCESS_STDIO_INHERITED);
        worker = SDL_CreateProcessWithProperties(props);
        SDL_DestroyProperties(props);
        if(!worker) {
            fail_worker("could not start policy process");
            return false;
        }
        input = SDL_GetProcessInput(worker);
        output = SDL_GetProcessOutput(worker);
        if(!input || !output) {
            fail_worker("policy pipe setup failed");
            return false;
        }
    }
    if(!ready) {
        uint8_t b = 0;
        size_t n = SDL_ReadIO(output, &b, 1);
        if(n == 1 && b == 0xA1) {
            ready = true;
            log_info("HN-107 ready; tap Tab during a Reimu A stage to enable");
        } else if(n || SDL_GetIOStatus(output) != SDL_IO_STATUS_NOT_READY) {
            fail_worker("policy process did not initialize");
        }
    }
    return ready;
}

bool fullgame_hn107_toggle(void) {
    if(taisei_sim_hooks.active || !fullgame_hn107_available()) {
        return false;
    }
    if(ensure_worker()) {
        active = !active;
        log_info("HN-107: %s control", active ? "policy" : "human");
    } else if(!broken) {
        log_info("HN-107 is warming up; tap Tab again in a moment");
    }
    return true;
}

static bool transfer(SDL_IOStream *stream, void *data, size_t size, bool writing, uint64_t deadline) {
    uint8_t *p = data;
    while(size) {
        size_t done = writing ? SDL_WriteIO(stream, p, size) : SDL_ReadIO(stream, p, size);
        p += done;
        size -= done;
        if(!size) {
            return true;
        }
        if((!done && SDL_GetIOStatus(stream) != SDL_IO_STATUS_NOT_READY) || SDL_GetTicks() >= deadline) {
            return false;
        }
        if(!done) {
            SDL_Delay(1);
        }
    }
    return true;
}

bool fullgame_hn107_move(uint32_t *buttons) {
    if(taisei_sim_hooks.active || !fullgame_hn107_available() || !ensure_worker() || !active) {
        return false;
    }
    snapshot.stage = global.stage;
    snapshot.episode.stage_id = global.stage->id;
    snapshot.logical_frame = global.frames;
    snapshot.status = TAISEI_SIM_STATUS_RUNNING;
    snapshot.stage_running = true;
    build_snapshot(&snapshot);
    snapshot.prev_player_pos = global.plr.pos;
    SimArrays *a = &snapshot.arr;
    const size_t payload = sizeof(snapshot.snap) + a->num_projectiles * sizeof(*a->projectiles) +
        a->num_items * sizeof(*a->items) + a->num_lasers * sizeof(*a->lasers) +
        a->num_laser_points * sizeof(*a->laser_points);
    if(payload > 8 * 1024 * 1024) {
        fail_worker("snapshot above protocol limit");
        return false;
    }
    uint32_t header[2] = { SDL_Swap32LE(0x314E4846), SDL_Swap32LE((uint32_t)payload) };
    uint64_t deadline = SDL_GetTicks() + 100;
    uint8_t reply[2];
    if(!transfer(input, header, sizeof(header), true, deadline) ||
       !transfer(input, &snapshot.snap, sizeof(snapshot.snap), true, deadline) ||
       !transfer(input, a->projectiles, a->num_projectiles * sizeof(*a->projectiles), true, deadline) ||
       !transfer(input, a->items, a->num_items * sizeof(*a->items), true, deadline) ||
       !transfer(input, a->lasers, a->num_lasers * sizeof(*a->lasers), true, deadline) ||
       !transfer(input, a->laser_points, a->num_laser_points * sizeof(*a->laser_points), true, deadline) ||
       !SDL_FlushIO(input) || !transfer(output, reply, sizeof(reply), false, deadline) || reply[0] != 0xA2) {
        fail_worker("policy response missing, malformed or late");
        return false;
    }
    static bool first_action = true;
    if(first_action) { first_action = false; log_info("HN-107: first live policy action accepted"); }
    *buttons = reply[1];
    return true;
}
