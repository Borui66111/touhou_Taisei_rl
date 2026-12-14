#!/usr/bin/env python3
"""Wire the HN-107 bridge into a disposable, simulator-patched Taisei checkout."""
from pathlib import Path
import sys
import shutil

def replace(src, old, new):
    if src.count(old) != 1:
        raise SystemExit(f"Source no longer matches pinned Taisei: {old[:80]!r}")
    return src.replace(old, new)

game = Path(sys.argv[1])
src = Path(__file__).resolve().parent
for name in ("fullgame_hn107.c", "fullgame_hn107.h"):
    shutil.copyfile(src / name, game / "src/sim" / name)

p = game / "src/stage.c"
s = p.read_text()
s = replace(s, '#include "sim_hooks.h"', '#include "sim_hooks.h"\n#include "sim/fullgame_hn107.h"')
s = replace(s, """static bool stage_input_handler_gameplay(SDL_Event *event, void *arg) {
	StageFrameState *fstate = NOT_NULL(arg);
""", """static bool stage_input_handler_gameplay(SDL_Event *event, void *arg) {
	StageFrameState *fstate = NOT_NULL(arg);

	if(event->type == SDL_EVENT_KEY_DOWN && event->key.scancode == SDL_SCANCODE_TAB &&
		!event->key.repeat && !fstate->paused && global.gameover == GAMEOVER_NONE &&
		!dialog_is_active(global.dialog) && fullgame_hn107_toggle()) {
		return true;
	}
""")
s = replace(s, """	ReplayState *rpy = &global.replay.output;

	switch(type) {
		case TE_GAME_KEY_DOWN:""", """	ReplayState *rpy = &global.replay.output;

	if(fullgame_hn107_active() && !fstate->paused && global.gameover == GAMEOVER_NONE &&
		!dialog_is_active(global.dialog) &&
		(type == TE_GAME_KEY_DOWN || type == TE_GAME_KEY_UP)) {
		switch(code) {
			case KEY_UP: case KEY_DOWN: case KEY_LEFT: case KEY_RIGHT:
			case KEY_FOCUS: case KEY_SHOT: case KEY_BOMB: case KEY_SPECIAL:
				return true;
		}
	}

	switch(type) {
		case TE_GAME_KEY_DOWN:""")
s = replace(s, """	player_fix_input(&global.plr, &global.replay.output);
	player_applymovement(&global.plr);
}""", """	uint32_t action = 0;
	if(!fstate->paused && !stage_is_skip_mode() && global.gameover == GAMEOVER_NONE &&
		!dialog_is_active(global.dialog) && fullgame_hn107_move(&action)) {
		static uint32_t prev_skills;
		static int last_frame = -2;
		ReplayState *rpy = &global.replay.output;
		PlrInputFlag flags = global.plr.inputflags & ~(INFLAG_UP | INFLAG_DOWN | INFLAG_LEFT |
			INFLAG_RIGHT | INFLAG_FOCUS | INFLAG_SHOT);
		flags |= (action & 1) ? INFLAG_UP : 0;
		flags |= (action & 2) ? INFLAG_DOWN : 0;
		flags |= (action & 4) ? INFLAG_LEFT : 0;
		flags |= (action & 8) ? INFLAG_RIGHT : 0;
		flags |= (action & 16) ? INFLAG_FOCUS : 0;
		flags |= (action & 32) ? INFLAG_SHOT : 0;
		if(flags != global.plr.inputflags) {
			player_event(&global.plr, NULL, rpy, EV_INFLAGS, flags);
		}
		if(global.plr.axis_lr) player_event(&global.plr, NULL, rpy, EV_AXIS_LR, 0);
		if(global.plr.axis_ud) player_event(&global.plr, NULL, rpy, EV_AXIS_UD, 0);
		uint32_t new_skills = action & ~(last_frame + 1 == global.frames ? prev_skills : 0);
		if(new_skills & 64) player_event(&global.plr, NULL, rpy, EV_PRESS, KEY_BOMB);
		if(new_skills & 128) player_event(&global.plr, NULL, rpy, EV_PRESS, KEY_SPECIAL);
		prev_skills = action & 192;
		last_frame = global.frames;
	} else {
		player_fix_input(&global.plr, &global.replay.output);
	}
	player_applymovement(&global.plr);
}""")
s = replace(s, """void stage_end_loop(void *ctx) {
	StageFrameState *s = ctx;""", """void stage_end_loop(void *ctx) {
	fullgame_hn107_stop();
	StageFrameState *s = ctx;""")
p.write_text(s, newline="\n")
p = game / "src/meson.build"
p.write_text(replace(p.read_text(), "taisei_main_src = files('main.c')",
                     "taisei_main_src = files('main.c', 'sim/fullgame_hn107.c')"), newline="\n")
