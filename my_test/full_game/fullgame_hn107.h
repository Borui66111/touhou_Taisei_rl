#pragma once
#include <stdbool.h>
#include <stdint.h>

bool fullgame_hn107_available(void);
bool fullgame_hn107_active(void);
bool fullgame_hn107_toggle(void);
bool fullgame_hn107_move(uint32_t *buttons);
void fullgame_hn107_stop(void);
