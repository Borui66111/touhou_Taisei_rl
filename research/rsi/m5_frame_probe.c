// M5 frame probe: LD_PRELOAD shim for the patched Taisei executable (render path of M3).
//
// It never changes game state. On every SDL_GL_SwapWindow it reads, from the game's own
// `global` (address = executable load base + M5_GLOBAL_OFF, taken from `nm`), the stage frame
// counter, the player position, and the number of lasers and projectiles in the game's lists,
// and appends one line to M5_LOG. When global.frames is listed in M5_CAPTURE (comma-separated)
// it first reads the back buffer that the genuine gl33 renderer is about to present
// (glReadPixels, GL state saved and restored) and writes M5_OUT_DIR/frame_<frames>.ppm.
// After the last capture it exits the process (M5_EXIT_AFTER_CAPTURE=1).
//
// Built against the same Taisei headers as the executable (struct layouts identical); see
// m5_laser_coverage.py build-probe.
#include "taisei.h"

#include "global.h"
#include "lasers/laser.h"
#include "projectile.h"

#include <dlfcn.h>
#include <link.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

// M32: capture list capacity (was 64; M32 captures a contiguous 241-frame window for its clip).
#define M5_MAX_CAPTURE 1024

typedef void (*m5_ReadPixels)(int, int, int, int, unsigned, unsigned, void *);
typedef void (*m5_GetIntegerv)(unsigned, int *);
typedef void (*m5_BindFramebuffer)(unsigned, unsigned);
typedef void (*m5_BindBuffer)(unsigned, unsigned);
typedef void (*m5_PixelStorei)(unsigned, int);
typedef void (*m5_ReadBuffer)(unsigned);

#define M5_RGB 0x1907
#define M5_UNSIGNED_BYTE 0x1401
#define M5_PACK_ALIGNMENT 0x0D05
#define M5_READ_FRAMEBUFFER 0x8CA8
#define M5_READ_FRAMEBUFFER_BINDING 0x8CAA
#define M5_PIXEL_PACK_BUFFER 0x88EB
#define M5_PIXEL_PACK_BUFFER_BINDING 0x88ED
#define M5_READ_BUFFER 0x0C02
#define M5_BACK 0x0405

static Global *G;
static FILE *logf_;
static int capture[M5_MAX_CAPTURE], ncapture, ncaptured, last_captured_frame = -1;
static long swaps;

static int phdr_cb(struct dl_phdr_info *info, size_t size, void *data) {
	(void)size;
	*(uintptr_t *)data = info->dlpi_addr;  // first entry = the main executable
	return 1;
}

static void m5_init(void) {
	uintptr_t base = 0;
	dl_iterate_phdr(phdr_cb, &base);
	const char *off = getenv("M5_GLOBAL_OFF");
	if(!off) {
		fprintf(stderr, "m5_probe: M5_GLOBAL_OFF unset\n");
		_exit(97);
	}
	G = (Global *)(base + strtoull(off, NULL, 0));
	logf_ = fopen(getenv("M5_LOG") ? getenv("M5_LOG") : "m5_probe.log", "w");
	const char *cap = getenv("M5_CAPTURE");
	for(char *s = cap ? strdup(cap) : NULL, *t = s ? strtok(s, ",") : NULL; t && ncapture < M5_MAX_CAPTURE; t = strtok(NULL, ",")) {
		capture[ncapture++] = atoi(t);
	}
}

static void m5_capture(SDL_Window *window, int frame) {
	m5_ReadPixels rp = (m5_ReadPixels)SDL_GL_GetProcAddress("glReadPixels");
	m5_GetIntegerv gi = (m5_GetIntegerv)SDL_GL_GetProcAddress("glGetIntegerv");
	m5_BindFramebuffer bf = (m5_BindFramebuffer)SDL_GL_GetProcAddress("glBindFramebuffer");
	m5_BindBuffer bb = (m5_BindBuffer)SDL_GL_GetProcAddress("glBindBuffer");
	m5_PixelStorei ps = (m5_PixelStorei)SDL_GL_GetProcAddress("glPixelStorei");
	m5_ReadBuffer rb = (m5_ReadBuffer)SDL_GL_GetProcAddress("glReadBuffer");
	int w = 0, h = 0, rfb = 0, pbo = 0, align = 4, rbuf = 0;
	SDL_GetWindowSizeInPixels(window, &w, &h);
	gi(M5_READ_FRAMEBUFFER_BINDING, &rfb);
	gi(M5_PIXEL_PACK_BUFFER_BINDING, &pbo);
	gi(M5_PACK_ALIGNMENT, &align);
	gi(M5_READ_BUFFER, &rbuf);
	bf(M5_READ_FRAMEBUFFER, 0);
	bb(M5_PIXEL_PACK_BUFFER, 0);
	ps(M5_PACK_ALIGNMENT, 1);
	rb(M5_BACK);
	unsigned char *px = malloc((size_t)w * h * 3);
	rp(0, 0, w, h, M5_RGB, M5_UNSIGNED_BYTE, px);
	rb((unsigned)rbuf);
	ps(M5_PACK_ALIGNMENT, align);
	bb(M5_PIXEL_PACK_BUFFER, (unsigned)pbo);
	bf(M5_READ_FRAMEBUFFER, (unsigned)rfb);
	char path[4096];
	snprintf(path, sizeof(path), "%s/frame_%06d.ppm", getenv("M5_OUT_DIR") ? getenv("M5_OUT_DIR") : ".", frame);
	FILE *f = fopen(path, "wb");
	fprintf(f, "P6\n%d %d\n255\n", w, h);
	for(int y = h - 1; y >= 0; --y) {  // GL rows are bottom-up
		fwrite(px + (size_t)y * w * 3, 1, (size_t)w * 3, f);
	}
	fclose(f);
	free(px);
	fprintf(logf_, "{\"capture\": %d, \"width\": %d, \"height\": %d}\n", frame, w, h);
}

bool SDL_GL_SwapWindow(SDL_Window *window) {
	static bool (*real)(SDL_Window *);
	if(!real) {
		real = (bool (*)(SDL_Window *))dlsym(RTLD_NEXT, "SDL_GL_SwapWindow");
		m5_init();
	}
	++swaps;
	if(G->stage) {
		int nl = 0, np = 0;
		for(Laser *l = G->lasers.first; l; l = l->next) ++nl;
		for(Projectile *p = G->projs.first; p; p = p->next) ++np;
		fprintf(logf_, "{\"swap\": %ld, \"frames\": %d, \"x\": %.17g, \"y\": %.17g, \"lasers\": %d, \"projectiles\": %d, \"lives\": %d}\n",
			swaps, G->frames, re(G->plr.pos), im(G->plr.pos), nl, np, G->plr.lives);
		for(int i = 0; i < ncapture; ++i) {
			if(capture[i] == G->frames && G->frames != last_captured_frame) {
				m5_capture(window, G->frames);
				last_captured_frame = G->frames;
				++ncaptured;
			}
		}
	}
	fflush(logf_);
	bool r = real(window);
	if(ncapture && ncaptured >= ncapture && getenv("M5_EXIT_AFTER_CAPTURE")) {
		fclose(logf_);
		_exit(0);
	}
	return r;
}
