/* M13 oracle helper: LD_PRELOAD shim that makes Taisei's optional worker threads fail to start,
 * so the labelling process stays single-threaded and fork() is safe.
 *
 * Taisei handles both failures on documented fallback paths (public source 5668c41b):
 *   - taskmgr_create(): a failed thread_create() frees the manager and returns NULL; then
 *     taskmgr_global_submit() runs each task synchronously on the caller (src/taskmanager.c).
 *   - the async log queue is disabled via TAISEI_LOG_ASYNC=0 (src/log.c log_queue_init), and as a
 *     fallback a failed "Log queue" thread leaves logging synchronous.
 * Only threads whose name starts with "taskmgr:" or equals "Log queue" are refused; every other
 * call is forwarded to the real SDL_CreateThreadRuntime. The simulator library is not modified.
 * Equivalence is checked, not assumed: oracle_lookahead.py requires every labelling-process step
 * digest to equal the normal (multi-threaded) pass-1 rollout, and fresh normal processes must
 * reproduce every fork child's continuation.
 * Build: cc -shared -fPIC -O2 -o liboracle_nothreads.so oracle_nothreads.c -ldl
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <string.h>

typedef int (*thread_fn)(void *);
typedef void *(*create_fn)(thread_fn, const char *, void *, void *, void *);

void *SDL_CreateThreadRuntime(thread_fn fn, const char *name, void *data, void *begin, void *end) {
    static create_fn real = NULL;
    if (name && (strncmp(name, "taskmgr:", 8) == 0 || strcmp(name, "Log queue") == 0))
        return NULL;
    if (!real)
        real = (create_fn)dlsym(RTLD_NEXT, "SDL_CreateThreadRuntime");
    return real ? real(fn, name, data, begin, end) : NULL;
}
