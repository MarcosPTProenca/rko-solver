#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdlib.h>

static void *(*save_thread)(void);
static void (*restore_thread)(void *);
static int (*gil_ensure)(void);
static void (*gil_release)(int);
static _Atomic unsigned long calls[4];
static _Atomic int enabled;

__attribute__((constructor)) static void load_functions(void) {
    save_thread = dlsym(RTLD_NEXT, "PyEval_SaveThread");
    restore_thread = dlsym(RTLD_NEXT, "PyEval_RestoreThread");
    gil_ensure = dlsym(RTLD_NEXT, "PyGILState_Ensure");
    gil_release = dlsym(RTLD_NEXT, "PyGILState_Release");
    if (!save_thread || !restore_thread || !gil_ensure || !gil_release) abort();
}

static void record(size_t index) {
    if (atomic_load_explicit(&enabled, memory_order_relaxed)) {
        atomic_fetch_add_explicit(&calls[index], 1, memory_order_relaxed);
    }
}

void rko_lock_begin(void) {
    for (size_t i = 0; i < 4; i++) atomic_store_explicit(&calls[i], 0, memory_order_relaxed);
    atomic_store_explicit(&enabled, 1, memory_order_relaxed);
}

void rko_lock_end(void) {
    atomic_store_explicit(&enabled, 0, memory_order_relaxed);
}

unsigned long rko_lock_count(size_t index) {
    return atomic_load_explicit(&calls[index], memory_order_relaxed);
}

void *PyEval_SaveThread(void) {
    record(0);
    return save_thread();
}

void PyEval_RestoreThread(void *thread) {
    record(1);
    restore_thread(thread);
}

int PyGILState_Ensure(void) {
    record(2);
    return gil_ensure();
}

void PyGILState_Release(int state) {
    record(3);
    gil_release(state);
}
