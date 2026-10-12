// libonnxruntime.so.1.21 stand-in for Debian trixie's gst onnx plugin.
//
// Debian's libonnxruntime1.21 (arm64) dies with SIGILL on the CM4's
// Cortex-A72 (ARMv8.0), so GStreamer blacklists libgstonnx.so. The plugin
// only imports these two symbols; everything else goes through the OrtApi
// table, which newer ONNX Runtime still serves for API version 21. Forward
// both to a working ONNX Runtime given by ORT_SHIM_TARGET.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

static void *target(const char *symbol) {
    static void *lib;
    if (!lib) {
        const char *path = getenv("ORT_SHIM_TARGET");
        lib = path ? dlopen(path, RTLD_NOW | RTLD_LOCAL) : NULL;
        if (!lib) {
            fprintf(stderr, "ort_shim: cannot load ORT_SHIM_TARGET=%s: %s\n",
                    path ? path : "(unset)", dlerror());
            abort();
        }
    }
    void *sym = dlsym(lib, symbol);
    if (!sym) {
        fprintf(stderr, "ort_shim: %s missing: %s\n", symbol, dlerror());
        abort();
    }
    return sym;
}

const void *OrtGetApiBase(void) {
    return ((const void *(*)(void))target("OrtGetApiBase"))();
}

void *OrtSessionOptionsAppendExecutionProvider_CPU(void *options, int use_arena) {
    return ((void *(*)(void *, int))target("OrtSessionOptionsAppendExecutionProvider_CPU"))(
        options, use_arena);
}
