// libonnxruntime.so.1.21 stand-in for Debian trixie's gst onnx plugin.
//
// Debian's libonnxruntime1.21 (arm64) dies with SIGILL on the CM4's
// Cortex-A72 (ARMv8.0), so GStreamer blacklists libgstonnx.so. The plugin
// only imports these two symbols; everything else goes through the OrtApi
// table, which newer ONNX Runtime still serves for API version 21. Forward
// both to a working ONNX Runtime given by ORT_SHIM_TARGET.
//
// onnxinference 1.26 has no thread setting, and ONNX Runtime's default pool
// (one thread per core, busy-waiting between runs) saturates the CM4. The
// table handed to the plugin wraps CreateSession to use ORT_SHIM_THREADS
// intra-op threads (default 1, as the daemon's FaceDetector), one inter-op
// thread, and no spinning. ORT_SHIM_THREADS=0 keeps ONNX Runtime's defaults.
//
// ORT_SHIM_XNNPACK=<n> also registers the XNNPACK execution provider, with
// n threads of its own (the plugin's providers are CPU and CUDA only). Nodes
// go to providers in registration order and the plugin registers the CPU one
// before creating the session, so XNNPACK goes in just before that call. It
// needs an ONNX Runtime built with --use_xnnpack (../ort-xnnpack); without
// one the session logs why and stays on the CPU provider.
//
// ORT_SHIM_VERBOSE=1 logs at ONNX Runtime's verbose level (the plugin asks
// for warnings), node placements included: which provider runs what.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

#include "onnxruntime_c_api.h"  // v1.21.0, the plugin's API version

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

static const OrtApiBase *real_base;
static const OrtApi *real_api;
static OrtApi patched;  // the v21 layout; newer tables only append
static OrtApiBase base;
static pthread_once_t once = PTHREAD_ONCE_INIT;

static void check(OrtStatus *status, const char *what) {
    if (status) {
        fprintf(stderr, "ort_shim: %s failed: %s\n", what, real_api->GetErrorMessage(status));
        real_api->ReleaseStatus(status);
    }
}

static void limit_threads(const OrtSessionOptions *options) {
    const char *env = getenv("ORT_SHIM_THREADS");
    int threads = env ? atoi(env) : 1;
    if (threads <= 0)
        return;
    // The plugin owns these options and only uses them to create this session.
    OrtSessionOptions *o = (OrtSessionOptions *)options;
    check(real_api->SetIntraOpNumThreads(o, threads), "SetIntraOpNumThreads");
    check(real_api->SetInterOpNumThreads(o, 1), "SetInterOpNumThreads");
    check(real_api->AddSessionConfigEntry(o, "session.intra_op.allow_spinning", "0"), "intra-op spinning");
    check(real_api->AddSessionConfigEntry(o, "session.inter_op.allow_spinning", "0"), "inter-op spinning");
    fprintf(stderr, "ort_shim: %d intra-op thread(s), no spinning\n", threads);
}

static void add_xnnpack(const OrtSessionOptions *options) {
    const char *env = getenv("ORT_SHIM_XNNPACK");
    int threads = env ? atoi(env) : 0;
    if (threads <= 0)
        return;
    char n[16];
    snprintf(n, sizeof n, "%d", threads);
    const char *keys[] = {"intra_op_num_threads"};
    const char *values[] = {n};
    OrtStatus *status = real_api->SessionOptionsAppendExecutionProvider(
        (OrtSessionOptions *)options, "XNNPACK", keys, values, 1);
    if (!status)
        fprintf(stderr, "ort_shim: XNNPACK provider, %d thread(s)\n", threads);
    check(status, "XNNPACK provider");
}

static int verbose(void) {
    const char *env = getenv("ORT_SHIM_VERBOSE");
    return env && atoi(env) > 0;
}

static void configure(const OrtSessionOptions *options) {
    limit_threads(options);
    if (verbose())
        check(real_api->SetSessionLogSeverityLevel((OrtSessionOptions *)options, ORT_LOGGING_LEVEL_VERBOSE),
              "verbose session log");
}

static OrtStatus *ORT_API_CALL create_env(OrtLoggingLevel level, const char *logid, OrtEnv **out) {
    return real_api->CreateEnv(verbose() ? ORT_LOGGING_LEVEL_VERBOSE : level, logid, out);
}

static OrtStatus *ORT_API_CALL create_session(const OrtEnv *env, const ORTCHAR_T *path,
                                              const OrtSessionOptions *options, OrtSession **out) {
    configure(options);
    return real_api->CreateSession(env, path, options, out);
}

static OrtStatus *ORT_API_CALL create_session_from_array(const OrtEnv *env, const void *data, size_t size,
                                                         const OrtSessionOptions *options, OrtSession **out) {
    configure(options);
    return real_api->CreateSessionFromArray(env, data, size, options, out);
}

static void patch(void) {
    real_api = real_base->GetApi(ORT_API_VERSION);
    if (!real_api)
        return;
    patched = *real_api;
    patched.CreateEnv = create_env;
    patched.CreateSession = create_session;
    patched.CreateSessionFromArray = create_session_from_array;
}

static const OrtApi *ORT_API_CALL get_api(uint32_t version) {
    // Only the layout we know: other versions go through untouched.
    if (version != ORT_API_VERSION)
        return real_base->GetApi(version);
    pthread_once(&once, patch);
    return real_api ? &patched : NULL;
}

const OrtApiBase *OrtGetApiBase(void) {
    if (!real_base) {
        real_base = ((const OrtApiBase *(*)(void))target("OrtGetApiBase"))();
        base.GetApi = get_api;
        base.GetVersionString = real_base->GetVersionString;
    }
    return &base;
}

OrtStatus *OrtSessionOptionsAppendExecutionProvider_CPU(OrtSessionOptions *options, int use_arena) {
    // Ahead of the CPU provider, or it claims every node first.
    OrtGetApiBase();
    pthread_once(&once, patch);
    if (real_api)
        add_xnnpack(options);
    return ((OrtStatus * (*)(OrtSessionOptions *, int))
                target("OrtSessionOptionsAppendExecutionProvider_CPU"))(options, use_arena);
}
