// Native deterministic overlay for Stage 2 (shared bridge for U, E, P, R, PR).
// Compiles unmodified pinned upstream NVIDIA/warp@40c0224d deterministic.cu verbatim
// against pinned NVIDIA/cccl@5fb1013e (CCCL 3.4.3).

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdint>
#include <mutex>
#include <thread>

// Include exact unmodified upstream deterministic.cu (SHA256 e092c78963d32491dbb11c54e2730867c6e7bc33223a24076822960174719aa4).
#ifndef WP_OVERLAY_COMPILED_ARCH
#error "WP_OVERLAY_COMPILED_ARCH must be defined (e.g. -DWP_OVERLAY_COMPILED_ARCH=80)"
#endif
#include "deterministic.cu"
#include "det_overlay_kernels.cuh"

bool ContextGuard::always_restore = false;

namespace wp_stage2_overlay {

inline thread_local cudaStream_t g_overlay_stream = nullptr;
inline thread_local int g_overlay_last_error = 0;

// Explicit fail-closed runtime envelope error codes.
constexpr int ERR_UNSUPPORTED_DEVICE = -101;
constexpr int ERR_UNSUPPORTED_THREAD = -102;
constexpr int ERR_UNSUPPORTED_CONTEXT = -103;
constexpr int ERR_UNSUPPORTED_ENVELOPE = -104;
constexpr int ERR_DRIVER_SYMBOL_MISSING = -105;

static std::mutex g_bind_mutex;
static bool g_bound = false;
static int g_bound_device = -1;
static CUcontext g_bound_ctx = nullptr;
static std::thread::id g_bound_thread {};
static cudaStream_t g_helper_stream = nullptr;

using CuCtxGetCurrentFn = CUresult (*)(CUcontext*);
using CuCtxSetCurrentFn = CUresult (*)(CUcontext);

inline void* resolve_libcuda_handle()
{
    static void* handle = []() -> void* {
        void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
        if (h == nullptr) {
            h = dlopen("libcuda.so.1", RTLD_LAZY);
        }
        return h;
    }();
    return handle;
}

inline CuCtxGetCurrentFn resolve_cu_ctx_get_current()
{
    static CuCtxGetCurrentFn fn = []() -> CuCtxGetCurrentFn {
        void* h = resolve_libcuda_handle();
        return h ? reinterpret_cast<CuCtxGetCurrentFn>(dlsym(h, "cuCtxGetCurrent")) : nullptr;
    }();
    return fn;
}

inline CuCtxSetCurrentFn resolve_cu_ctx_set_current()
{
    static CuCtxSetCurrentFn fn = []() -> CuCtxSetCurrentFn {
        void* h = resolve_libcuda_handle();
        return h ? reinterpret_cast<CuCtxSetCurrentFn>(dlsym(h, "cuCtxSetCurrent")) : nullptr;
    }();
    return fn;
}

inline int query_current_device_and_ctx(int& out_dev, CUcontext& out_ctx)
{
    cudaError_t derr = cudaGetDevice(&out_dev);
    if (!check_cuda(derr)) {
        return static_cast<int>(derr);
    }
    CuCtxGetCurrentFn get_fn = resolve_cu_ctx_get_current();
    if (get_fn == nullptr) {
        g_overlay_last_error = ERR_DRIVER_SYMBOL_MISSING;
        return ERR_DRIVER_SYMBOL_MISSING;
    }
    CUresult cres = get_fn(&out_ctx);
    if (!check_cu(cres)) {
        return static_cast<int>(cres);
    }
    if (out_ctx == nullptr) {
        g_overlay_last_error = ERR_UNSUPPORTED_CONTEXT;
        return ERR_UNSUPPORTED_CONTEXT;
    }
    return 0;
}

inline int verify_runtime_binding()
{
    std::lock_guard<std::mutex> lock(g_bind_mutex);
    if (!g_bound) {
        g_overlay_last_error = ERR_UNSUPPORTED_CONTEXT;
        return ERR_UNSUPPORTED_CONTEXT;
    }
    if (std::this_thread::get_id() != g_bound_thread) {
        g_overlay_last_error = ERR_UNSUPPORTED_THREAD;
        return ERR_UNSUPPORTED_THREAD;
    }
    int cur_dev = -1;
    CUcontext cur_ctx = nullptr;
    int qrc = query_current_device_and_ctx(cur_dev, cur_ctx);
    if (qrc != 0) {
        return qrc;
    }
    if (cur_dev != g_bound_device) {
        g_overlay_last_error = ERR_UNSUPPORTED_DEVICE;
        return ERR_UNSUPPORTED_DEVICE;
    }
    if (cur_ctx != g_bound_ctx) {
        g_overlay_last_error = ERR_UNSUPPORTED_CONTEXT;
        return ERR_UNSUPPORTED_CONTEXT;
    }
    return 0;
}

inline int validate_arithmetic_envelope(int op, int scalar_type, int components, int determinism_level)
{
    if (op < REDUCE_OP_ADD || op > REDUCE_OP_MAX) {
        g_overlay_last_error = ERR_UNSUPPORTED_ENVELOPE;
        return ERR_UNSUPPORTED_ENVELOPE;
    }
    if (scalar_type < SCALAR_HALF || scalar_type > SCALAR_BFLOAT16) {
        g_overlay_last_error = ERR_UNSUPPORTED_ENVELOPE;
        return ERR_UNSUPPORTED_ENVELOPE;
    }
    if (components < 1 || components > 16) {
        g_overlay_last_error = ERR_UNSUPPORTED_ENVELOPE;
        return ERR_UNSUPPORTED_ENVELOPE;
    }
    if (determinism_level != DETERMINISTIC_RUN_TO_RUN && determinism_level != DETERMINISTIC_GPU_TO_GPU) {
        g_overlay_last_error = ERR_UNSUPPORTED_ENVELOPE;
        return ERR_UNSUPPORTED_ENVELOPE;
    }
    return 0;
}

inline cudaError_t overlay_stream_get_capture_info(
    cudaStream_t stream,
    cudaStreamCaptureStatus* status,
    unsigned long long* cap_id,
    cudaGraph_t* graph,
    const cudaGraphNode_t** deps,
    const cudaGraphEdgeData** edge_data,
    size_t* dep_count
)
{
#if CUDART_VERSION >= 13000
    return cudaStreamGetCaptureInfo(stream, status, cap_id, graph, deps, edge_data, dep_count);
#else
    return cudaStreamGetCaptureInfo_v3(stream, status, cap_id, graph, deps, edge_data, dep_count);
#endif
}

inline cudaError_t overlay_graph_add_node(
    cudaGraphNode_t* node,
    cudaGraph_t graph,
    const cudaGraphNode_t* deps,
    const cudaGraphEdgeData* edge_data,
    size_t dep_count,
    cudaGraphNodeParams* params
)
{
#if CUDART_VERSION >= 13000
    return cudaGraphAddNode(node, graph, deps, edge_data, dep_count, params);
#else
    return cudaGraphAddNode_v2(node, graph, deps, edge_data, dep_count, params);
#endif
}

inline cudaError_t overlay_stream_update_capture_deps(
    cudaStream_t stream,
    cudaGraphNode_t* deps,
    const cudaGraphEdgeData* edge_data,
    size_t dep_count,
    unsigned int flags
)
{
#if CUDART_VERSION >= 13000
    return cudaStreamUpdateCaptureDependencies(stream, deps, edge_data, dep_count, flags);
#else
    return cudaStreamUpdateCaptureDependencies_v2(stream, deps, edge_data, dep_count, flags);
#endif
}

}  // namespace wp_stage2_overlay

// Real driver-backed bridge implementations for symbols declared by upstream warp.h / cuda_util.h.
bool check_cuda_result(cudaError_t code, const char* func, const char* file, int line)
{
    if (code != cudaSuccess) {
        wp_stage2_overlay::g_overlay_last_error = static_cast<int>(code);
        std::fprintf(
            stderr,
            "[wp_stage2_overlay] CUDA error %d (%s) in %s at %s:%d\n",
            static_cast<int>(code),
            cudaGetErrorString(code),
            func,
            file,
            line
        );
        return false;
    }
    return true;
}

bool check_cu_result(CUresult result, const char* func, const char* file, int line)
{
    if (result != CUDA_SUCCESS) {
        wp_stage2_overlay::g_overlay_last_error = static_cast<int>(result);
        std::fprintf(stderr, "[wp_stage2_overlay] CU error %d in %s at %s:%d\n", static_cast<int>(result), func, file, line);
        return false;
    }
    return true;
}

CUresult cuCtxGetCurrent_f(CUcontext* ctx)
{
    auto fn = wp_stage2_overlay::resolve_cu_ctx_get_current();
    if (fn == nullptr) {
        if (ctx)
            *ctx = nullptr;
        return CUDA_ERROR_NOT_INITIALIZED;
    }
    return fn(ctx);
}

CUresult cuCtxSetCurrent_f(CUcontext ctx)
{
    auto fn = wp_stage2_overlay::resolve_cu_ctx_set_current();
    if (fn == nullptr) {
        return CUDA_ERROR_NOT_INITIALIZED;
    }
    return fn(ctx);
}

extern "C" {

WP_API void* wp_cuda_context_get_current()
{
    CUcontext ctx = nullptr;
    if (cuCtxGetCurrent_f(&ctx) == CUDA_SUCCESS) {
        return reinterpret_cast<void*>(ctx);
    }
    return nullptr;
}

WP_API void* wp_cuda_stream_get_current() { return reinterpret_cast<void*>(wp_stage2_overlay::g_overlay_stream); }

WP_API int wp_overlay_abi_version() { return 2; }

WP_API int wp_overlay_compiled_arch() { return WP_OVERLAY_COMPILED_ARCH; }

WP_API int wp_overlay_cudart_version() { return CUDART_VERSION; }

WP_API void wp_overlay_set_stream(uint64_t stream_ptr)
{
    wp_stage2_overlay::g_overlay_stream = reinterpret_cast<cudaStream_t>(stream_ptr);
}

WP_API int wp_overlay_get_last_error() { return wp_stage2_overlay::g_overlay_last_error; }

WP_API void wp_overlay_clear_last_error() { wp_stage2_overlay::g_overlay_last_error = 0; }

WP_API int wp_overlay_ensure_helper_stream()
{
    std::lock_guard<std::mutex> lock(wp_stage2_overlay::g_bind_mutex);
    int cur_dev = -1;
    CUcontext cur_ctx = nullptr;
    int qrc = wp_stage2_overlay::query_current_device_and_ctx(cur_dev, cur_ctx);
    if (qrc != 0) {
        return qrc;
    }
    if (wp_stage2_overlay::g_bound) {
        if (std::this_thread::get_id() != wp_stage2_overlay::g_bound_thread) {
            wp_stage2_overlay::g_overlay_last_error = wp_stage2_overlay::ERR_UNSUPPORTED_THREAD;
            return wp_stage2_overlay::ERR_UNSUPPORTED_THREAD;
        }
        if (cur_dev != wp_stage2_overlay::g_bound_device) {
            wp_stage2_overlay::g_overlay_last_error = wp_stage2_overlay::ERR_UNSUPPORTED_DEVICE;
            return wp_stage2_overlay::ERR_UNSUPPORTED_DEVICE;
        }
        if (cur_ctx != wp_stage2_overlay::g_bound_ctx) {
            wp_stage2_overlay::g_overlay_last_error = wp_stage2_overlay::ERR_UNSUPPORTED_CONTEXT;
            return wp_stage2_overlay::ERR_UNSUPPORTED_CONTEXT;
        }
        return 0;
    }

    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    cudaError_t ex_err = cudaThreadExchangeStreamCaptureMode(&mode);
    cudaError_t cr_err = cudaStreamCreateWithFlags(&wp_stage2_overlay::g_helper_stream, cudaStreamNonBlocking);
    if (ex_err == cudaSuccess) {
        cudaThreadExchangeStreamCaptureMode(&mode);
    }
    if (!check_cuda(cr_err)) {
        return static_cast<int>(cr_err);
    }
    wp_stage2_overlay::g_bound_device = cur_dev;
    wp_stage2_overlay::g_bound_ctx = cur_ctx;
    wp_stage2_overlay::g_bound_thread = std::this_thread::get_id();
    wp_stage2_overlay::g_bound = true;
    return 0;
}

WP_API int wp_overlay_reset_binding()
{
    std::lock_guard<std::mutex> lock(wp_stage2_overlay::g_bind_mutex);
    if (wp_stage2_overlay::g_helper_stream != nullptr) {
        cudaStreamDestroy(wp_stage2_overlay::g_helper_stream);
        wp_stage2_overlay::g_helper_stream = nullptr;
    }
    wp_stage2_overlay::g_bound = false;
    wp_stage2_overlay::g_bound_device = -1;
    wp_stage2_overlay::g_bound_ctx = nullptr;
    wp_stage2_overlay::g_bound_thread = std::thread::id {};
    return 0;
}

WP_API int wp_overlay_observe_record(
    int site_id,
    int capacity,
    uint64_t d_counter,
    uint64_t d_overflow,
    uint64_t d_step_cursor,
    uint64_t d_selected_b,
    uint64_t d_hist_site,
    uint64_t d_hist_step,
    uint64_t d_hist_e,
    uint64_t d_hist_cap,
    uint64_t d_hist_ov,
    uint64_t d_hist_sel_b,
    uint64_t d_cursor,
    int max_entries
)
{
    int brc = wp_stage2_overlay::verify_runtime_binding();
    if (brc != 0)
        return brc;
    cudaStream_t stream = wp_stage2_overlay::g_overlay_stream;
    wp_stage2_overlay::observe_record_kernel<<<1, 1, 0, stream>>>(
        site_id,
        capacity,
        reinterpret_cast<const int*>(d_counter),
        reinterpret_cast<const int*>(d_overflow),
        reinterpret_cast<const int*>(d_step_cursor),
        reinterpret_cast<const int*>(d_selected_b),
        reinterpret_cast<int*>(d_hist_site),
        reinterpret_cast<int*>(d_hist_step),
        reinterpret_cast<int*>(d_hist_e),
        reinterpret_cast<int*>(d_hist_cap),
        reinterpret_cast<int*>(d_hist_ov),
        reinterpret_cast<int*>(d_hist_sel_b),
        reinterpret_cast<int*>(d_cursor),
        max_entries
    );
    return check_kernel_launch() ? 0 : wp_stage2_overlay::g_overlay_last_error;
}

WP_API int wp_overlay_accumulate_error(uint64_t d_overflow, uint64_t d_step_error)
{
    int brc = wp_stage2_overlay::verify_runtime_binding();
    if (brc != 0)
        return brc;
    cudaStream_t stream = wp_stage2_overlay::g_overlay_stream;
    wp_stage2_overlay::accumulate_error_word_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<const int*>(d_overflow),
        reinterpret_cast<int*>(d_step_error)
    );
    return check_kernel_launch() ? 0 : wp_stage2_overlay::g_overlay_last_error;
}

WP_API int wp_overlay_record_step_witness(
    uint64_t d_mj_overflow,
    int nworld,
    uint64_t d_wp_step_error,
    uint64_t d_mj_hist,
    uint64_t d_wp_hist,
    uint64_t d_step_cursor,
    int max_steps
)
{
    int brc = wp_stage2_overlay::verify_runtime_binding();
    if (brc != 0)
        return brc;
    cudaStream_t stream = wp_stage2_overlay::g_overlay_stream;
    wp_stage2_overlay::record_step_witness_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<const int*>(d_mj_overflow),
        nworld,
        reinterpret_cast<int*>(d_wp_step_error),
        reinterpret_cast<int*>(d_mj_hist),
        reinterpret_cast<int*>(d_wp_hist),
        reinterpret_cast<int*>(d_step_cursor),
        max_steps
    );
    return check_kernel_launch() ? 0 : wp_stage2_overlay::g_overlay_last_error;
}

WP_API int wp_overlay_sort_reduce_device_checked(
    uint64_t keys,
    uint64_t values,
    int count,
    uint64_t dest_array,
    int dest_size,
    int op,
    int scalar_type,
    int components,
    int determinism_level,
    uint64_t workspace,
    size_t workspace_size
)
{
    int brc = wp_stage2_overlay::verify_runtime_binding();
    if (brc != 0)
        return brc;
    int erc = wp_stage2_overlay::validate_arithmetic_envelope(op, scalar_type, components, determinism_level);
    if (erc != 0)
        return erc;
    wp_deterministic_sort_reduce_device(
        keys, values, count, dest_array, dest_size, op, scalar_type, components, determinism_level, workspace,
        workspace_size
    );
    return wp_stage2_overlay::g_overlay_last_error;
}

WP_API int wp_deterministic_sort_reduce_captured_device(
    uint64_t keys,
    uint64_t values,
    int capacity,
    uint64_t d_counter,
    uint64_t d_overflow,
    uint64_t d_step_error,
    uint64_t dest_array,
    int dest_size,
    int op,
    int scalar_type,
    int components,
    int determinism_level,
    uint64_t workspace,
    size_t workspace_size,
    const int* buckets_host,
    int num_buckets,
    int do_tail_fill,
    uint64_t d_selected_bucket_out
)
{
    if (capacity <= 0)
        return 0;
    int brc = wp_stage2_overlay::verify_runtime_binding();
    if (brc != 0)
        return brc;
    int erc = wp_stage2_overlay::validate_arithmetic_envelope(op, scalar_type, components, determinism_level);
    if (erc != 0)
        return erc;
    if (buckets_host == nullptr || num_buckets <= 0 || num_buckets > wp_stage2_overlay::MAX_BUCKETS) {
        check_cuda(cudaErrorInvalidValue);
        return static_cast<int>(cudaErrorInvalidValue);
    }
    for (int k = 0; k < num_buckets; ++k) {
        if (buckets_host[k] <= 0 || buckets_host[k] > capacity) {
            check_cuda(cudaErrorInvalidValue);
            return static_cast<int>(cudaErrorInvalidValue);
        }
        if (k > 0 && buckets_host[k] <= buckets_host[k - 1]) {
            check_cuda(cudaErrorInvalidValue);
            return static_cast<int>(cudaErrorInvalidValue);
        }
    }
    if (buckets_host[num_buckets - 1] != capacity) {
        check_cuda(cudaErrorInvalidValue);
        return static_cast<int>(cudaErrorInvalidValue);
    }

    cudaStream_t outer_stream = wp_stage2_overlay::g_overlay_stream;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    unsigned long long cap_id = 0;
    cudaGraph_t capture_graph = nullptr;
    const cudaGraphNode_t* deps = nullptr;
    const cudaGraphEdgeData* edge_data = nullptr;
    size_t dep_count = 0;
    if (!check_cuda(wp_stage2_overlay::overlay_stream_get_capture_info(
            outer_stream, &cap_status, &cap_id, &capture_graph, &deps, &edge_data, &dep_count
        ))) {
        return wp_stage2_overlay::g_overlay_last_error;
    }
    if (cap_status != cudaStreamCaptureStatusActive || capture_graph == nullptr) {
        check_cuda(cudaErrorInvalidValue);
        return static_cast<int>(cudaErrorInvalidValue);
    }

    wp_stage2_overlay::BucketHandlePack pack {};
    for (int k = 0; k < num_buckets; ++k) {
        pack.buckets[k] = buckets_host[k];
        if (!check_cuda(cudaGraphConditionalHandleCreate(
                &pack.handles[k], capture_graph, 0u, cudaGraphCondAssignDefault
            ))) {
            return wp_stage2_overlay::g_overlay_last_error;
        }
    }

    wp_stage2_overlay::select_bucket_handles_kernel<<<1, 1, 0, outer_stream>>>(
        reinterpret_cast<const int*>(d_counter),
        reinterpret_cast<int*>(d_overflow),
        reinterpret_cast<int*>(d_step_error),
        capacity,
        pack,
        num_buckets,
        reinterpret_cast<int*>(d_selected_bucket_out)
    );
    if (!check_kernel_launch()) {
        return wp_stage2_overlay::g_overlay_last_error;
    }

    for (int k = 0; k < num_buckets; ++k) {
        if (!check_cuda(wp_stage2_overlay::overlay_stream_get_capture_info(
                outer_stream, &cap_status, &cap_id, &capture_graph, &deps, &edge_data, &dep_count
            ))) {
            return wp_stage2_overlay::g_overlay_last_error;
        }

        cudaGraphNodeParams cond_params {};
        cond_params.type = cudaGraphNodeTypeConditional;
        cond_params.conditional.handle = pack.handles[k];
        cond_params.conditional.type = cudaGraphCondTypeIf;
        cond_params.conditional.size = 1;

        cudaGraphNode_t cond_node = nullptr;
        if (!check_cuda(wp_stage2_overlay::overlay_graph_add_node(
                &cond_node, capture_graph, deps, edge_data, dep_count, &cond_params
            ))) {
            return wp_stage2_overlay::g_overlay_last_error;
        }
        if (!check_cuda(wp_stage2_overlay::overlay_stream_update_capture_deps(
                outer_stream, &cond_node, nullptr, 1, cudaStreamSetCaptureDependencies
            ))) {
            return wp_stage2_overlay::g_overlay_last_error;
        }

        cudaGraph_t body_graph = cond_params.conditional.phGraph_out[0];
        int bucket_size = pack.buckets[k];

        cudaStreamCaptureMode saved_mode = cudaStreamCaptureModeRelaxed;
        if (!check_cuda(cudaThreadExchangeStreamCaptureMode(&saved_mode))) {
            return wp_stage2_overlay::g_overlay_last_error;
        }

        cudaError_t begin_err = cudaStreamBeginCaptureToGraph(
            wp_stage2_overlay::g_helper_stream, body_graph, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed
        );
        if (!check_cuda(begin_err)) {
            cudaThreadExchangeStreamCaptureMode(&saved_mode);
            return wp_stage2_overlay::g_overlay_last_error;
        }

        wp_stage2_overlay::g_overlay_stream = wp_stage2_overlay::g_helper_stream;

        if (do_tail_fill != 0) {
            wp_stage2_overlay::dispatch_fill_tail(
                keys, values, reinterpret_cast<const int*>(d_counter), bucket_size, capacity, scalar_type, components,
                wp_stage2_overlay::g_helper_stream
            );
        }

        wp_deterministic_sort_reduce_device(
            keys, values, bucket_size, dest_array, dest_size, op, scalar_type, components, determinism_level,
            workspace, workspace_size
        );

        wp_stage2_overlay::g_overlay_stream = outer_stream;

        cudaGraph_t ended_graph = nullptr;
        cudaError_t end_err = cudaStreamEndCapture(wp_stage2_overlay::g_helper_stream, &ended_graph);
        cudaThreadExchangeStreamCaptureMode(&saved_mode);
        if (!check_cuda(end_err)) {
            return wp_stage2_overlay::g_overlay_last_error;
        }
        if (wp_stage2_overlay::g_overlay_last_error != 0) {
            return wp_stage2_overlay::g_overlay_last_error;
        }
    }

    return 0;
}

}  // extern "C"
