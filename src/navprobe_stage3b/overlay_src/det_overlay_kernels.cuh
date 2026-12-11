// Device kernels for Stage 2A native deterministic overlay (observer, step witness, tail fill, bucket select).
#pragma once

namespace wp_stage2_overlay {

constexpr int MAX_BUCKETS = 16;
constexpr int ERROR_OVERFLOW_CODE = 1;

struct BucketHandlePack {
    cudaGraphConditionalHandle handles[MAX_BUCKETS];
    int buckets[MAX_BUCKETS];
};

__global__ void observe_record_kernel(
    int site_id,
    int capacity,
    const int* __restrict__ d_counter,
    const int* __restrict__ d_overflow,
    const int* __restrict__ d_step_cursor,
    const int* __restrict__ d_selected_b,
    int* __restrict__ d_hist_site,
    int* __restrict__ d_hist_step,
    int* __restrict__ d_hist_e,
    int* __restrict__ d_hist_cap,
    int* __restrict__ d_hist_ov,
    int* __restrict__ d_hist_sel_b,
    int* __restrict__ d_cursor,
    int max_entries
)
{
    if (threadIdx.x != 0 || blockIdx.x != 0)
        return;
    int idx = atomicAdd(d_cursor, 1);
    if (idx >= 0 && idx < max_entries) {
        d_hist_site[idx] = site_id;
        d_hist_step[idx] = d_step_cursor ? *d_step_cursor : -1;
        d_hist_e[idx] = d_counter ? *d_counter : -1;
        d_hist_cap[idx] = capacity;
        d_hist_ov[idx] = d_overflow ? *d_overflow : 0;
        d_hist_sel_b[idx] = d_selected_b ? *d_selected_b : -99;
    }
}

__global__ void accumulate_error_word_kernel(const int* __restrict__ d_overflow, int* __restrict__ d_step_error)
{
    if (threadIdx.x != 0 || blockIdx.x != 0)
        return;
    if (d_overflow && d_step_error) {
        int val = *d_overflow;
        if (val != 0) {
            atomicOr(d_step_error, val);
        }
    }
}

__global__ void record_step_witness_kernel(
    const int* __restrict__ d_mj_overflow,
    int nworld,
    int* __restrict__ d_wp_step_error,
    int* __restrict__ d_mj_hist,
    int* __restrict__ d_wp_hist,
    int* __restrict__ d_step_cursor,
    int max_steps
)
{
    if (threadIdx.x != 0 || blockIdx.x != 0)
        return;
    int step = atomicAdd(d_step_cursor, 1);
    int mj_or = 0;
    if (d_mj_overflow != nullptr && nworld > 0) {
        for (int i = 0; i < nworld; ++i) {
            mj_or |= d_mj_overflow[i];
        }
    }
    int wp_val = d_wp_step_error ? *d_wp_step_error : 0;
    if (d_wp_step_error != nullptr) {
        *d_wp_step_error = 0;
    }
    if (step >= 0 && step < max_steps) {
        if (d_mj_hist != nullptr) {
            d_mj_hist[step] = mj_or;
        }
        if (d_wp_hist != nullptr) {
            d_wp_hist[step] = wp_val;
        }
    }
}

template <typename T>
__global__ void fill_tail_sentinels_kernel(
    int64_t* __restrict__ keys,
    T* __restrict__ values,
    const int* __restrict__ d_counter,
    int bucket_size,
    int capacity,
    int components
)
{
    int e = *d_counter;
    if (e < 0)
        e = 0;
    if (e > capacity)
        e = capacity;
    if (bucket_size > capacity)
        bucket_size = capacity;

    int tid;
    if (!deterministic_thread_index(bucket_size, tid))
        return;
    if (tid < e)
        return;

    keys[tid] = -1;
    int64_t base = static_cast<int64_t>(tid) * components;
    for (int c = 0; c < components; ++c) {
        values[base + c] = T(0);
    }
}

__global__ void select_bucket_handles_kernel(
    const int* __restrict__ d_counter,
    int* __restrict__ d_overflow,
    int* __restrict__ d_step_error,
    int capacity,
    BucketHandlePack pack,
    int num_buckets,
    int* __restrict__ d_selected_bucket_out
)
{
    if (threadIdx.x != 0 || blockIdx.x != 0)
        return;

    int e = *d_counter;
    int ov = d_overflow ? *d_overflow : 0;

    if (e < 0 || e > capacity) {
        if (d_overflow) {
            atomicCAS(d_overflow, 0, ERROR_OVERFLOW_CODE);
        }
        if (d_step_error) {
            atomicOr(d_step_error, ERROR_OVERFLOW_CODE);
        }
        for (int k = 0; k < num_buckets; ++k) {
            cudaGraphSetConditional(pack.handles[k], 0u);
        }
        if (d_selected_bucket_out) {
            *d_selected_bucket_out = (e < 0) ? -1 : -4;
        }
        return;
    }

    if (ov != 0) {
        if (d_step_error) {
            atomicOr(d_step_error, ov);
        }
        for (int k = 0; k < num_buckets; ++k) {
            cudaGraphSetConditional(pack.handles[k], 0u);
        }
        if (d_selected_bucket_out) {
            *d_selected_bucket_out = -2;
        }
        return;
    }

    if (e == 0) {
        for (int k = 0; k < num_buckets; ++k) {
            cudaGraphSetConditional(pack.handles[k], 0u);
        }
        if (d_selected_bucket_out) {
            *d_selected_bucket_out = 0;
        }
        return;
    }

    int chosen = -1;
    for (int k = 0; k < num_buckets; ++k) {
        if (chosen < 0 && e <= pack.buckets[k]) {
            chosen = k;
        }
    }

    for (int k = 0; k < num_buckets; ++k) {
        cudaGraphSetConditional(pack.handles[k], (k == chosen) ? 1u : 0u);
    }
    if (d_selected_bucket_out) {
        *d_selected_bucket_out = (chosen >= 0) ? pack.buckets[chosen] : -3;
    }
}

template <typename T>
void launch_fill_tail_typed(
    int64_t* keys, T* values, const int* d_counter, int bucket_size, int capacity, int components, cudaStream_t stream
)
{
    int num_blocks = deterministic_num_blocks(bucket_size);
    if (num_blocks > 0) {
        fill_tail_sentinels_kernel<T><<<num_blocks, DETERMINISTIC_BLOCK_SIZE, 0, stream>>>(
            keys, values, d_counter, bucket_size, capacity, components
        );
        check_kernel_launch();
    }
}

void dispatch_fill_tail(
    uint64_t keys,
    uint64_t values,
    const int* d_counter,
    int bucket_size,
    int capacity,
    int scalar_type,
    int components,
    cudaStream_t stream
)
{
    switch (scalar_type) {
    case SCALAR_HALF:
        launch_fill_tail_typed<wp::half>(
            reinterpret_cast<int64_t*>(keys), reinterpret_cast<wp::half*>(values), d_counter, bucket_size, capacity,
            components, stream
        );
        break;
    case SCALAR_FLOAT:
        launch_fill_tail_typed<float>(
            reinterpret_cast<int64_t*>(keys), reinterpret_cast<float*>(values), d_counter, bucket_size, capacity,
            components, stream
        );
        break;
    case SCALAR_DOUBLE:
        launch_fill_tail_typed<double>(
            reinterpret_cast<int64_t*>(keys), reinterpret_cast<double*>(values), d_counter, bucket_size, capacity,
            components, stream
        );
        break;
    case SCALAR_INT:
        launch_fill_tail_typed<int>(
            reinterpret_cast<int64_t*>(keys), reinterpret_cast<int*>(values), d_counter, bucket_size, capacity,
            components, stream
        );
        break;
    case SCALAR_UINT:
        launch_fill_tail_typed<unsigned int>(
            reinterpret_cast<int64_t*>(keys), reinterpret_cast<unsigned int*>(values), d_counter, bucket_size, capacity,
            components, stream
        );
        break;
    case SCALAR_INT64:
        launch_fill_tail_typed<int64_t>(
            reinterpret_cast<int64_t*>(keys), reinterpret_cast<int64_t*>(values), d_counter, bucket_size, capacity,
            components, stream
        );
        break;
    case SCALAR_UINT64:
        launch_fill_tail_typed<uint64_t>(
            reinterpret_cast<int64_t*>(keys), reinterpret_cast<uint64_t*>(values), d_counter, bucket_size, capacity,
            components, stream
        );
        break;
#ifndef WP_NO_BFLOAT16
    case SCALAR_BFLOAT16:
        launch_fill_tail_typed<wp::bfloat16>(
            reinterpret_cast<int64_t*>(keys), reinterpret_cast<wp::bfloat16*>(values), d_counter, bucket_size, capacity,
            components, stream
        );
        break;
#endif
    default:
        check_cuda(cudaErrorInvalidValue);
        break;
    }
}

}  // namespace wp_stage2_overlay
