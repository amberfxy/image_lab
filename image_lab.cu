// Teaching experiment: finite float grayscale images; CPU reference, staged/fused CUDA, tile max, and per-scope timing.
#include <algorithm> // Sorting and maximum.
#include <chrono> // Host-side timing of the complete call.
#include <cmath> // Exponent and floating-point comparison.
#include <cstddef> // size_t avoids overflow in pixel-index multiplication.
#include <fstream> // Save the raw samples.
#include <iomanip> // Print significant digits.
#include <iostream> // Print test status.
#include <limits> // Negative infinity, the identity element for max.
#include <random> // Repeatable input from a fixed seed.
#include <stdexcept> // Fail explicitly instead of missing a check when asserts are disabled.
#include <string> // Command-line mode.
#include <utility> // Size pair.
#include <vector> // CPU storage.
#ifndef HOST_ONLY // On a Mac, compile only the CPU logic; nvcc compiles the GPU code.
#include <cuda_runtime.h> // CUDA runtime and event API.
#include <math_constants.h> // CUDART_INF_F, the negative-infinity constant.
#endif // Separate the host-only build from the GPU build.
struct Shape { int w, h, tx, ty; }; // Image size, and a tile size independent of the thread count.
std::size_t pixels(Shape s) { return std::size_t(s.w) * s.h; } // Total number of pixels, row-major.
int tiles_x(Shape s) { return s.w / s.tx + (s.w % s.tx != 0); } // Ceiling division without the possibly overflowing form w+tx-1.
int tiles_y(Shape s) { return s.h / s.ty + (s.h % s.ty != 0); } // Keep an incomplete tile at the edge.
std::size_t tiles(Shape s) { return std::size_t(tiles_x(s)) * tiles_y(s); } // Number of output tiles.
void validate(Shape s) { // This experiment accepts positive sizes and limits extreme inputs to avoid a pointless allocation.
    if (s.w <= 0 || s.h <= 0 || s.tx <= 0 || s.ty <= 0) throw std::runtime_error("dimensions must be positive"); // State the empty-image policy explicitly.
    if (pixels(s) > 100000000 || std::size_t(s.tx) * s.ty > 1000000) throw std::runtime_error("teaching workload limit exceeded"); // Limit the resources used by the experiment.
} // Validate before every allocation.
std::vector<float> weights(Shape s) { // Fixed Gaussian row weights that depend only on height.
    std::vector<float> out(s.h); // One weight per row, rather than one per pixel.
    double sum = 0, sigma = std::max(1.0, s.h / 4.0), center = (s.h - 1) / 2.0; // Generate the weights in double.
    for (int y = 0; y < s.h; ++y) { double d = y - center; out[y] = float(std::exp(-d*d/(2*sigma*sigma))); sum += out[y]; } // Symmetric positive weights.
    for (float& v : out) v = float(v * s.h / sum); // Normalize to a mean of 1 so a large image does not collapse toward a constant.
    return out; // The CPU and the GPU share the same set of weights.
} // Timing does not include this cacheable work.
std::vector<float> input_data(Shape s, int pattern) { // No external image and no private data are required.
    std::vector<float> out(pixels(s)); // FP32 grayscale values may be negative and greater than 1.
    std::mt19937 rng(20261211); // Fixed seed, so the published experiment is repeatable.
    std::uniform_real_distribution<float> dist(-1.0f, 2.0f); // Cover both sides of the threshold.
    for (std::size_t i = 0; i < out.size(); ++i) out[i] = pattern == 0 ? dist(rng) : (pattern == 1 ? -float(i % 31 + 1) : 0.25f); // Random, all-negative, and constant.
    return out; // No NaN or Infinity; this is the contract for the synthetic finite FP32 input.
} // Propagation of special values is outside the performance claims for this pipeline.
std::vector<float> reference(const std::vector<float>& in, const std::vector<float>& row, Shape s, bool suppress) { // Independent scalar reference on the CPU.
    std::vector<float> out(in.size()); // Do not modify the original input.
    for (int y = 0; y < s.h; ++y) for (int x = 0; x < s.w; ++x) { // Walk the coordinates directly; do not reuse the GPU thread mapping.
        std::size_t i = std::size_t(y) * s.w + x; // Row-major linear index.
        float v = suppress ? std::fmax(in[i] - 0.2f, 0.0f) + 0.03f : (in[i] + 0.1f) * 1.1f; // Two uniform preprocess branches.
        v = (v * 0.8f + 0.05f) * row[y]; // Multiply by the row weight after the affine transform; the order must not be changed.
        v = (std::fmax(v - 0.1f, 0.0f) + 0.05f) / 2.0f; // Use the known fixed scale of 2, not a full-image max normalization.
        out[i] = std::fmin(std::fmax(v, 0.0f), 1.0f); // Finally clamp to [0,1].
    } // Each pixel is independent; the work overall is O(N).
    return out; // The CPU reference is compared with each of the two GPU versions.
} // Do not use a GPU implementation to produce expected.
std::vector<float> reference_tiles(const std::vector<float>& in, Shape s) { // Independent reference that assigns each pixel to the tile it belongs to.
    std::vector<float> out(tiles(s), -std::numeric_limits<float>::infinity()); // An all-negative input must not be initialized to 0 either.
    for (int y = 0; y < s.h; ++y) for (int x = 0; x < s.w; ++x) { // Visit only valid pixels; there is no padding.
        std::size_t t = std::size_t(y / s.ty) * tiles_x(s) + x / s.tx; // The output is row-major by tile.
        out[t] = std::fmax(out[t], in[std::size_t(y) * s.w + x]); // Keep the maximum of each tile.
    } // Different from the GPU traversal, which is by block.
    return out; // The output is K maxima.
} // Total work is O(N); the extra output is O(K).
void close_vectors(const std::vector<float>& got, const std::vector<float>& expected, const std::string& name) { // Check every element; looking only at the average error is not enough.
    if (got.size() != expected.size()) throw std::runtime_error(name + ": shape mismatch"); // Check the output length first.
    for (std::size_t i = 0; i < got.size(); ++i) { // Catch an edge-tile error and a single-point error.
        float tolerance = 2e-6f + 2e-5f * std::fabs(expected[i]); // Absolute plus relative tolerance; do not compare floating-point bit patterns.
        if (!std::isfinite(got[i]) || std::fabs(got[i] - expected[i]) > tolerance) throw std::runtime_error(name + ": mismatch at " + std::to_string(i)); // A NaN must fail as well.
    } // Do not depend on assert, which NDEBUG can turn off.
} // Return only if every element passed.
std::vector<float> simulate_tile_threads(const std::vector<float>& in, Shape s) { // Checks indexing and reduction math only; it cannot simulate GPU synchronization or a hardware race.
    std::vector<float> out(tiles(s)); // Simulate the GPU output layout.
    for (int by = 0; by < tiles_y(s); ++by) for (int bx = 0; bx < tiles_x(s); ++bx) { // Each block corresponds to one tile.
        float shared[256]; // Simulate the local result of each of the 256 threads.
        for (unsigned tid = 0; tid < 256; ++tid) { // Enumerate the virtual threads serially.
            float v = -std::numeric_limits<float>::infinity(); // An all-negative input needs negative infinity.
            for (std::size_t j = tid; j < std::size_t(s.tx) * s.ty; j += 256) { // The same division of work among threads as the kernel.
                std::size_t x = std::size_t(bx) * s.tx + j % s.tx, y = std::size_t(by) * s.ty + j / s.tx; // Simulate global coordinates.
                if (x < std::size_t(s.w) && y < std::size_t(s.h)) v = std::fmax(v,in[y*s.w+x]); // A pixel outside the image is not read.
            } // Each thread finishes its local reduction.
            shared[tid] = v; // Equivalent to every write having completed before the first barrier.
        } // The CPU loop is naturally serial and does not prove GPU synchronization safety.
        for (unsigned stride = 128; stride; stride >>= 1) for (unsigned tid = 0; tid < stride; ++tid) shared[tid] = std::fmax(shared[tid],shared[tid+stride]); // Reduce one stage at a time.
        out[std::size_t(by)*tiles_x(s)+bx] = shared[0]; // An independent output slot.
    } // Every virtual block has finished.
    return out; // Used only to compare with the independent per-pixel CPU reference.
} // The real GPU test must still be run on Colab.
void host_tests() { // Tests of the math contract and the reference logic that can run locally on a Mac.
    Shape s{3,2,2,2}; // One complete tile and one tile on the right edge.
    close_vectors(reference_tiles({-6,-5,-4,-3,-2,-1}, s), {-2,-1}, "hand negative max"); // A hand-computed independent oracle, so a zero-initialization error is caught.
    Shape one{1,1,1,1}; // The weight of a single pixel must be 1.
    close_vectors(weights(one), {1}, "one row weight"); // Check normalization of the row weights.
    close_vectors(reference({0.25f}, {1}, one, true), {0.032f}, "hand suppress"); // (0.05+0.03)*.8+.05=.114, then postprocess=.064/2.
    close_vectors(reference({0.25f}, {1}, one, false), {0.154f}, "hand contrast"); // .35*1.1*.8+.05=.358, then postprocess=.308/2.
    int rejected = 0; // Record whether an invalid input is rejected.
    for (Shape bad : {Shape{0,1,1,1}, Shape{1,-1,1,1}, Shape{1,1,0,1}}) { try { validate(bad); } catch (const std::runtime_error&) { ++rejected; } } // Do not launch an empty grid.
    if (rejected != 3) throw std::runtime_error("invalid shape accepted"); // Fail the test explicitly.
    std::mt19937 shapes(20261211); // Repeatably generate 200 small sizes and arbitrary tiles.
    for (int trial = 0; trial < 200; ++trial) { // Cover an out-of-range edge, a tile larger than the image, and a non-power of two.
        Shape random_shape{1+int(shapes()%97),1+int(shapes()%79),1+int(shapes()%43),1+int(shapes()%47)}; // Keep the local test fast.
        auto a = input_data(random_shape,trial%3); // Rotate through random, all-negative, and constant.
        close_vectors(simulate_tile_threads(a,random_shape),reference_tiles(a,random_shape),"host mapping simulation"); // A reference that does not share the output-addressing algorithm.
    } // ASan/UBSan can check an illegal memory access in this CPU simulation.
    std::cout << "PASS HOST: hand oracles, invalid dimensions, 200 mapping simulations (not a GPU test)\n"; // Do not present the host tests as a CUDA pass.
} // GPU mode runs this same suite first.
#ifndef HOST_ONLY // The code below needs the NVIDIA CUDA toolchain and a device.
void check(cudaError_t result, const char* expr, int line) { // One failure path for every runtime API.
    if (result != cudaSuccess) throw std::runtime_error(std::string(expr) + " at line " + std::to_string(line) + ": " + cudaGetErrorString(result)); // Include the location of the failure.
} // main prints the exception; resource objects are released while the stack unwinds.
#define CUDA(call) check((call), #call, __LINE__) // Keep the expression and the line number.
struct Buffer { // A non-copyable RAII object for device memory.
    float* p = nullptr; // A null pointer makes destruction safe.
    explicit Buffer(std::size_t count) { CUDA(cudaMalloc(reinterpret_cast<void**>(&p), count * sizeof(float))); } // Allocate once and reuse.
    ~Buffer() { if (p) cudaFree(p); } // The destructor does not throw; a normal call has already checked the error synchronously.
    Buffer(const Buffer&) = delete; // Avoid a double free.
    Buffer& operator=(const Buffer&) = delete; // Avoid confused ownership.
}; // cudaMalloc/cudaFree stay out of the performance measurement.
struct Event { // Manage the lifetime of a CUDA event.
    cudaEvent_t e{}; // Hold the event handle.
    Event() { CUDA(cudaEventCreate(&e)); } // Timing is enabled by default.
    ~Event() { cudaEventDestroy(e); } // Release the event.
    Event(const Event&) = delete; // Prevent destroying it twice.
}; // Create the events outside the sampling loop.
__global__ void preprocess(const float* in, float* a, std::size_t n, bool suppress) { // Baseline, first stage.
    std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; // Adjacent threads access adjacent pixels.
    if (i < n) a[i] = suppress ? fmaxf(in[i] - 0.2f, 0.0f) + 0.03f : (in[i] + 0.1f) * 1.1f; // No dependence between pixels.
} // suppress is one uniform parameter, so it does not diverge per pixel.
__global__ void affine_weight(const float* a, float* b, const float* row, std::size_t n, int w) { // Baseline, second stage.
    std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; // A one-dimensional grid covers the whole image.
    if (i < n) b[i] = (a[i] * 0.8f + 0.05f) * row[i / w]; // Load and store the intermediate result on its own.
} // Keep the same arithmetic order as the CPU.
__global__ void postprocess(const float* b, float* out, std::size_t n) { // Baseline, third stage.
    std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; // Compute the global pixel index.
    if (i < n) { float v = (fmaxf(b[i] - 0.1f, 0.0f) + 0.05f) / 2.0f; out[i] = fminf(fmaxf(v, 0.0f), 1.0f); } // Normalize by the known scale and clamp.
} // There is no block barrier, and an out-of-range thread does not access memory.
__global__ void fused(const float* in, float* out, const float* row, std::size_t n, int w, bool suppress) { // Fuse the three pointwise stages.
    std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; // Keep the same thread layout as the baseline.
    if (i >= n) return; // This kernel has no barrier, so an early return is safe.
    float v = suppress ? fmaxf(in[i] - 0.2f, 0.0f) + 0.03f : (in[i] + 0.1f) * 1.1f; // After the first load, compute in registers.
    v = (v * 0.8f + 0.05f) * row[i / w]; // Use the cached fixed row weight.
    v = (fmaxf(v - 0.1f, 0.0f) + 0.05f) / 2.0f; // Do not change the meaning of the operation.
    out[i] = fminf(fmaxf(v, 0.0f), 1.0f); // Write the image result only once, at the end.
} // Do not force-fuse the tile reduction; it needs synchronization across pixels.
__global__ void tile_max(const float* in, float* out, int w, int h, int tx, int ty) { // Each block is responsible for one tile.
    __shared__ float partial[256]; // Fixed 256 thread slots, decoupled from the tile area.
    unsigned tid = threadIdx.x; // Launch contract: 256 threads in one dimension.
    float v = -CUDART_INF_F; // Identity element for max, so an all-negative tile is handled correctly.
    std::size_t area = std::size_t(tx) * ty; // A tile may be a non-power of two and may be larger than 256 pixels.
    for (std::size_t j = tid; j < area; j += blockDim.x) { // Each thread locally walks several pixels of the tile.
        std::size_t x = std::size_t(blockIdx.x) * tx + j % tx; // Map the local linear coordinate onto the global column.
        std::size_t y = std::size_t(blockIdx.y) * ty + j / tx; // Global row coordinate.
        if (x < std::size_t(w) && y < std::size_t(h)) v = fmaxf(v, in[y * w + x]); // Padding is not read, and it contributes negative infinity.
    } // Every thread keeps taking part in the synchronization; do not return on an out-of-range index.
    partial[tid] = v; // Store the local maximum from the register.
    __syncthreads(); // Barrier: wait until every shared-memory slot has been written.
    for (unsigned stride = 128; stride; stride >>= 1) { // The 256 slots are fixed, so the reduction can go by powers of two.
        if (tid < stride) partial[tid] = fmaxf(partial[tid], partial[tid + stride]); // The lower half of the threads merges the two groups.
        __syncthreads(); // Barrier: the dependent writes finish before the next stage reads them.
    } // After eight rounds, slot 0 holds the maximum of the whole tile.
    if (tid == 0) out[std::size_t(blockIdx.y) * gridDim.x + blockIdx.x] = partial[0]; // The single output location for this block.
} // No synchronization across blocks, and no atomic over the whole image.
struct Workspace { // Both versions fairly use the same set of preallocated buffers.
    Buffer input, a, b, output, row, maximum; // Only the baseline uses a/b, and neither is allocated inside the timed region.
    explicit Workspace(Shape s) : input(pixels(s)), a(pixels(s)), b(pixels(s)), output(pixels(s)), row(s.h), maximum(tiles(s)) {} // Reserve every output.
}; // The total preallocation is 4N+H+K floats.
void launch(Workspace& d, Shape s, bool suppress, bool use_fused) { // Both implementations output the image and the tile max of that image.
    std::size_t n = pixels(s); // The shared count of valid pixels.
    unsigned blocks = unsigned((n + 255) / 256); // One-dimensional, 256-thread, pointwise kernels.
    if (use_fused) { fused<<<blocks,256>>>(d.input.p,d.output.p,d.row.p,n,s.w,suppress); CUDA(cudaGetLastError()); } // One pointwise launch.
    else { // The baseline uses three separate kernels, run in order on the default stream.
        preprocess<<<blocks,256>>>(d.input.p,d.a.p,n,suppress); CUDA(cudaGetLastError()); // Input into a.
        affine_weight<<<blocks,256>>>(d.a.p,d.b.p,d.row.p,n,s.w); CUDA(cudaGetLastError()); // a into b.
        postprocess<<<blocks,256>>>(d.b.p,d.output.p,n); CUDA(cudaGetLastError()); // b into the final image.
    } // Data dependence on the default stream needs no device synchronization in between.
    tile_max<<<dim3(tiles_x(s),tiles_y(s)),256>>>(d.output.p,d.maximum.p,s.w,s.h,s.tx,s.ty); CUDA(cudaGetLastError()); // The same independent reduction is used for both versions.
} // The resident whole is 4 or 2 kernel launches, not 3 or 1.
void gpu_tests() { // Compare the CPU reference with real GPU output; this can run only on an NVIDIA device.
    int cases = 0; // Compare every shape, pattern, branch, and version on its own.
    for (Shape s : {Shape{1,1,1,1}, Shape{3,2,2,2}, Shape{17,19,16,16}, Shape{31,33,3,5}, Shape{65,37,17,19}, Shape{129,67,67,23}, Shape{256,128,16,16}}) { // A single point, odd sizes, edges, non-powers of two, and a tile larger than 256.
        validate(s); Workspace d(s); auto row = weights(s); // Allocate once per test shape.
        CUDA(cudaMemcpy(d.row.p,row.data(),row.size()*sizeof(float),cudaMemcpyHostToDevice)); // Upload the fixed weights.
        for (int pattern = 0; pattern < 3; ++pattern) { // Random, all-negative, and constant inputs.
            auto in = input_data(s,pattern); CUDA(cudaMemcpy(d.input.p,in.data(),in.size()*sizeof(float),cudaMemcpyHostToDevice)); // Upload the input.
            auto raw_max = reference_tiles(in,s); // Directly test the unclamped reduction of an all-negative image.
            tile_max<<<dim3(tiles_x(s),tiles_y(s)),256>>>(d.input.p,d.maximum.p,s.w,s.h,s.tx,s.ty); CUDA(cudaGetLastError()); // Expose a wrong initialization to 0; do not test only the nonnegative pipeline output.
            std::vector<float> got_max(tiles(s)); CUDA(cudaMemcpy(got_max.data(),d.maximum.p,got_max.size()*sizeof(float),cudaMemcpyDeviceToHost)); // The blocking copy-back also checks for an execution error.
            close_vectors(got_max,raw_max,"raw tile max"); // Correctness of the independent reduction.
            for (bool suppress : {false,true}) for (bool use_fused : {false,true}) { // Full coverage of both branches and both implementations.
                auto expected = reference(in,row,s,suppress); auto expected_max = reference_tiles(expected,s); // The CPU independently produces both outputs.
                launch(d,s,suppress,use_fused); // Run the full GPU path.
                std::vector<float> got(in.size()); CUDA(cudaMemcpy(got.data(),d.output.p,got.size()*sizeof(float),cudaMemcpyDeviceToHost)); // Check the image output element by element.
                CUDA(cudaMemcpy(got_max.data(),d.maximum.p,got_max.size()*sizeof(float),cudaMemcpyDeviceToHost)); // The tile output must be checked as well.
                close_vectors(got,expected,"pipeline"); close_vectors(got_max,expected_max,"pipeline tile max"); ++cases; // Count a pass only when both outputs are entirely correct.
            } // Do not compare only the two GPU versions, so a shared error cannot mask itself.
        } // All three inputs are done.
    } // 84 full pipeline checks, plus 21 raw tile checks.
    std::cout << "PASS GPU: " << cases << " pipeline cases + 21 raw tile cases\n"; // Print only after a successful run on a real device.
} // Compute Sanitizer can check the same cases in test-only mode.
void benchmark(int samples, const std::string& path) { // Call this only after every correctness test has passed.
    std::ofstream csv(path); if (!csv) throw std::runtime_error("cannot write CSV"); // If the evidence cannot be saved, fail explicitly.
    csv << "width,height,tile_x,tile_y,suppress,variant,scope,sample,ms\n" << std::setprecision(9); // Raw data for every call; do not average ahead of time.
    for (Shape s : {Shape{1921,1081,16,16}, Shape{2048,2048,16,16}, Shape{4096,4096,16,16}}) { // One image that does not divide evenly, and two larger sizes.
        validate(s); Workspace d(s); auto row = weights(s); auto in = input_data(s,0); // Synthetic input, with the size and the seed fixed.
        std::vector<float> out(pixels(s)), maximum(tiles(s)); // Reuse pageable host memory for the outputs.
        CUDA(cudaMemcpy(d.row.p,row.data(),row.size()*sizeof(float),cudaMemcpyHostToDevice)); // The weights stay resident and are not charged against repeated frames.
        CUDA(cudaMemcpy(d.input.p,in.data(),in.size()*sizeof(float),cudaMemcpyHostToDevice)); // At the resident start, the data is already on the GPU.
        for (bool suppress : {false,true}) { // Do not generalize a measurement of only one branch to the whole function.
            for (int warm = 0; warm < 5; ++warm) for (bool use_fused : {false,true}) launch(d,s,suppress,use_fused); // Warm up each version five times.
            CUDA(cudaDeviceSynchronize()); Event start, stop; // Exclude work already queued, and exclude creation of the events.
            for (int sample = 0; sample < samples; ++sample) for (int slot = 0; slot < 2; ++slot) { // Alternate the order of the two versions from sample to sample, to reduce a fixed order bias.
                bool use_fused = ((sample + slot) % 2 == 1); // Even samples run baseline first; odd samples run fused first.
                CUDA(cudaEventRecord(start.e)); launch(d,s,suppress,use_fused); CUDA(cudaEventRecord(stop.e)); // Events on the same stream bracket all of the kernels and none of the transfers.
                CUDA(cudaEventSynchronize(stop.e)); float ms = 0; CUDA(cudaEventElapsedTime(&ms,start.e,stop.e)); // After the wait, read the real elapsed time from the GPU events.
                csv << s.w << ',' << s.h << ',' << s.tx << ',' << s.ty << ',' << suppress << ',' << (use_fused?"fused":"baseline") << ",resident_pipeline_and_tiles," << sample << ',' << ms << '\n'; // Record the GPU-resident path.
                auto before = std::chrono::steady_clock::now(); // The start of the per-frame call, as the host sees it.
                CUDA(cudaMemcpy(d.input.p,in.data(),in.size()*sizeof(float),cudaMemcpyHostToDevice)); // Include the full-image H2D.
                launch(d,s,suppress,use_fused); // Include the kernels and the launch/API overhead.
                CUDA(cudaMemcpy(out.data(),d.output.p,out.size()*sizeof(float),cudaMemcpyDeviceToHost)); // D2H of the image result, waiting until that work has finished.
                CUDA(cudaMemcpy(maximum.data(),d.maximum.p,maximum.size()*sizeof(float),cudaMemcpyDeviceToHost)); // D2H of the tile result, under the same data contract.
                auto after = std::chrono::steady_clock::now(); // This includes completion of both output copies.
                double e2e = std::chrono::duration<double,std::milli>(after-before).count(); // Host wall-clock milliseconds; do not substitute a CUDA event.
                csv << s.w << ',' << s.h << ',' << s.tx << ',' << s.ty << ',' << suppress << ',' << (use_fused?"fused":"baseline") << ",reused_workspace_e2e," << sample << ',' << e2e << '\n'; // Explicitly excludes allocation, weight generation, and file I/O.
            } // Each version and each scope keeps one raw observation per sample index.
            auto expected = reference(in,row,s,suppress); auto expected_max = reference_tiles(expected,s); // Independent CPU reference at the large sizes; verification is not timed.
            for (bool verify_fused : {false,true}) { // At the large sizes, check both versions separately; do not check only the last sample.
                launch(d,s,suppress,verify_fused); // Run the verification call, which is not timed.
                CUDA(cudaMemcpy(out.data(),d.output.p,out.size()*sizeof(float),cudaMemcpyDeviceToHost)); // Copy the full image back.
                CUDA(cudaMemcpy(maximum.data(),d.maximum.p,maximum.size()*sizeof(float),cudaMemcpyDeviceToHost)); // Copy every tile back.
                close_vectors(out,expected,"benchmark image"); close_vectors(maximum,expected_max,"benchmark tiles"); // Check every output element.
            } // Do not include the verification time in any sample.
        } // Release the workspace after both branches have finished.
        std::cout << "BENCH completed " << s.w << 'x' << s.h << '\n'; // Do not insert progress into the raw CSV.
    } // Do not collapse different sizes into one speedup.
    csv.close(); if (!csv) throw std::runtime_error("CSV write failed"); // Check the final status of the write to disk.
} // The Colab runner saves the hardware, the driver, and the compile command along with this.
#endif // End of the GPU-only code.
int main(int argc, char** argv) { // Shared entry point for both builds.
    try { // A test or API call that does not pass produces a nonzero exit code.
        host_tests(); // First run the hand-computed oracle, which does not depend on a GPU.
#ifndef HOST_ONLY // The host-only build must not emit GPU measurement data.
        int count = 0; CUDA(cudaGetDeviceCount(&count)); if (count == 0) throw std::runtime_error("NVIDIA GPU required"); // Fail immediately if there is no GPU.
        cudaDeviceProp prop{}; CUDA(cudaGetDeviceProperties(&prop,0)); CUDA(cudaSetDevice(0)); // Use the first GPU explicitly.
        std::cout << "GPU: " << prop.name << ", compute " << prop.major << '.' << prop.minor << '\n'; // Record the device information.
        gpu_tests(); // Every execution runs the real correctness tests first.
        if (argc > 1 && std::string(argv[1]) == "--test-only") return 0; // A sanitizer run and a quick check do not need the benchmark.
        int samples = argc > 1 ? std::stoi(argv[1]) : 30; if (samples < 5 || samples > 1000) throw std::runtime_error("samples must be 5..1000"); // Avoid a meaningless statistic or an accidentally very long run.
        benchmark(samples,argc > 2 ? argv[2] : "samples.csv"); // Write the raw timings; the default is 30 per group.
        std::cout << "PASS: correctness + benchmark; CSV complete\n"; // Emit the success marker only after every large-size verification has finished.
#else // Host-only mode tests only the CPU contract.
        (void)argc; (void)argv; // Avoid an unused-parameter warning.
#endif // The difference between the two modes is explicit in the log.
        return 0; // Successful exit.
    } catch (const std::exception& e) { std::cerr << "FAIL: " << e.what() << '\n'; return 1; } // Do not swallow the error, and do not fake success.
} // The program ends; RAII releases the resources.
