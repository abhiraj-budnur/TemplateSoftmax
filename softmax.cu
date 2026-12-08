
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <math_constants.h>

#include <thread>
#include <iostream>
#include <vector>
#include <chrono>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <limits>
#include <cstdlib>
#include <stdexcept>
#include <cstdint>

#define CUDA_CHECK(call)                                        \
   do                                                           \
   {                                                            \
      cudaError_t err = (call);                                 \
      if (err != cudaSuccess)                                   \
      {                                                         \
         std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                   << " at line " << __LINE__ << std::endl;     \
         std::exit(EXIT_FAILURE);                               \
      }                                                         \
   } while (0)

// ============================================================
// CONFIGURATION
// ============================================================

constexpr int B = 128;
constexpr int N = 16384;

constexpr int THREADS = 256;

constexpr int INIT_THREADS = 256;
constexpr int INIT_BLOCKS = 256;

constexpr int WARMUP_ITERATIONS = 10;
constexpr int BENCHMARK_ITERATIONS = 1000;
constexpr int INIT_BENCHMARK_ITERATIONS = 10;

constexpr unsigned int SEED = 12345;

// ============================================================
// GPU PHILOX RANDOM INITIALIZATION
// ============================================================

__global__ void initialize_random_kernel(
    float *__restrict__ input,
    size_t count,
    unsigned long long seed)
{
   const size_t tid =
       static_cast<size_t>(blockIdx.x) * blockDim.x +
       threadIdx.x;

   const size_t total_threads =
       static_cast<size_t>(gridDim.x) * blockDim.x;

   // One independent Philox state per GPU thread.
   curandStatePhilox4_32_10_t state;

   curand_init(
       seed,
       static_cast<unsigned long long>(tid),
       0,
       &state);

   // Generate four FP32 random numbers per invocation.
   const size_t stride = total_threads * 4;

   for (size_t base = tid * 4;
        base < count;
        base += stride)
   {
      const float4 random_values =
          curand_uniform4(&state);

      // Transform [0,1] into [-5,5].
      if (base < count)
         input[base] = -5.0f + 10.0f * random_values.x;

      if (base + 1 < count)
         input[base + 1] = -5.0f + 10.0f * random_values.y;

      if (base + 2 < count)
         input[base + 2] = -5.0f + 10.0f * random_values.z;

      if (base + 3 < count)
         input[base + 3] = -5.0f + 10.0f * random_values.w;
   }
}

void launch_gpu_initialization(
    float *d_input,
    size_t count,
    unsigned long long seed)
{
   constexpr size_t THREAD_COUNT =
       static_cast<size_t>(INIT_BLOCKS) * INIT_THREADS;

   const size_t required_blocks =
       (count + THREAD_COUNT * 4 - 1) /
       (THREAD_COUNT * 4);

   const int blocks = static_cast<int>(
       std::min(
           static_cast<size_t>(INIT_BLOCKS),
           std::max(static_cast<size_t>(1), required_blocks)));

   initialize_random_kernel<<<blocks, INIT_THREADS>>>(
       d_input,
       count,
       seed);

   CUDA_CHECK(cudaGetLastError());
}

// ============================================================
// GPU INITIALIZATION BENCHMARK
// ============================================================

float benchmark_initialization(
    float *d_input,
    size_t count,
    unsigned long long seed)
{
   for (int i = 0; i < 2; ++i)
   {
      launch_gpu_initialization(
          d_input, count, seed);
   }

   CUDA_CHECK(cudaDeviceSynchronize());

   cudaEvent_t start, stop;

   CUDA_CHECK(cudaEventCreate(&start));
   CUDA_CHECK(cudaEventCreate(&stop));

   CUDA_CHECK(cudaEventRecord(start));

   for (int i = 0; i < INIT_BENCHMARK_ITERATIONS; ++i)
   {
      launch_gpu_initialization(
          d_input, count, seed);
   }

   CUDA_CHECK(cudaEventRecord(stop));
   CUDA_CHECK(cudaEventSynchronize(stop));

   float elapsed_ms = 0.0f;

   CUDA_CHECK(cudaEventElapsedTime(
       &elapsed_ms, start, stop));

   CUDA_CHECK(cudaEventDestroy(start));
   CUDA_CHECK(cudaEventDestroy(stop));

   return elapsed_ms / INIT_BENCHMARK_ITERATIONS;
}

// ============================================================
// GPU SOFTMAX KERNEL
// ============================================================

__global__ void softmax_kernel(
    const float *__restrict__ input,
    float *__restrict__ output,
    int N)
{
   const int row = blockIdx.x;
   const int tid = threadIdx.x;

   const float *x =
       input + static_cast<size_t>(row) * N;

   float *y =
       output + static_cast<size_t>(row) * N;

   extern __shared__ float shared[];

   // ---------------------------------------------------------
   // STEP 1: FIND ROW MAXIMUM
   // ---------------------------------------------------------

   float local_max = -CUDART_INF_F;

   for (int i = tid; i < N; i += blockDim.x)
   {
      local_max = fmaxf(local_max, x[i]);
   }

   shared[tid] = local_max;

   __syncthreads();

   for (int stride = blockDim.x / 2;
        stride > 0;
        stride >>= 1)
   {
      if (tid < stride)
      {
         shared[tid] =
             fmaxf(shared[tid], shared[tid + stride]);
      }

      __syncthreads();
   }

   const float row_max = shared[0];

   // ---------------------------------------------------------
   // STEP 2: EXPONENTIAL SUM
   // ---------------------------------------------------------

   float local_sum = 0.0f;

   for (int i = tid; i < N; i += blockDim.x)
   {
      local_sum += expf(x[i] - row_max);
   }

   shared[tid] = local_sum;

   __syncthreads();

   for (int stride = blockDim.x / 2;
        stride > 0;
        stride >>= 1)
   {
      if (tid < stride)
      {
         shared[tid] += shared[tid + stride];
      }

      __syncthreads();
   }

   const float denominator = shared[0];

   // ---------------------------------------------------------
   // STEP 3: NORMALIZATION
   // ---------------------------------------------------------

   for (int i = tid; i < N; i += blockDim.x)
   {
      y[i] = expf(x[i] - row_max) / denominator;
   }
}

// ============================================================
// GPU SOFTMAX LAUNCHER
// ============================================================

void launch_softmax(
    const float *input,
    float *output,
    int B,
    int N)
{
   softmax_kernel<<<
       B,
       THREADS,
       THREADS * sizeof(float)>>>(
           input,
           output,
           N);

   CUDA_CHECK(cudaGetLastError());
}

// ============================================================
// CPU SOFTMAX REFERENCE
// ============================================================

void softmaxCPU(
    const std::vector<float> &input,
    std::vector<float> &output,
    int B,
    int N)
{
   unsigned int num_threads =
       std::thread::hardware_concurrency();

   if (num_threads == 0)
      num_threads = 1;

   num_threads = std::min(
       num_threads,
       static_cast<unsigned int>(B));

   std::cout << "CPU Threads: "
             << num_threads << '\n';

   std::vector<std::thread> workers;

   workers.reserve(num_threads);

   auto worker = [&](int start_row, int end_row)
   {
      for (int row = start_row;
           row < end_row;
           row++)
      {
         const size_t offset =
             static_cast<size_t>(row) * N;

         float maxValue =
             -std::numeric_limits<float>::infinity();

         for (int i = 0; i < N; i++)
         {
            maxValue = std::max(
                maxValue,
                input[offset + i]);
         }

         double sum = 0.0;

         for (int i = 0; i < N; i++)
         {
            sum += std::exp(
                static_cast<double>(
                    input[offset + i] - maxValue));
         }

         for (int i = 0; i < N; i++)
         {
            output[offset + i] =
                static_cast<float>(
                    std::exp(
                        static_cast<double>(
                            input[offset + i] - maxValue)) /
                    sum);
         }
      }
   };

   const int base_rows =
       B / static_cast<int>(num_threads);

   const int remainder =
       B % static_cast<int>(num_threads);

   int start_row = 0;

   for (unsigned int t = 0;
        t < num_threads;
        t++)
   {
      const int thread_rows =
          base_rows +
          (t < static_cast<unsigned int>(remainder) ? 1 : 0);

      const int end_row =
          start_row + thread_rows;

      workers.emplace_back(
          worker,
          start_row,
          end_row);

      start_row = end_row;
   }

   for (auto &thread : workers)
   {
      thread.join();
   }
}

// ============================================================
// VALIDATION
// ============================================================

struct ErrorStats
{
   float max_abs_error = 0.0f;
   float max_rel_error = 0.0f;

   bool finite = true;
   bool passed = true;
};

ErrorStats validate_output(
    const std::vector<float> &actual,
    const std::vector<float> &reference)
{
   constexpr float ATOL = 1.0e-5f;
   constexpr float RTOL = 1.0e-4f;

   ErrorStats stats;

   for (size_t i = 0; i < actual.size(); i++)
   {
      const float a = actual[i];
      const float b = reference[i];

      if (!std::isfinite(a) ||
          !std::isfinite(b))
      {
         stats.finite = false;
         stats.passed = false;
         continue;
      }

      const float abs_error =
          std::fabs(a - b);

      const float rel_error =
          abs_error /
          std::max(std::fabs(b), 1.0e-8f);

      stats.max_abs_error =
          std::max(stats.max_abs_error, abs_error);

      stats.max_rel_error =
          std::max(stats.max_rel_error, rel_error);

      if (abs_error > ATOL + RTOL * std::fabs(b))
      {
         stats.passed = false;
      }
   }

   return stats;
}

// ============================================================
// GPU SOFTMAX BENCHMARK
// ============================================================

float benchmark_gpu_ms(
    const float *d_input,
    float *d_output,
    int B,
    int N,
    int warmup = WARMUP_ITERATIONS,
    int iterations = BENCHMARK_ITERATIONS)
{
   for (int i = 0; i < warmup; i++)
   {
      launch_softmax(
          d_input,
          d_output,
          B,
          N);
   }

   CUDA_CHECK(cudaDeviceSynchronize());

   cudaEvent_t start, stop;

   CUDA_CHECK(cudaEventCreate(&start));
   CUDA_CHECK(cudaEventCreate(&stop));

   CUDA_CHECK(cudaEventRecord(start));

   for (int i = 0; i < iterations; i++)
   {
      launch_softmax(
          d_input,
          d_output,
          B,
          N);
   }

   CUDA_CHECK(cudaGetLastError());

   CUDA_CHECK(cudaEventRecord(stop));

   CUDA_CHECK(cudaEventSynchronize(stop));

   float elapsed_ms = 0.0f;

   CUDA_CHECK(cudaEventElapsedTime(
       &elapsed_ms,
       start,
       stop));

   CUDA_CHECK(cudaEventDestroy(start));
   CUDA_CHECK(cudaEventDestroy(stop));

   return elapsed_ms / iterations;
}

// ============================================================
// MAIN
// ============================================================

int main()
{
   float *d_input = nullptr;
   float *d_output = nullptr;

   try
   {
      const size_t totalElements =
          static_cast<size_t>(B) * N;

      if (totalElements >
          std::numeric_limits<size_t>::max() / sizeof(float))
      {
         throw std::runtime_error(
             "Allocation size overflow");
      }

      const size_t bytes =
          totalElements * sizeof(float);

      const unsigned int seed = SEED;

      // ------------------------------------------------------
      // DEVICE INFORMATION
      // ------------------------------------------------------

      int deviceId = 0;

      CUDA_CHECK(cudaGetDevice(&deviceId));

      cudaDeviceProp prop{};

      CUDA_CHECK(cudaGetDeviceProperties(
          &prop,
          deviceId));

      // ------------------------------------------------------
      // HOST BUFFERS
      // ------------------------------------------------------

      std::vector<float> h_input(totalElements);
      std::vector<float> h_output(totalElements);
      std::vector<float> h_reference(totalElements);

      // ------------------------------------------------------
      // GPU MEMORY ALLOCATION
      // ------------------------------------------------------

      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(&d_input),
          bytes));

      CUDA_CHECK(cudaMalloc(
          reinterpret_cast<void **>(&d_output),
          bytes));

      // ------------------------------------------------------
      // GPU RANDOM INITIALIZATION
      // ------------------------------------------------------

      std::cout
          << "Initializing input directly on GPU using Philox...\n";

      launch_gpu_initialization(
          d_input,
          totalElements,
          seed);

      CUDA_CHECK(cudaDeviceSynchronize());

      // Benchmark initialization separately.
      const float initialization_ms =
          benchmark_initialization(
              d_input,
              totalElements,
              seed);

      // ------------------------------------------------------
      // COPY GENERATED INPUT TO CPU FOR REFERENCE
      // ------------------------------------------------------

      CUDA_CHECK(cudaMemcpy(
          h_input.data(),
          d_input,
          bytes,
          cudaMemcpyDeviceToHost));

      // ------------------------------------------------------
      // CPU REFERENCE
      // ------------------------------------------------------

      auto cpuStart = std::chrono::steady_clock::now();

      softmaxCPU(
          h_input,
          h_reference,
          B,
          N);

      auto cpuEnd = std::chrono::steady_clock::now();

      double cpuTime =
          std::chrono::duration<double, std::milli>(
              cpuEnd - cpuStart)
              .count();

      // ------------------------------------------------------
      // GPU SOFTMAX WARMUP
      // ------------------------------------------------------

      for (int i = 0; i < WARMUP_ITERATIONS; i++)
      {
         launch_softmax(
             d_input,
             d_output,
             B,
             N);
      }

      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaDeviceSynchronize());

      // ------------------------------------------------------
      // GPU SOFTMAX BENCHMARK
      // ------------------------------------------------------

      cudaEvent_t start, stop;

      CUDA_CHECK(cudaEventCreate(&start));
      CUDA_CHECK(cudaEventCreate(&stop));

      CUDA_CHECK(cudaEventRecord(start));

      for (int i = 0; i < BENCHMARK_ITERATIONS; i++)
      {
         launch_softmax(
             d_input,
             d_output,
             B,
             N);
      }

      CUDA_CHECK(cudaGetLastError());

      CUDA_CHECK(cudaEventRecord(stop));
      CUDA_CHECK(cudaEventSynchronize(stop));

      float totalElapsed = 0.0f;

      CUDA_CHECK(cudaEventElapsedTime(
          &totalElapsed,
          start,
          stop));

      const float ms =
          totalElapsed / BENCHMARK_ITERATIONS;

      // ------------------------------------------------------
      // COPY GPU OUTPUT TO CPU
      // ------------------------------------------------------

      CUDA_CHECK(cudaMemcpy(
          h_output.data(),
          d_output,
          bytes,
          cudaMemcpyDeviceToHost));

      // ------------------------------------------------------
      // VALIDATION
      // ------------------------------------------------------

      float maxAbsError = 0.0f;
      float maxRelError = 0.0f;

      bool allFinite = true;

      for (size_t i = 0; i < totalElements; i++)
      {
         const float gpu = h_output[i];
         const float cpu = h_reference[i];

         if (!std::isfinite(gpu) ||
             !std::isfinite(cpu))
         {
            allFinite = false;
            continue;
         }

         const float absError =
             std::fabs(gpu - cpu);

         const float relError =
             absError /
             std::max(std::fabs(cpu), 1.0e-8f);

         maxAbsError =
             std::max(maxAbsError, absError);

         maxRelError =
             std::max(maxRelError, relError);
      }

      const float ABS_TOL = 1.0e-5f;
      const float REL_TOL = 1.0e-4f;

      bool passed = allFinite;

      for (size_t i = 0; i < totalElements && passed; i++)
      {
         const float gpu = h_output[i];
         const float cpu = h_reference[i];

         if (std::fabs(gpu - cpu) >
             ABS_TOL + REL_TOL * std::fabs(cpu))
         {
            passed = false;
         }
      }

      // ------------------------------------------------------
      // PERFORMANCE CALCULATIONS
      // ------------------------------------------------------

      const double seconds =
          static_cast<double>(ms) / 1000.0;

      const double logicalBytes =
          static_cast<double>(totalElements) *
          sizeof(float) * 3.0;

      const double bandwidth =
          logicalBytes / seconds / 1.0e9;

      const double elementsPerSecond =
          static_cast<double>(totalElements) / seconds;

      const double speedup =
          ms > 0.0f ? cpuTime / ms : 0.0;

      // ------------------------------------------------------
      // RESULTS
      // ------------------------------------------------------

      std::cout << std::scientific
                << std::setprecision(6);

      std::cout << "\n------------------------\n";
      std::cout << "CUDA Softmax - GPU Philox\n";
      std::cout << "------------------------\n";

      std::cout << "GPU: "
                << prop.name << '\n';

      std::cout << "Architecture: "
                << prop.major << "."
                << prop.minor << '\n';

      std::cout << "SM Count: "
                << prop.multiProcessorCount << '\n';

      std::cout << "Rows: "
                << B << '\n';

      std::cout << "Row Length: "
                << N << '\n';

      std::cout << "Data Type: FP32\n";

      std::cout << "Threads / Block: "
                << THREADS << '\n';

      std::cout << "Random Seed: "
                << seed << '\n';

      // ------------------------------------------------------
      // INITIALIZATION RESULTS
      // ------------------------------------------------------

      std::cout << "\nGPU INITIALIZATION\n";

      std::cout << "Generator: Philox\n";

      std::cout << "Initialization latency: "
                << initialization_ms << " ms\n";

      // ------------------------------------------------------
      // CORRECTNESS RESULTS
      // ------------------------------------------------------

      std::cout << "\nCORRECTNESS\n";

      std::cout << "All finite: "
                << (allFinite ? "YES" : "NO")
                << '\n';

      std::cout << "Maximum absolute error: "
                << maxAbsError << '\n';

      std::cout << "Maximum relative error: "
                << maxRelError << '\n';

      std::cout << "Validation: "
                << (passed ? "PASS" : "FAIL")
                << '\n';

      // ------------------------------------------------------
      // PERFORMANCE RESULTS
      // ------------------------------------------------------

      std::cout << "\nPERFORMANCE\n";

      std::cout << "CPU Reference Time: "
                << cpuTime << " ms\n";

      std::cout << "Softmax Kernel Latency: "
                << ms << " ms\n";

      std::cout << "Logical Bandwidth: "
                << bandwidth << " GB/s\n";

      std::cout << "Elements/sec: "
                << elementsPerSecond << '\n';

      std::cout << "CPU/GPU Speedup: "
                << speedup << "x\n";

      std::cout << "Warmup Iterations: "
                << WARMUP_ITERATIONS << '\n';

      std::cout << "Benchmark Iterations: "
                << BENCHMARK_ITERATIONS << '\n';

      // ------------------------------------------------------
      // CLEANUP
      // ------------------------------------------------------

      CUDA_CHECK(cudaEventDestroy(start));
      CUDA_CHECK(cudaEventDestroy(stop));

      CUDA_CHECK(cudaFree(d_input));
      CUDA_CHECK(cudaFree(d_output));

      return passed ? EXIT_SUCCESS : EXIT_FAILURE;
   }
   catch (const std::exception &e)
   {
      std::cerr << "Error: "
                << e.what() << '\n';

      if (d_input != nullptr)
         cudaFree(d_input);

      if (d_output != nullptr)
         cudaFree(d_output);

      return EXIT_FAILURE;
   }
}