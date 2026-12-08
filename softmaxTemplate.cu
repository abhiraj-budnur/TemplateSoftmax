#include <cuda_runtime.h>
#include <math_constants.h>
#include <thread>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <limits>

constexpr int N = 16384;
constexpr int THREADS = 512;
constexpr int WARPS = THREADS / 32;
constexpr unsigned int FULL_MASK = 0xffffffffu;

#define CUDA_CHECK(call)                                                  \
   do                                                                     \
   {                                                                      \
      cudaError_t err = (call);                                           \
      if (err != cudaSuccess)                                             \
      {                                                                   \
         std::cerr << "CUDA ERROR: " << cudaGetErrorString(err)           \
                   << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
         std::exit(EXIT_FAILURE);                                         \
      }                                                                   \
   } while (0)

__device__ __forceinline__ float warp_reduce_max(float v)
{
#pragma unroll
   for (int offset = 16; offset > 0; offset >>= 1)
   {
      float other = __shfl_down_sync(FULL_MASK, v, offset);
      v = fmaxf(v, other);
   }
   return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v)
{
#pragma unroll
   for (int offset = 16; offset > 0; offset >>= 1)
   {
      v += __shfl_down_sync(FULL_MASK, v, offset);
   }
   return v;
}

template <bool IS_MAX>
__device__ __forceinline__ float block_reduce(float v, float *scratch)
{
   const int lane = threadIdx.x & 31;
   const int warp = threadIdx.x >> 5;

   if constexpr (IS_MAX)
      v = warp_reduce_max(v);
   else
      v = warp_reduce_sum(v);

   if (lane == 0)
      scratch[warp] = v;

   __syncthreads();

   if (warp == 0)
   {
      v = (lane < WARPS) ? scratch[lane] : (IS_MAX ? -CUDART_INF_F : 0.0f);

      if constexpr (IS_MAX)
         v = warp_reduce_max(v);
      else
         v = warp_reduce_sum(v);

      if (lane == 0)
         scratch[0] = v;
   }

   __syncthreads();

   return scratch[0];
}

template <int BLOCK_THREADS>
__global__ void softmax_kernel(
    const float *__restrict__ input,
    float *__restrict__ output,
    int rows)
{
   constexpr int ITEMS = N / BLOCK_THREADS;

   const int row = blockIdx.x;
   const int tid = threadIdx.x;

   const float *x = input + static_cast<size_t>(row) * N;
   float *y = output + static_cast<size_t>(row) * N;

   __shared__ float scratch[BLOCK_THREADS / 32];

   float values[ITEMS];
   float local_max = -CUDART_INF_F;

#pragma unroll
   for (int i = 0; i < ITEMS; ++i)
   {
      float value = x[tid + i * BLOCK_THREADS];
      values[i] = value;
      local_max = fmaxf(local_max, value);
   }

   const float row_max = block_reduce<true>(local_max, scratch);

   float local_sum = 0.0f;

#pragma unroll
   for (int i = 0; i < ITEMS; ++i)
   {
      values[i] = __expf(values[i] - row_max);
      local_sum += values[i];
   }

   const float denominator = block_reduce<false>(local_sum, scratch);

   const float inv_sum = 1.0f / denominator;

#pragma unroll
   for (int i = 0; i < ITEMS; ++i)
      y[tid + i * BLOCK_THREADS] = values[i] * inv_sum;
}

void launch_softmax(
    const float *input,
    float *output,
    int rows,
    cudaStream_t stream = nullptr)
{
   softmax_kernel<THREADS><<<rows, THREADS, 0, stream>>>(
       input, output, rows);

   CUDA_CHECK(cudaGetLastError());
}

void cpu_softmax(
    const std::vector<float> &input,
    std::vector<float> &output,
    int rows)
{
   // Automatically detect available logical processors.
   unsigned int num_threads =
       std::thread::hardware_concurrency();

   // Fallback if detection fails.
   if (num_threads == 0)
   {
      num_threads = 1;
   }

   // Never create more threads than rows.
   num_threads = std::min(
       num_threads,
       static_cast<unsigned int>(rows));

   std::cout << "CPU Threads: "
             << num_threads << '\n';

   std::vector<std::thread> workers;
   workers.reserve(num_threads);

   auto worker = [&](int start_row, int end_row)
   {
      for (int r = start_row; r < end_row; ++r)
      {
         const size_t base =
             static_cast<size_t>(r) * N;

         // Find maximum value for numerical stability.
         float max_value =
             -std::numeric_limits<float>::infinity();

         for (int j = 0; j < N; ++j)
         {
            max_value = std::max(
                max_value,
                input[base + j]);
         }

         // Calculate exponential sum using double precision.
         double sum = 0.0;

         for (int j = 0; j < N; ++j)
         {
            const double e = std::exp(
                static_cast<double>(
                    input[base + j] - max_value));

            output[base + j] =
                static_cast<float>(e);

            sum += e;
         }

         // Normalize.
         const double inv_sum = 1.0 / sum;

         for (int j = 0; j < N; ++j)
         {
            output[base + j] =
                static_cast<float>(
                    static_cast<double>(
                        output[base + j]) *
                    inv_sum);
         }
      }
   };

   // Distribute rows evenly among workers.
   const int base_rows =
       rows / static_cast<int>(num_threads);

   const int remainder =
       rows % static_cast<int>(num_threads);

   int start_row = 0;

   for (unsigned int t = 0; t < num_threads; ++t)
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

   // Synchronize all workers.
   for (auto &thread : workers)
   {
      thread.join();
   }
}

void generate_random_input(
    std::vector<float> &input,
    unsigned int seed)
{
   std::mt19937 generator(seed);
   std::normal_distribution<float> distribution(0.0f, 1.0f);

   for (float &value : input)
      value = distribution(generator);
}

struct Errorstats
{
   float max_abs_error = 0.0f;
   float max_rel_error = 0.0f;
   float max_row_sum_error = 0.0f;
   bool finite = true;
   bool nonnegative = true;
};

Errorstats validate_output(
    const std::vector<float> &actual,
    const std::vector<float> &reference,
    int rows)
{
   Errorstats stats;

   for (int r = 0; r < rows; ++r)
   {
      const size_t base = static_cast<size_t>(r) * N;
      double row_sum = 0.0;

      for (int j = 0; j < N; ++j)
      {
         const float a = actual[base + j];
         const float b = reference[base + j];

         if (!std::isfinite(a))
            stats.finite = false;

         if (a < 0.0f)
            stats.nonnegative = false;

         float abs_error = std::fabs(a - b);

         float rel_error = abs_error /
                           std::max(std::fabs(b), 1e-8f);

         stats.max_abs_error = std::max(
             stats.max_abs_error, abs_error);

         stats.max_rel_error = std::max(
             stats.max_rel_error, rel_error);

         row_sum += a;
      }

      stats.max_row_sum_error = std::max(
          stats.max_row_sum_error,
          static_cast<float>(std::fabs(row_sum - 1.0)));
   }

   return stats;
}

float benchmark_gpu_ms(
    const float *d_input,
    float *d_output,
    int rows,
    int warmup = 20,
    int iterations = 100)
{
   for (int i = 0; i < warmup; ++i)
      launch_softmax(d_input, d_output, rows);

   CUDA_CHECK(cudaDeviceSynchronize());

   cudaEvent_t start, stop;

   CUDA_CHECK(cudaEventCreate(&start));
   CUDA_CHECK(cudaEventCreate(&stop));

   CUDA_CHECK(cudaEventRecord(start));

   for (int i = 0; i < iterations; ++i)
      launch_softmax(d_input, d_output, rows);

   CUDA_CHECK(cudaEventRecord(stop));
   CUDA_CHECK(cudaEventSynchronize(stop));

   float elapsed_ms = 0.0f;

   CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));

   CUDA_CHECK(cudaEventDestroy(start));
   CUDA_CHECK(cudaEventDestroy(stop));

   return elapsed_ms / iterations;
}

int main(int argc, char **argv)
{
   try
   {
      int rows = 128;
      unsigned int seed = 12345;

      if (argc >= 2)
         rows = std::stoi(argv[1]);

      if (argc >= 3)
         seed = static_cast<unsigned int>(std::stoul(argv[2]));

      if (rows <= 0)
         throw std::invalid_argument("rows must be positive");

      int device = 0;

      CUDA_CHECK(cudaSetDevice(device));

      cudaDeviceProp prop{};

      CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

      if (THREADS > prop.maxThreadsPerBlock)
         throw std::runtime_error("THREADS exceeds device block limit");

      const size_t count = static_cast<size_t>(rows) * N;
      const size_t bytes = count * sizeof(float);

      std::vector<float> h_input(count);
      std::vector<float> h_output(count);
      std::vector<float> h_reference(count);

      generate_random_input(h_input, seed);

      float *d_input = nullptr;
      float *d_output = nullptr;

      CUDA_CHECK(cudaMalloc(&d_input, bytes));
      CUDA_CHECK(cudaMalloc(&d_output, bytes));

      CUDA_CHECK(cudaMemcpy(
          d_input, h_input.data(), bytes, cudaMemcpyHostToDevice));

      auto cpu_start = std::chrono::steady_clock::now();

      cpu_softmax(h_input, h_reference, rows);

      auto cpu_end = std::chrono::steady_clock::now();

      double cpu_ms =
          std::chrono::duration<double, std::milli>(
              cpu_end - cpu_start)
              .count();

      launch_softmax(d_input, d_output, rows);

      CUDA_CHECK(cudaDeviceSynchronize());

      CUDA_CHECK(cudaMemcpy(
          h_output.data(), d_output, bytes, cudaMemcpyDeviceToHost));

      const Errorstats stats = validate_output(
          h_output, h_reference, rows);

      constexpr float ATOL = 1e-6f;
      constexpr float RTOL = 1e-5f;
      constexpr float ROW_TOL = 1e-5f;

      bool correct = stats.finite && stats.nonnegative &&
                     stats.max_row_sum_error <= ROW_TOL;

      for (size_t i = 0; i < count && correct; ++i)
      {
         float error = std::fabs(h_output[i] - h_reference[i]);
         float limit = ATOL + RTOL * std::fabs(h_reference[i]);

         if (error > limit)
            correct = false;
      }

      const float latency_ms = benchmark_gpu_ms(
          d_input, d_output, rows);

      const double traffic_bytes = 2.0 * static_cast<double>(bytes);

      const double bandwidth_gbs =
          traffic_bytes / (latency_ms * 1.0e6);

      const double elements_per_second =
          static_cast<double>(count) / (latency_ms * 1.0e-3);

      std::cout << std::scientific << std::setprecision(6);

      std::cout << "\n------------------------\n";
      std::cout << "CUDA Softmax\n";
      std::cout << "------------------------\n";

      std::cout << "GPU: " << prop.name << "\n";
      std::cout << "Rows: " << rows << "\n";
      std::cout << "Row Length: " << N << "\n";
      std::cout << "Data Type: FP32\n";
      std::cout << "Threads / Block: " << THREADS << "\n";
      std::cout << "Seed: " << seed << "\n";

      std::cout << "\nCorrectness\n";

      std::cout << "All finite: "
                << (stats.finite ? "YES" : "NO") << "\n";

      std::cout << "Non-negative: "
                << (stats.nonnegative ? "YES" : "NO") << "\n";

      std::cout << "Max abs error: "
                << stats.max_abs_error << "\n";

      std::cout << "Max rel error: "
                << stats.max_rel_error << "\n";

      std::cout << "Max row sum error: "
                << stats.max_row_sum_error << "\n";

      std::cout << "Result: "
                << (correct ? "PASS" : "FAIL") << "\n";

      std::cout << "\nPerformance\n";

      std::cout << "CPU Reference: "
                << cpu_ms << " ms\n";

      std::cout << "Kernel Latency: "
                << latency_ms << " ms\n";

      std::cout << "Logical BW: "
                << bandwidth_gbs << " GB/s\n";

      std::cout << "Elements/sec: "
                << elements_per_second << "\n";

      std::cout << "Warmup Iterations: 20\n";
      std::cout << "Benchmark Iterations: 100\n";

      CUDA_CHECK(cudaFree(d_input));
      CUDA_CHECK(cudaFree(d_output));

      return correct ? EXIT_SUCCESS : EXIT_FAILURE;
   }
   catch (const std::exception &e)
   {
      std::cerr << "Error: " << e.what() << "\n";
      return EXIT_FAILURE;
   }
}