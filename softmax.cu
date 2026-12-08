#include <cuda_runtime.h>
#include <math_constants.h>
#include <thread>
#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <limits>
#include <cstdlib>

#define CUDA_CHECK(call)                                        \
   do                                                           \
   {                                                            \
      cudaError_t err = call;                                   \
      if (err != cudaSuccess)                                   \
      {                                                         \
         std::cerr << "CUDA Error: " << cudaGetErrorString(err) \
                   << " at line " << __LINE__ << std::endl;     \
         std::exit(EXIT_FAILURE);                               \
      }                                                         \
   } while (0)

__global__ void softmax_kernel(
    const float *__restrict__ input,
    float *__restrict__ output,
    int N)
{
   int row = blockIdx.x;
   int tid = threadIdx.x;

   const float *x = input + (size_t)row * N;
   float *y = output + (size_t)row * N;

   extern __shared__ float shared[];

   float local_max = -CUDART_INF_F;

   for (int i = tid; i < N; i += blockDim.x)
      local_max = fmaxf(local_max, x[i]);

   shared[tid] = local_max;
   __syncthreads();

   for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
   {
      if (tid < stride)
         shared[tid] = fmaxf(shared[tid], shared[tid + stride]);

      __syncthreads();
   }

   float row_max = shared[0];

   float local_sum = 0.0f;

   for (int i = tid; i < N; i += blockDim.x)
      local_sum += expf(x[i] - row_max);

   shared[tid] = local_sum;
   __syncthreads();

   for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
   {
      if (tid < stride)
         shared[tid] += shared[tid + stride];

      __syncthreads();
   }

   float denominator = shared[0];

   for (int i = tid; i < N; i += blockDim.x)
      y[i] = expf(x[i] - row_max) / denominator;
}

void launch_softmax(
    const float *input,
    float *output,
    int B,
    int N)
{
   constexpr int THREADS = 256;

   softmax_kernel<<<B, THREADS, THREADS * sizeof(float)>>>(
       input, output, N);
}


void softmaxCPU(
    const std::vector<float> &input,
    std::vector<float> &output,
    int B,
    int N)
{
    // Detect available logical CPU processors.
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
        static_cast<unsigned int>(B));

    std::cout << "CPU Threads: "
              << num_threads << '\n';

    std::vector<std::thread> workers;
    workers.reserve(num_threads);

    auto worker = [&](int start_row, int end_row)
    {
        for (int row = start_row; row < end_row; row++)
        {
            const size_t offset =
                static_cast<size_t>(row) * N;

            // Find maximum value for numerical stability.
            float maxValue =
                -std::numeric_limits<float>::infinity();

            for (int i = 0; i < N; i++)
            {
                maxValue = std::max(
                    maxValue,
                    input[offset + i]);
            }

            // Calculate exponential sum.
            double sum = 0.0;

            for (int i = 0; i < N; i++)
            {
                sum += std::exp(
                    static_cast<double>(
                        input[offset + i] - maxValue));
            }

            // Normalize.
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

    // Distribute rows evenly among workers.
    const int base_rows =
        B / static_cast<int>(num_threads);

    const int remainder =
        B % static_cast<int>(num_threads);

    int start_row = 0;

    for (unsigned int t = 0; t < num_threads; t++)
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

    // Wait for all workers.
    for (auto &thread : workers)
    {
        thread.join();
    }
}


int main()
{
   const int B = 128;
   const int N = 16384;

   constexpr int THREADS = 256;

   const int WARMUP_ITERATIONS = 10;
   const int BENCHMARK_ITERATIONS = 1000;

   const unsigned int SEED = 12345;

   size_t totalElements = (size_t)B * N;
   size_t bytes = totalElements * sizeof(float);

   std::mt19937 rng(SEED);
   std::uniform_real_distribution<float> dist(-5.0f, 5.0f);

   std::vector<float> h_input(totalElements);
   std::vector<float> h_output(totalElements);
   std::vector<float> h_reference(totalElements);

   for (auto &value : h_input)
      value = dist(rng);

   int deviceId = 0;
   cudaDeviceProp prop;

   CUDA_CHECK(cudaGetDevice(&deviceId));
   CUDA_CHECK(cudaGetDeviceProperties(&prop, deviceId));

   float *d_input = nullptr;
   float *d_output = nullptr;

   CUDA_CHECK(cudaMalloc(&d_input, bytes));
   CUDA_CHECK(cudaMalloc(&d_output, bytes));

   CUDA_CHECK(cudaMemcpy(
       d_input,
       h_input.data(),
       bytes,
       cudaMemcpyHostToDevice));

   auto cpuStart = std::chrono::steady_clock::now();

   softmaxCPU(h_input, h_reference, B, N);

   auto cpuEnd = std::chrono::steady_clock::now();

   double cpuTime =
       std::chrono::duration<double, std::milli>(
           cpuEnd - cpuStart)
           .count();

   for (int i = 0; i < WARMUP_ITERATIONS; i++)
      launch_softmax(d_input, d_output, B, N);

   CUDA_CHECK(cudaGetLastError());
   CUDA_CHECK(cudaDeviceSynchronize());

   cudaEvent_t start, stop;

   CUDA_CHECK(cudaEventCreate(&start));
   CUDA_CHECK(cudaEventCreate(&stop));

   CUDA_CHECK(cudaEventRecord(start));

   for (int i = 0; i < BENCHMARK_ITERATIONS; i++)
      launch_softmax(d_input, d_output, B, N);

   CUDA_CHECK(cudaGetLastError());

   CUDA_CHECK(cudaEventRecord(stop));
   CUDA_CHECK(cudaEventSynchronize(stop));

   float totalElapsed = 0.0f;

   CUDA_CHECK(cudaEventElapsedTime(
       &totalElapsed, start, stop));

   float ms = totalElapsed / BENCHMARK_ITERATIONS;

   CUDA_CHECK(cudaMemcpy(
       h_output.data(),
       d_output,
       bytes,
       cudaMemcpyDeviceToHost));

   float maxAbsError = 0.0f;
   float maxRelError = 0.0f;

   bool allFinite = true;

   for (size_t i = 0; i < totalElements; i++)
   {
      float gpu = h_output[i];
      float cpu = h_reference[i];

      if (!std::isfinite(gpu) || !std::isfinite(cpu))
         allFinite = false;

      float absError = std::abs(gpu - cpu);

      float relError = absError /
                       std::max(std::abs(cpu), 1e-8f);

      maxAbsError = std::max(maxAbsError, absError);
      maxRelError = std::max(maxRelError, relError);
   }

   const float ABS_TOL = 1e-5f;
   const float REL_TOL = 1e-4f;

   bool passed = allFinite &&
                 (maxAbsError <= ABS_TOL ||
                  maxRelError <= REL_TOL);

   double seconds = ms / 1000.0;

   double logicalBytes =
       static_cast<double>(totalElements) *
       sizeof(float) * 4.0;

   double bandwidth =
       logicalBytes / seconds / 1e9;

   double elementsPerSecond =
       totalElements / seconds;

   double speedup =
       ms > 0.0f ? cpuTime / ms : 0.0;

   std::cout << std::scientific << std::setprecision(6);

   std::cout << "\n------------------------\n";
   std::cout << "CUDA Softmax\n";
   std::cout << "------------------------\n";

   std::cout << "GPU: " << prop.name << std::endl;
   std::cout << "Rows: " << B << std::endl;
   std::cout << "Row Length: " << N << std::endl;
   std::cout << "Data Type: FP32" << std::endl;
   std::cout << "Threads / Block: " << THREADS << std::endl;
   std::cout << "Epsilon: N/A" << std::endl;
   std::cout << "Seed: " << SEED << std::endl;

   std::cout << "\nCorrectness\n";

   std::cout << "All finite: "
             << (allFinite ? "YES" : "NO") << std::endl;

   std::cout << "Max abs error: "
             << maxAbsError << std::endl;

   std::cout << "Max rel error: "
             << maxRelError << std::endl;

   std::cout << "Result: "
             << (passed ? "PASS" : "FAIL") << std::endl;

   std::cout << "\nPerformance\n";

   std::cout << "CPU Reference Time: "
             << cpuTime << " ms" << std::endl;

   std::cout << "Kernel Latency: "
             << ms << " ms" << std::endl;

   std::cout << "Logical BW: "
             << bandwidth << " GB/s" << std::endl;

   std::cout << "Elements/sec: "
             << elementsPerSecond << std::endl;

   std::cout << "CPU/GPU Speedup: "
             << speedup << "x" << std::endl;

   std::cout << "Warmup Iterations: "
             << WARMUP_ITERATIONS << std::endl;

   std::cout << "Benchmark Iterations: "
             << BENCHMARK_ITERATIONS << std::endl;

   CUDA_CHECK(cudaEventDestroy(start));
   CUDA_CHECK(cudaEventDestroy(stop));

   CUDA_CHECK(cudaFree(d_input));
   CUDA_CHECK(cudaFree(d_output));

   return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}