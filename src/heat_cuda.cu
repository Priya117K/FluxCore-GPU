
#include <iostream>
#include <fstream>
#include <cuda_runtime.h>
#include <cmath>
#include <algorithm>

#define N 512
#define STEPS 1000
#define BLOCK_SIZE 16

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " \
                  << cudaGetErrorString(err) \
                  << " at line " << __LINE__ << std::endl; \
        return 1; \
    } \
} while (0)

// CUDA heat diffusion kernel
__global__ void heatKernelNaive(
    const float* __restrict__ in_grid,
    float* __restrict__ out_grid,
    int n
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row > 0 && row < n - 1 &&
        col > 0 && col < n - 1) {

        float current = in_grid[row * n + col];
        float north = in_grid[(row - 1) * n + col];
        float south = in_grid[(row + 1) * n + col];
        float east = in_grid[row * n + col + 1];
        float west = in_grid[row * n + col - 1];

        out_grid[row * n + col] =
            current + 0.25f *
            (north + south + east + west - 4.0f * current);

    } else if (row < n && col < n) {
        out_grid[row * n + col] = in_grid[row * n + col];
    }
}

float findMaxTemperature(const float* grid, int n) {
    float max_temp = 0.0f;

    for (int i = 0; i < n * n; i++) {
        if (grid[i] > max_temp) {
            max_temp = grid[i];
        }
    }

    return max_temp;
}

int main() {

    size_t size = N * N * sizeof(float);

    float* h_grid = new float[N * N];

    for (int i = 0; i < N * N; i++) {
        h_grid[i] = 0.0f;
    }

    h_grid[(N / 2) * N + (N / 2)] = 1000.0f;

    float *d_in, *d_out;

    CUDA_CHECK(cudaMalloc(&d_in, size));
    CUDA_CHECK(cudaMalloc(&d_out, size));

    CUDA_CHECK(cudaMemcpy(
        d_in, h_grid, size, cudaMemcpyHostToDevice
    ));

    dim3 threadsPerBlock(BLOCK_SIZE, BLOCK_SIZE);

    dim3 numBlocks(
        (N + BLOCK_SIZE - 1) / BLOCK_SIZE,
        (N + BLOCK_SIZE - 1) / BLOCK_SIZE
    );

    std::cout << "Running " << STEPS
              << " simulation steps on CUDA...\n";

    // CUDA event-based timing
    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    for (int step = 0; step < STEPS; ++step) {

        heatKernelNaive<<<numBlocks, threadsPerBlock>>>(
            d_in, d_out, N
        );

        CUDA_CHECK(cudaGetLastError());

        float* temp = d_in;
        d_in = d_out;
        d_out = temp;
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &elapsed, start, stop
    ));

    // Copy final result to CPU
    CUDA_CHECK(cudaMemcpy(
        h_grid, d_in, size, cudaMemcpyDeviceToHost
    ));

    
    // Save final GPU grid for numerical comparison
    std::ofstream output("gpu_output.bin", std::ios::binary);
    output.write(reinterpret_cast<const char*>(h_grid),
                 N * N * sizeof(float));
    output.close();

    if (!output) {
        std::cerr << "Failed to save GPU grid!\\n";
        return 1;
    }

    std::cout << "GPU grid saved successfully.\\n";

float peak_temp = findMaxTemperature(h_grid, N);

    std::cout << "----------------------------------------\n";
    std::cout << "CUDA Execution Time: "
              << elapsed << " ms\n";

    std::cout << "Peak Grid Temperature after "
              << STEPS << " steps: "
              << peak_temp << " C\n";

    std::cout << "----------------------------------------\n";

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    delete[] h_grid;

    cudaFree(d_in);
    cudaFree(d_out);

    
    // Save final GPU grid for numerical comparison
    std::cout << "GPU grid saved successfully.\\n";

    return 0;
}


