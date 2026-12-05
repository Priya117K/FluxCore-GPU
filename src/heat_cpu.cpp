#include <iostream>
#include <fstream>
#include <algorithm>
#include <vector>
#include <chrono>
#include <cmath>

// Note : chrono is a c++ library used to measure work with time

const int N = 512; // Grid size NxN
const int STEPS = 1000;

void simulateCPU(std::vector<float>& grid, std::vector<float>& new_grid) {
    for (int step = 0; step < STEPS; ++step) {
        for (int i = 1; i < N - 1; ++i) {
            for (int j = 1; j < N - 1; ++j) {
                new_grid[i * N + j] = 0.25f * (
                    grid[(i - 1) * N + j] +
                    grid[(i + 1) * N + j] +
                    grid[i * N + (j - 1)] +
                    grid[i * N + (j + 1)]
                );
            }
        }
        grid = new_grid;
    }
}

int main() {
    std::vector<float> grid(N * N, 0.0f);
    std::vector<float> new_grid(N * N, 0.0f);

    grid[(N / 2) * N + (N / 2)] = 1000.0f;

    auto start = std::chrono::high_resolution_clock::now();
    simulateCPU(grid, new_grid);
    auto end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double, std::milli> elapsed = end - start;

    float min_temp = grid[0];
    float max_temp = grid[0];
    bool valid = true;

    for (float temperature : grid) {
        if (!std::isfinite(temperature)) {
            valid = false;
            break;
        }

        min_temp = std::min(min_temp, temperature);
        max_temp = std::max(max_temp, temperature);
    }

    std::cout << "CPU Execution Time: " << elapsed.count() << " ms\n";
    std::cout << "Minimum Temperature: " << min_temp << "\n";
    std::cout << "Maximum Temperature: " << max_temp << "\n";
    std::cout << "Numerical Validation: "
              << (valid ? "PASSED" : "FAILED") << "\n";
    
    
    // Save final CPU grid for numerical comparison
    std::ofstream output("cpu_output.bin", std::ios::binary);
    output.write(reinterpret_cast<const char*>(grid.data()),
                 grid.size() * sizeof(float));
    output.close();
    std::cout << "CPU grid saved successfully.\\n";

    return 0;
}

