(Notice: This's based on naive bayes mathematical equation, purely driven out of my curiosity towards physics):)
# Mathematical Model – FluxCore GPU

## 1. Problem Overview

FluxCore GPU simulates two-dimensional heat diffusion
using numerical methods.

The project compares:
- Sequential CPU implementation using C++.
- Parallel GPU implementation using NVIDIA CUDA.

## 2. Governing Heat Equation

The two-dimensional heat equation is:

∂T/∂t = α (∂²T/∂x² + ∂²T/∂y²)

Where:
- T represents temperature.
- α represents thermal diffusivity.
- t represents time.
- x and y represent spatial coordinates.

## 3. Finite Difference Method

The continuous equation is discretized into a finite grid.

Each cell's temperature is updated using its four neighboring cells.

T(i,j) next = T(i,j) current + r * (
    T(i-1,j) + T(i+1,j)
    + T(i,j-1) + T(i,j+1)
    - 4*T(i,j)
)

Where:

r = α * Δt / Δx²

Assuming equal spacing in both spatial directions.

## 4. Simulation Configuration

- Grid size: 512 × 512
- Iterations: 1000
- CPU: C++
- GPU: CUDA C++

## 5. Numerical Stability

For the explicit finite difference method with equal
spatial spacing, the stability condition is:

r ≤ 0.25

## 6. Performance Evaluation

The project compares CPU and GPU execution times.

Speedup = CPU Execution Time / GPU Execution Time

Additional metrics include throughput and numerical accuracy.

## 7. Project Objective

To explore GPU computing, CUDA programming,
parallel execution, memory management and performance optimization.
