#ifndef CUDA_INTEGRATION_HPP
#define CUDA_INTEGRATION_HPP

#include "CudaModels.cuh"
#include "ChaNomaCell.hpp"
#include "GapJunction.hpp"

// Forward declarations for toCudaParams functions
CudaChaNomaParameters toCudaParams(const ChaNomaParameters& host_params);
CudaGapJunctionParameters toCudaParams(const GapJunctionParameters& host_params);

// Helper function to perform one RK4 step for cell states on GPU
void rk4StepCells(
    CudaChaNomaCellState* d_current_states, // Current states on device
    CudaChaNomaCellState* d_k_states,       // Temporary buffer for k1, k2, k3, k4 states
    CudaChaNomaCellState* d_derivs,         // Temporary buffer for derivatives
    const CudaChaNomaParameters* d_params,
    const double* d_external_glucose,
    const double* d_I_gap_in,
    double dt,
    int num_cells,
    int numBlocksCells, int blockSize
);

// Helper function to perform one RK4 step for gap junction states on GPU
void rk4StepGJs(
    CudaGapJunctionState* d_current_gj_states, // Current states on device
    CudaGapJunctionState* d_k_gj_states,       // Temporary buffer for k1, k2, k3, k4 states
    CudaGapJunctionState* d_gj_derivs,         // Temporary buffer for derivatives
    const CudaGapJunctionParameters* d_gj_params,
    const double* d_Vj,
    double dt,
    int num_gjs,
    int numBlocksGJs, int blockSize
);

// CUDA kernel for calculating Vj (voltage difference across gap junctions)
__global__ void calculateVjKernel(
    const CudaChaNomaCellState* d_cell_states,
    const CellConnection* d_connections,
    double* d_Vj,
    int num_gjs
);

// Host-side wrapper for calculating Vj (voltage difference across gap junctions)
void hostCalculateVj(
    const CudaChaNomaCellState* d_cell_states,
    const CellConnection* d_connections,
    double* d_Vj,
    int num_gjs,
    int numBlocksGJs, int blockSize
);

// CUDA kernel for calculating I_gap_in (gap junction current into cells)
__global__ void calculateIGapInKernel(
    const CudaChaNomaCellState* d_cell_states,
    const CudaGapJunctionState* d_gj_states,
    const CellConnection* d_connections,
    double* d_I_gap_in,
    int num_cells,
    int num_gjs
);

// Host-side wrapper for calculating I_gap_in (gap junction current into cells)
void hostCalculateIGapIn(
    const CudaChaNomaCellState* d_cell_states,
    const CudaGapJunctionState* d_gj_states,
    const CellConnection* d_connections,
    double* d_I_gap_in,
    int num_cells,
    int num_gjs,
    int numBlocksCells, int blockSize
);

#endif // CUDA_INTEGRATION_HPP
