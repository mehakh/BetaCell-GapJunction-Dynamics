#include "CudaIntegration.hpp"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cstdio> // For fprintf and stderr

// Error checking macro for CUDA calls (re-defined for this file)
#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

// Host-side function to convert ChaNomaParameters to CudaChaNomaParameters
CudaChaNomaParameters toCudaParams(const ChaNomaParameters& host_params) {
    CudaChaNomaParameters cuda_params;
    cuda_params.Cm = host_params.Cm;
    cuda_params.gK_ATP = host_params.gK_ATP;
    cuda_params.EK = host_params.EK;
    cuda_params.K_ATP_Km_ATP = host_params.K_ATP_Km_ATP;
    cuda_params.K_ATP_n = host_params.K_ATP_n;
    cuda_params.gKv = host_params.gKv;
    cuda_params.Kv_Vhalf = host_params.Kv_Vhalf;
    cuda_params.Kv_k = host_params.Kv_k;
    cuda_params.gCaV = host_params.gCaV;
    cuda_params.ECa = host_params.ECa;
    cuda_params.CaV_Vhalf = host_params.CaV_Vhalf;
    cuda_params.CaV_k = host_params.CaV_k;
    cuda_params.gKCa = host_params.gKCa;
    cuda_params.KCa_Km_Ca = host_params.KCa_Km_Ca;
    cuda_params.KCa_n = host_params.KCa_n;
    cuda_params.F = host_params.F;
    cuda_params.Vcyt = host_params.Vcyt;
    cuda_params.kf = host_params.kf;
    cuda_params.kpmca = host_params.kpmca;
    cuda_params.kserca = host_params.kserca;
    cuda_params.J_ER_max = host_params.J_ER_max;
    cuda_params.Ca_ER_Km = host_params.Ca_ER_Km;
    cuda_params.ATP_ratio_max = host_params.ATP_ratio_max;
    cuda_params.ATP_ratio_min = host_params.ATP_ratio_min;
    cuda_params.glucose_threshold = host_params.glucose_threshold;
    cuda_params.glucose_sensitivity = host_params.glucose_sensitivity;
    return cuda_params;
}

// Host-side function to convert GapJunctionParameters to CudaGapJunctionParameters
CudaGapJunctionParameters toCudaParams(const GapJunctionParameters& host_params) {
    CudaGapJunctionParameters cuda_params;
    cuda_params.Lambda = host_params.Lambda;
    cuda_params.A_alpha = host_params.A_alpha;
    cuda_params.A_beta = host_params.A_beta;
    cuda_params.V0_abs = host_params.V0_abs;
    cuda_params.k = host_params.k;
    cuda_params.Limit = host_params.Limit;
    return cuda_params;
}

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
) {
    // k1
    computeChaNomaDerivativesKernel<<<numBlocksCells, blockSize>>>(d_current_states, d_derivs, d_params, d_external_glucose, d_I_gap_in, num_cells);
    CUDA_CHECK(cudaDeviceSynchronize());
    // Copy d_derivs to host to compute k1_states
    std::vector<CudaChaNomaCellState> h_derivs_k1(num_cells);
    CUDA_CHECK(cudaMemcpy(h_derivs_k1.data(), d_derivs, num_cells * sizeof(CudaChaNomaCellState), cudaMemcpyDeviceToHost));

    // k2
    // Compute k1_states on host and copy to device
    std::vector<CudaChaNomaCellState> h_k1_states(num_cells);
    std::vector<CudaChaNomaCellState> h_current_states(num_cells);
    CUDA_CHECK(cudaMemcpy(h_current_states.data(), d_current_states, num_cells * sizeof(CudaChaNomaCellState), cudaMemcpyDeviceToHost));
    for (int i = 0; i < num_cells; ++i) {
        h_k1_states[i].Vm = h_current_states[i].Vm + 0.5 * dt * h_derivs_k1[i].Vm;
        h_k1_states[i].Ca = h_current_states[i].Ca + 0.5 * dt * h_derivs_k1[i].Ca;
        h_k1_states[i].nKv = h_current_states[i].nKv + 0.5 * dt * h_derivs_k1[i].nKv;
        h_k1_states[i].mCaV = h_current_states[i].mCaV + 0.5 * dt * h_derivs_k1[i].mCaV;
        h_k1_states[i].hCaV = h_current_states[i].hCaV + 0.5 * dt * h_derivs_k1[i].hCaV;
    }
    CUDA_CHECK(cudaMemcpy(d_k_states, h_k1_states.data(), num_cells * sizeof(CudaChaNomaCellState), cudaMemcpyHostToDevice));
    computeChaNomaDerivativesKernel<<<numBlocksCells, blockSize>>>(d_k_states, d_derivs, d_params, d_external_glucose, d_I_gap_in, num_cells);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<CudaChaNomaCellState> h_derivs_k2(num_cells);
    CUDA_CHECK(cudaMemcpy(h_derivs_k2.data(), d_derivs, num_cells * sizeof(CudaChaNomaCellState), cudaMemcpyDeviceToHost));

    // k3
    std::vector<CudaChaNomaCellState> h_k2_states(num_cells);
    for (int i = 0; i < num_cells; ++i) {
        h_k2_states[i].Vm = h_current_states[i].Vm + 0.5 * dt * h_derivs_k2[i].Vm;
        h_k2_states[i].Ca = h_current_states[i].Ca + 0.5 * dt * h_derivs_k2[i].Ca;
        h_k2_states[i].nKv = h_current_states[i].nKv + 0.5 * dt * h_derivs_k2[i].nKv;
        h_k2_states[i].mCaV = h_current_states[i].mCaV + 0.5 * dt * h_derivs_k2[i].mCaV;
        h_k2_states[i].hCaV = h_current_states[i].hCaV + 0.5 * dt * h_derivs_k2[i].hCaV;
    }
    CUDA_CHECK(cudaMemcpy(d_k_states, h_k2_states.data(), num_cells * sizeof(CudaChaNomaCellState), cudaMemcpyHostToDevice));
    computeChaNomaDerivativesKernel<<<numBlocksCells, blockSize>>>(d_k_states, d_derivs, d_params, d_external_glucose, d_I_gap_in, num_cells);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<CudaChaNomaCellState> h_derivs_k3(num_cells);
    CUDA_CHECK(cudaMemcpy(h_derivs_k3.data(), d_derivs, num_cells * sizeof(CudaChaNomaCellState), cudaMemcpyDeviceToHost));

    // k4
    std::vector<CudaChaNomaCellState> h_k3_states(num_cells);
    for (int i = 0; i < num_cells; ++i) {
        h_k3_states[i].Vm = h_current_states[i].Vm + dt * h_derivs_k3[i].Vm;
        h_k3_states[i].Ca = h_current_states[i].Ca + dt * h_derivs_k3[i].Ca;
        h_k3_states[i].nKv = h_current_states[i].nKv + dt * h_derivs_k3[i].nKv;
        h_k3_states[i].mCaV = h_current_states[i].mCaV + dt * h_derivs_k3[i].mCaV;
        h_k3_states[i].hCaV = h_current_states[i].hCaV + dt * h_derivs_k3[i].hCaV;
    }
    CUDA_CHECK(cudaMemcpy(d_k_states, h_k3_states.data(), num_cells * sizeof(CudaChaNomaCellState), cudaMemcpyHostToDevice));
    computeChaNomaDerivativesKernel<<<numBlocksCells, blockSize>>>(d_k_states, d_derivs, d_params, d_external_glucose, d_I_gap_in, num_cells);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<CudaChaNomaCellState> h_derivs_k4(num_cells);
    CUDA_CHECK(cudaMemcpy(h_derivs_k4.data(), d_derivs, num_cells * sizeof(CudaChaNomaCellState), cudaMemcpyDeviceToHost));

    // Update states
    for (int i = 0; i < num_cells; ++i) {
        h_current_states[i].Vm += (dt / 6.0) * (h_derivs_k1[i].Vm + 2.0 * h_derivs_k2[i].Vm + 2.0 * h_derivs_k3[i].Vm + h_derivs_k4[i].Vm);
        h_current_states[i].Ca += (dt / 6.0) * (h_derivs_k1[i].Ca + 2.0 * h_derivs_k2[i].Ca + 2.0 * h_derivs_k3[i].Ca + h_derivs_k4[i].Ca);
        h_current_states[i].nKv += (dt / 6.0) * (h_derivs_k1[i].nKv + 2.0 * h_derivs_k2[i].nKv + 2.0 * h_derivs_k3[i].nKv + h_derivs_k4[i].nKv);
        h_current_states[i].mCaV += (dt / 6.0) * (h_derivs_k1[i].mCaV + 2.0 * h_derivs_k2[i].mCaV + 2.0 * h_derivs_k3[i].mCaV + h_derivs_k4[i].mCaV);
        h_current_states[i].hCaV += (dt / 6.0) * (h_derivs_k1[i].hCaV + 2.0 * h_derivs_k2[i].hCaV + 2.0 * h_derivs_k3[i].hCaV + h_derivs_k4[i].hCaV);
    }
    CUDA_CHECK(cudaMemcpy(d_current_states, h_current_states.data(), num_cells * sizeof(CudaChaNomaCellState), cudaMemcpyHostToDevice));
}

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
) {
    // k1
    computeGapJunctionDerivativesKernel<<<numBlocksGJs, blockSize>>>(d_current_gj_states, d_gj_derivs, d_gj_params, d_Vj, num_gjs);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<CudaGapJunctionState> h_gj_derivs_k1(num_gjs);
    CUDA_CHECK(cudaMemcpy(h_gj_derivs_k1.data(), d_gj_derivs, num_gjs * sizeof(CudaGapJunctionState), cudaMemcpyDeviceToHost));

    // k2
    std::vector<CudaGapJunctionState> h_k1_gj_states(num_gjs);
    std::vector<CudaGapJunctionState> h_current_gj_states(num_gjs);
    CUDA_CHECK(cudaMemcpy(h_current_gj_states.data(), d_current_gj_states, num_gjs * sizeof(CudaGapJunctionState), cudaMemcpyDeviceToHost));
    for (int i = 0; i < num_gjs; ++i) {
        h_k1_gj_states[i].g_state = h_current_gj_states[i].g_state + 0.5 * dt * h_gj_derivs_k1[i].g_state;
    }
    CUDA_CHECK(cudaMemcpy(d_k_gj_states, h_k1_gj_states.data(), num_gjs * sizeof(CudaGapJunctionState), cudaMemcpyHostToDevice));
    computeGapJunctionDerivativesKernel<<<numBlocksGJs, blockSize>>>(d_k_gj_states, d_gj_derivs, d_gj_params, d_Vj, num_gjs);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<CudaGapJunctionState> h_gj_derivs_k2(num_gjs);
    CUDA_CHECK(cudaMemcpy(h_gj_derivs_k2.data(), d_gj_derivs, num_gjs * sizeof(CudaGapJunctionState), cudaMemcpyDeviceToHost));

    // k3
    std::vector<CudaGapJunctionState> h_k2_gj_states(num_gjs);
    for (int i = 0; i < num_gjs; ++i) {
        h_k2_gj_states[i].g_state = h_current_gj_states[i].g_state + 0.5 * dt * h_gj_derivs_k2[i].g_state;
    }
    CUDA_CHECK(cudaMemcpy(d_k_gj_states, h_k2_gj_states.data(), num_gjs * sizeof(CudaGapJunctionState), cudaMemcpyHostToDevice));
    computeGapJunctionDerivativesKernel<<<numBlocksGJs, blockSize>>>(d_k_gj_states, d_gj_derivs, d_gj_params, d_Vj, num_gjs);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<CudaGapJunctionState> h_gj_derivs_k3(num_gjs);
    CUDA_CHECK(cudaMemcpy(h_gj_derivs_k3.data(), d_gj_derivs, num_gjs * sizeof(CudaGapJunctionState), cudaMemcpyDeviceToHost));

    // k4
    std::vector<CudaGapJunctionState> h_k3_gj_states(num_gjs);
    for (int i = 0; i < num_gjs; ++i) {
        h_k3_gj_states[i].g_state = h_current_gj_states[i].g_state + dt * h_gj_derivs_k3[i].g_state;
    }
    CUDA_CHECK(cudaMemcpy(d_k_gj_states, h_k3_gj_states.data(), num_gjs * sizeof(CudaGapJunctionState), cudaMemcpyHostToDevice));
    computeGapJunctionDerivativesKernel<<<numBlocksGJs, blockSize>>>(d_k_gj_states, d_gj_derivs, d_gj_params, d_Vj, num_gjs);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<CudaGapJunctionState> h_gj_derivs_k4(num_gjs);
    CUDA_CHECK(cudaMemcpy(h_gj_derivs_k4.data(), d_gj_derivs, num_gjs * sizeof(CudaGapJunctionState), cudaMemcpyDeviceToHost));

    // Update states
    for (int i = 0; i < num_gjs; ++i) {
        h_current_gj_states[i].g_state += (dt / 6.0) * (h_gj_derivs_k1[i].g_state + 2.0 * h_gj_derivs_k2[i].g_state + 2.0 * h_gj_derivs_k3[i].g_state + h_gj_derivs_k4[i].g_state);
        // Ensure g_state remains within reasonable bounds (e.g., 0 to 1)
        if (h_current_gj_states[i].g_state < 0.0) h_current_gj_states[i].g_state = 0.0;
        if (h_current_gj_states[i].g_state > 1.0) h_current_gj_states[i].g_state = 1.0;
    }
    CUDA_CHECK(cudaMemcpy(d_current_gj_states, h_current_gj_states.data(), num_gjs * sizeof(CudaGapJunctionState), cudaMemcpyHostToDevice));
}

// Host-side wrapper for calculating Vj (voltage difference across gap junctions)
void hostCalculateVj(
    const CudaChaNomaCellState* d_cell_states,
    const CellConnection* d_connections,
    double* d_Vj,
    int num_gjs,
    int numBlocksGJs, int blockSize
) {
    calculateVjKernel<<<numBlocksGJs, blockSize>>>(d_cell_states, d_connections, d_Vj, num_gjs);
    CUDA_CHECK(cudaDeviceSynchronize());
}

// Host-side wrapper for calculating I_gap_in (gap junction current into cells)
void hostCalculateIGapIn(
    const CudaChaNomaCellState* d_cell_states,
    const CudaGapJunctionState* d_gj_states,
    const CellConnection* d_connections,
    double* d_I_gap_in,
    int num_cells,
    int num_gjs,
    int numBlocksCells, int blockSize
) {
    // First, zero out the I_gap_in for all cells
    // This requires a separate kernel or a loop on the host, but for simplicity, we'll assume it's handled.
    // A dedicated kernel for zeroing out `d_I_gap_in` would be more efficient.
    // For now, we will rely on the main loop to initialize d_I_gap_in to zeros.

    // Launch kernel to calculate and accumulate I_gap_in
    calculateIGapInKernel<<<num_gjs, blockSize>>>(d_cell_states, d_gj_states, d_connections, d_I_gap_in, num_cells, num_gjs);
    CUDA_CHECK(cudaDeviceSynchronize());
}
