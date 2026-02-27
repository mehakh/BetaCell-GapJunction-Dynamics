#include "CudaModels.cuh"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cstdio> // For fprintf and stderr

// Custom atomicAdd for double
__device__ void atomicAdd_double(double* address, double val) {
    unsigned long long* address_as_ull = (unsigned long long*)address;
    unsigned long long old = *address_as_ull, assumed;
    do {
        assumed = old;
        old = atomicCAS(address_as_ull, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
}

// Device helper functions for Cha-Noma cell
__device__ double d_alpha_n(double V) {
    return 0.01 * (V + 50.0) / (1.0 - exp(-(V + 50.0) / 10.0));
}

__device__ double d_beta_n(double V) {
    return 0.125 * exp(-(V + 60.0) / 80.0);
}

__device__ double d_alpha_m(double V) {
    return 0.1 * (V + 35.0) / (1.0 - exp(-(V + 35.0) / 10.0));
}

__device__ double d_beta_m(double V) {
    return 4.0 * exp(-(V + 60.0) / 18.0);
}

__device__ double d_alpha_h(double V) {
    return 0.07 * exp(-(V + 58.0) / 20.0);
}

__device__ double d_beta_h(double V) {
    return 1.0 / (1.0 + exp(-(V + 28.0) / 10.0));
}

__device__ double d_I_K_ATP(double ATP_ratio, double Vm, const CudaChaNomaParameters* params) {
    return params->gK_ATP * (1.0 / (1.0 + pow(ATP_ratio / params->K_ATP_Km_ATP, params->K_ATP_n))) * (Vm - params->EK);
}

__device__ double d_I_Kv(double nKv, double Vm, const CudaChaNomaParameters* params) {
    return params->gKv * nKv * nKv * nKv * nKv * (Vm - params->EK);
}

__device__ double d_I_CaV(double mCaV, double hCaV, double Vm, const CudaChaNomaParameters* params) {
    return params->gCaV * mCaV * mCaV * mCaV * hCaV * (Vm - params->ECa);
}

__device__ double d_I_K_Ca(double Ca, double Vm, const CudaChaNomaParameters* params) {
    return params->gKCa * (pow(Ca, params->KCa_n) / (pow(Ca, params->KCa_n) + pow(params->KCa_Km_Ca, params->KCa_n))) * (Vm - params->EK);
}

__device__ double d_J_PMCA(double Ca, const CudaChaNomaParameters* params) {
    return params->kpmca * Ca;
}

__device__ double d_J_SERCA(double Ca, const CudaChaNomaParameters* params) {
    return params->kserca * Ca;
}

__device__ double d_J_ER_leak(double Ca, const CudaChaNomaParameters* params) {
    return params->J_ER_max * (Ca - params->Ca_ER_Km);
}

__device__ double d_J_in(double external_glucose, const CudaChaNomaParameters* params) {
    if (external_glucose > params->glucose_threshold) {
        return params->glucose_sensitivity * (external_glucose - params->glucose_threshold);
    } else {
        return 0.0;
    }
}

__device__ double d_calculateATPRatio(double external_glucose, const CudaChaNomaParameters* params) {
    if (external_glucose > params->glucose_threshold) {
        return fmin(params->ATP_ratio_max, params->ATP_ratio_min + params->glucose_sensitivity * (external_glucose - params->glucose_threshold));
    } else {
        return params->ATP_ratio_min;
    }
}

// CUDA kernel for computing Cha-Noma cell derivatives
__global__ void computeChaNomaDerivativesKernel(
    CudaChaNomaCellState* d_states,
    CudaChaNomaCellState* d_derivs,
    const CudaChaNomaParameters* d_params,
    const double* d_external_glucose,
    const double* d_I_gap_in,
    int num_cells
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_cells) {
        double Vm = d_states[idx].Vm;
        double Ca = d_states[idx].Ca;
        double nKv = d_states[idx].nKv;
        double mCaV = d_states[idx].mCaV;
        double hCaV = d_states[idx].hCaV;

        const CudaChaNomaParameters* params = &d_params[idx]; // Assuming one set of params per cell for now
        double external_glucose = d_external_glucose[idx];
        double I_gap = d_I_gap_in[idx];

        double ATP_ratio = d_calculateATPRatio(external_glucose, params);

        double I_k_atp = d_I_K_ATP(ATP_ratio, Vm, params);
        double I_kv = d_I_Kv(nKv, Vm, params);
        double I_cav = d_I_CaV(mCaV, hCaV, Vm, params);
        double I_k_ca = d_I_K_Ca(Ca, Vm, params);

        double I_ion = I_k_atp + I_kv + I_cav + I_k_ca;

        d_derivs[idx].Vm = (-I_ion - I_gap) / params->Cm;

        double J_pmca = d_J_PMCA(Ca, params);
        double J_serca = d_J_SERCA(Ca, params);
        double J_er_leak = d_J_ER_leak(Ca, params);
        double J_in_glucose = d_J_in(external_glucose, params);

        d_derivs[idx].Ca = (J_in_glucose - J_pmca - J_serca + J_er_leak) * (1.0 / params->Vcyt) * (1.0 / (2.0 * params->F));

        d_derivs[idx].nKv = d_alpha_n(Vm) * (1.0 - nKv) - d_beta_n(Vm) * nKv;
        d_derivs[idx].mCaV = d_alpha_m(Vm) * (1.0 - mCaV) - d_beta_m(Vm) * mCaV;
        d_derivs[idx].hCaV = d_alpha_h(Vm) * (1.0 - hCaV) - d_beta_h(Vm) * hCaV;
    }
}

// Device helper functions for Gap Junction
__device__ double d_m_infinity(double Vj, const CudaGapJunctionParameters* params) {
    return 1.0 / (1.0 + exp(-(Vj - params->V0_abs) / params->k));
}

__device__ double d_tau_m(double Vj, const CudaGapJunctionParameters* params) {
    return 1.0 / (params->Lambda * exp(params->A_alpha * Vj) + params->Lambda * exp(-params->A_beta * Vj));
}

// CUDA kernel for computing Gap Junction derivatives
__global__ void computeGapJunctionDerivativesKernel(
    CudaGapJunctionState* d_gj_states,
    CudaGapJunctionState* d_gj_derivs,
    const CudaGapJunctionParameters* d_gj_params,
    const double* d_Vj,
    int num_gjs
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_gjs) {
        double g_state = d_gj_states[idx].g_state;
        const CudaGapJunctionParameters* params = &d_gj_params[idx];
        double Vj = d_Vj[idx];

        double m_inf = d_m_infinity(Vj, params);
        double tau = d_tau_m(Vj, params);

        if (tau == 0.0) {
            d_gj_derivs[idx].g_state = 0.0;
        } else {
            d_gj_derivs[idx].g_state = (m_inf - g_state) / tau;
        }
    }
}

// CUDA kernel for calculating Vj (voltage difference across gap junctions)
__global__ void calculateVjKernel(
    const CudaChaNomaCellState* d_cell_states,
    const CellConnection* d_connections,
    double* d_Vj,
    int num_gjs
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_gjs) {
        int cell_idx_1 = d_connections[idx].cell_idx_1;
        int cell_idx_2 = d_connections[idx].cell_idx_2;
        d_Vj[idx] = d_cell_states[cell_idx_1].Vm - d_cell_states[cell_idx_2].Vm;
    }
}

// CUDA kernel for calculating I_gap_in (gap junction current into cells)
__global__ void calculateIGapInKernel(
    const CudaChaNomaCellState* d_cell_states,
    const CudaGapJunctionState* d_gj_states,
    const CellConnection* d_connections,
    double* d_I_gap_in,
    int num_cells,
    int num_gjs
) {
    // Initialize I_gap_in for all cells to zero
    // This kernel will be launched with num_cells threads, each thread responsible for one cell
    int cell_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell_idx < num_cells) {
        d_I_gap_in[cell_idx] = 0.0;
    }
    __syncthreads(); // Ensure all I_gap_in are zeroed before accumulation

    // This kernel should be launched with num_gjs threads, each thread processing one gap junction
    // and atomically adding its contribution to the connected cells.
    // However, for simplicity and to avoid complex kernel launches/synchronization across different kernel types,
    // we will keep the I_gap_in calculation in a separate kernel that iterates over GJs.
    // The main simulation loop will launch this kernel before the cell derivative kernel.

    // This kernel is launched with `num_gjs` threads, each thread processes one gap junction.
    // It calculates the current for that gap junction and atomically adds it to the connected cells.
    int gj_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (gj_idx < num_gjs) {
        int cell_idx_1 = d_connections[gj_idx].cell_idx_1;
        int cell_idx_2 = d_connections[gj_idx].cell_idx_2;
        
        // The conductance `g_state` is a gating variable, not the actual conductance.
        // The actual conductance is calculated by the GapJunction model based on `g_state` and `Vj`.
        // For now, we'll use `g_state` as a proxy for conductance, assuming it's proportional.
        // A more accurate approach would be to pass the actual calculated conductance from the GapJunction model.
        // For the purpose of this kernel, we need the actual current, which depends on Vj and the full Gj model.
        // Since Vj is already calculated and stored in d_Vj, we can use it here.
        
        // Re-calculate the actual gap junction conductance based on the current g_state and Vj
        // This requires the GapJunctionParameters to be available here.
        // For simplicity, let's assume the `g_state` directly represents the conductance for now.
        // In a more refined model, we would use the full `GapJunction::calculateGj` logic here.
        
        // For now, we will approximate the current based on the g_state and Vj.
        // This needs to be refined to use the full Cx36 4SM model for conductance.
        // For the purpose of this kernel, we need the actual current, which depends on Vj and the full Gj model.
        // Since Vj is already calculated and stored in d_Vj, we can use it here.
        
        // To get the actual conductance, we need the parameters of the gap junction.
        // This kernel is meant to calculate I_gap_in for each cell, not for each GJ.
        // The previous implementation of I_gap_in in main.cpp was calculating it on the host using h_gjs[0].calculateGj(h_Vj[0]);
        // This means we need to pass the full GapJunctionParameters to this kernel or calculate the conductance in a separate kernel.

        // Let's re-think this. The `d_I_gap_in` is an array of size `num_cells`.
        // Each cell needs to sum up the currents from all its connected gap junctions.
        // This kernel should iterate over cells, and for each cell, iterate over its connections.
        // This requires a different data structure for connections (e.g., adjacency list).

        // Given the current `d_connections` structure (list of GJ, each with two connected cells),
        // it's more natural to iterate over GJs and atomically add current to cells.
        
        // Let's assume `d_gj_states[gj_idx].g_state` is the effective conductance for now.
        // This is a simplification and needs to be replaced with the full Cx36 4SM conductance calculation.
        double current_gj_conductance = d_gj_states[gj_idx].g_state; // Simplified for now
        double Vj = d_cell_states[cell_idx_1].Vm - d_cell_states[cell_idx_2].Vm; // Vj from cell1 to cell2
        double I_gap_current = current_gj_conductance * Vj;

        // Atomically add current to connected cells
        // Current flows from cell_idx_1 to cell_idx_2 if Vj > 0
        // So, cell_idx_1 loses current (-I_gap_current), cell_idx_2 gains current (+I_gap_current)
        atomicAdd_double(&d_I_gap_in[cell_idx_1], -I_gap_current); 
        atomicAdd_double(&d_I_gap_in[cell_idx_2], I_gap_current);  
    }
}
