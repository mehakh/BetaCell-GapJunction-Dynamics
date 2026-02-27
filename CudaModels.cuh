#ifndef CUDA_MODELS_CUH
#define CUDA_MODELS_CUH

// CUDA-compatible structure for Cha-Noma cell states
struct CudaChaNomaCellState {
    double Vm;   // Membrane potential
    double Ca;   // Cytosolic calcium
    double nKv;  // K_v activation gating variable
    double mCaV; // Ca_v activation gating variable
    double hCaV; // Ca_v inactivation gating variable
};
// CUDA-compatible structure for Cha-Noma cell parameters
struct CudaChaNomaParameters {
    double Cm;
    double gK_ATP; double EK; double K_ATP_Km_ATP; double K_ATP_n;
    double gKv; double Kv_Vhalf; double Kv_k;
    double gCaV; double ECa; double CaV_Vhalf; double CaV_k;
    double gKCa; double KCa_Km_Ca; double KCa_n;
    double F; double Vcyt; double kf; double kpmca; double kserca; double J_ER_max; double Ca_ER_Km;
    double ATP_ratio_max; double ATP_ratio_min; double glucose_threshold; double glucose_sensitivity;
};
// CUDA-compatible structure for Gap Junction states
struct CudaGapJunctionState {
    double g_state;
};

struct CellConnection {
    int cell_idx_1;
    int cell_idx_2;
    int gj_idx;
};

struct GridInfo {
    int dim_x;
    int dim_y;
    double cell_spacing;

};

// CUDA-compatible structure for Gap Junction parameters
struct CudaGapJunctionParameters {
    double Lambda;
    double A_alpha;
    double A_beta;
    double V0_abs;
    double k;
    double Limit;
};
// CUDA kernel for computing Cha-Noma cell derivatives
__global__ void computeChaNomaDerivativesKernel(
    CudaChaNomaCellState* d_states,
    CudaChaNomaCellState* d_derivs,
    const CudaChaNomaParameters* d_params,
    const double* d_external_glucose,
    const double* d_I_gap_in,
    int num_cells
);
// CUDA kernel for computing Gap Junction derivatives
__global__ void computeGapJunctionDerivativesKernel(
    CudaGapJunctionState* d_gj_states,
    CudaGapJunctionState* d_gj_derivs,
    const CudaGapJunctionParameters* d_gj_params,
    const double* d_Vj,
    int num_gjs
);

// CUDA kernel for calculating Vj (voltage difference across gap junctions)
__global__ void calculateVjKernel(
    const CudaChaNomaCellState* d_cell_states,
    const CellConnection* d_connections,
    double* d_Vj,
    int num_gjs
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

#endif // CUDA_MODELS_CUH
