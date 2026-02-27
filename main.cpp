#include <iostream>
#include <vector>
#include <fstream>
#include <iomanip>
#include <cuda_runtime.h>
#include <cmath>

#include "CudaIntegration.hpp"
#include "IsletVisualizer.hpp"

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
            exit(EXIT_FAILURE); \
        } \
    } while (0)

int main() {
    std::cout << "Starting 3D Beta-Cell Islet Simulation (CUDA + VTK)..." << std::endl;

    // Simulation parameters
    double dt = 0.01; 
    double T_end = 20.0; // Run for 20ms to see initial dynamics
    const int NUM_CELLS = 1000; // Professional scale
    const double ISLET_RADIUS = 100.0; // microns
    const double CELL_RADIUS = 5.0; // microns

    // Initialize Visualizer and Geometry
    IsletVisualizer visualizer;
    visualizer.generateIsletGeometry(NUM_CELLS, ISLET_RADIUS, CELL_RADIUS);
    visualizer.setupVTKPipeline();

    // Host data
    std::vector<ChaNomaCell> h_cells(NUM_CELLS);
    std::vector<GapJunction> h_gjs;
    std::vector<double> h_external_glucose(NUM_CELLS, 8.0);
    std::vector<double> h_I_gap_in(NUM_CELLS, 0.0);
    std::vector<CellConnection> h_connections;

    // Use the 3D positions from the visualizer for connections
    const auto& cell_data = visualizer.getCellData();
    for (int i = 0; i < NUM_CELLS; ++i) {
        for (int j = i + 1; j < NUM_CELLS; ++j) {
            double dx = cell_data[i].x - cell_data[j].x;
            double dy = cell_data[i].y - cell_data[j].y;
            double dz = cell_data[i].z - cell_data[j].z;
            double dist = std::sqrt(dx*dx + dy*dy + dz*dz);
            
            // Connect if cells are within a certain distance (simulating gap junctions)
            if (dist < CELL_RADIUS * 2.5) {
                h_gjs.push_back(GapJunction());
                h_connections.push_back({i, j, (int)h_gjs.size() - 1});
            }
        }
    }
    const int ACTUAL_NUM_GJS = h_gjs.size();
    std::cout << "Generated " << ACTUAL_NUM_GJS << " gap junction connections." << std::endl;

    // CUDA setup and memory allocation
    std::vector<CudaChaNomaParameters> h_cuda_cell_params(NUM_CELLS);
    for (int i = 0; i < NUM_CELLS; ++i) h_cuda_cell_params[i] = toCudaParams(h_cells[i].params);
    
    std::vector<CudaGapJunctionParameters> h_cuda_gj_params(ACTUAL_NUM_GJS);
    for (int i = 0; i < ACTUAL_NUM_GJS; ++i) h_cuda_gj_params[i] = toCudaParams(h_gjs[i].params);

    CudaChaNomaCellState *d_cell_states, *d_cell_k_states, *d_cell_derivs;
    CudaChaNomaParameters *d_cell_params;
    double *d_external_glucose, *d_I_gap_in, *d_Vj;
    CudaGapJunctionState *d_gj_states, *d_gj_k_states, *d_gj_derivs;
    CudaGapJunctionParameters *d_gj_params;
    CellConnection *d_connections;

    CUDA_CHECK(cudaMalloc((void**)&d_cell_states, NUM_CELLS * sizeof(CudaChaNomaCellState)));
    CUDA_CHECK(cudaMalloc((void**)&d_cell_k_states, NUM_CELLS * sizeof(CudaChaNomaCellState)));
    CUDA_CHECK(cudaMalloc((void**)&d_cell_derivs, NUM_CELLS * sizeof(CudaChaNomaCellState)));
    CUDA_CHECK(cudaMalloc((void**)&d_cell_params, NUM_CELLS * sizeof(CudaChaNomaParameters)));
    CUDA_CHECK(cudaMalloc((void**)&d_external_glucose, NUM_CELLS * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&d_I_gap_in, NUM_CELLS * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&d_gj_states, ACTUAL_NUM_GJS * sizeof(CudaGapJunctionState)));
    CUDA_CHECK(cudaMalloc((void**)&d_gj_k_states, ACTUAL_NUM_GJS * sizeof(CudaGapJunctionState)));
    CUDA_CHECK(cudaMalloc((void**)&d_gj_derivs, ACTUAL_NUM_GJS * sizeof(CudaGapJunctionState)));
    CUDA_CHECK(cudaMalloc((void**)&d_gj_params, ACTUAL_NUM_GJS * sizeof(CudaGapJunctionParameters)));
    CUDA_CHECK(cudaMalloc((void**)&d_Vj, ACTUAL_NUM_GJS * sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&d_connections, ACTUAL_NUM_GJS * sizeof(CellConnection)));

    // Copy initial data to device
    std::vector<CudaChaNomaCellState> h_cuda_cell_states(NUM_CELLS);
    for (int i = 0; i < NUM_CELLS; ++i) {
        h_cuda_cell_states[i].Vm = -60.0;
        h_cuda_cell_states[i].Ca = 0.1;
        h_cuda_cell_states[i].nKv = 0.1;
        h_cuda_cell_states[i].mCaV = 0.1;
        h_cuda_cell_states[i].hCaV = 0.1;
    }
    CUDA_CHECK(cudaMemcpy(d_cell_states, h_cuda_cell_states.data(), NUM_CELLS * sizeof(CudaChaNomaCellState), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cell_params, h_cuda_cell_params.data(), NUM_CELLS * sizeof(CudaChaNomaParameters), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_external_glucose, h_external_glucose.data(), NUM_CELLS * sizeof(double), cudaMemcpyHostToDevice));
    
    std::vector<CudaGapJunctionState> h_cuda_gj_states(ACTUAL_NUM_GJS);
    for (int i = 0; i < ACTUAL_NUM_GJS; ++i) h_cuda_gj_states[i].g_state = 0.5;
    CUDA_CHECK(cudaMemcpy(d_gj_states, h_cuda_gj_states.data(), ACTUAL_NUM_GJS * sizeof(CudaGapJunctionState), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gj_params, h_cuda_gj_params.data(), ACTUAL_NUM_GJS * sizeof(CudaGapJunctionParameters), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_connections, h_connections.data(), ACTUAL_NUM_GJS * sizeof(CellConnection), cudaMemcpyHostToDevice));

    int blockSize = 256;
    int numBlocksCells = (NUM_CELLS + blockSize - 1) / blockSize;
    int numBlocksGJs = (ACTUAL_NUM_GJS + blockSize - 1) / blockSize;

    // Simulation loop
    int frame_count = 0;
    for (double t = 0.0; t <= T_end; t += dt) {
        // Update Visualization every 1ms
        if (frame_count % 100 == 0) {
            CUDA_CHECK(cudaMemcpy(h_cuda_cell_states.data(), d_cell_states, NUM_CELLS * sizeof(CudaChaNomaCellState), cudaMemcpyDeviceToHost));
            std::vector<double> vm_vals(NUM_CELLS);
            for(int i=0; i<NUM_CELLS; ++i) vm_vals[i] = h_cuda_cell_states[i].Vm;
            
            visualizer.updateCellStates(vm_vals, std::vector<double>(NUM_CELLS, 0.0));
            visualizer.render();
            
            std::string filename = "islet_frame_" + std::to_string(frame_count/100) + ".png";
            visualizer.saveScreenshot(filename);
            std::cout << "Saved " << filename << " at t = " << t << " ms" << std::endl;
        }

        hostCalculateVj(d_cell_states, d_connections, d_Vj, ACTUAL_NUM_GJS, numBlocksGJs, blockSize);
        hostCalculateIGapIn(d_cell_states, d_gj_states, d_connections, d_I_gap_in, NUM_CELLS, ACTUAL_NUM_GJS, numBlocksCells, blockSize);
        rk4StepCells(d_cell_states, d_cell_k_states, d_cell_derivs, d_cell_params, d_external_glucose, d_I_gap_in, dt, NUM_CELLS, numBlocksCells, blockSize);
        rk4StepGJs(d_gj_states, d_gj_k_states, d_gj_derivs, d_gj_params, d_Vj, dt, ACTUAL_NUM_GJS, numBlocksGJs, blockSize);

        frame_count++;
    }

    std::cout << "Simulation and 3D Rendering complete." << std::endl;

    // Free memory
    cudaFree(d_cell_states); cudaFree(d_cell_params); cudaFree(d_external_glucose);
    cudaFree(d_I_gap_in); cudaFree(d_gj_states); cudaFree(d_gj_params);
    cudaFree(d_Vj); cudaFree(d_connections);

    return 0;
}
