cmake_minimum_required(VERSION 3.18)

# 1. Force nvcc to use GCC 13 (matches your success with test.cu)
set(CMAKE_CUDA_HOST_COMPILER /usr/bin/gcc-13)

# 2. Target your GTX 1050 (Pascal architecture)
set(CMAKE_CUDA_ARCHITECTURES 61)

project(beta_cell_sim LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

# Find VTK
find_package(VTK REQUIRED COMPONENTS 
    CommonCore 
    CommonDataModel 
    FiltersCore 
    FiltersSources 
    InteractionStyle 
    RenderingContextOpenGL2 
    RenderingCore 
    RenderingFreeType 
    RenderingGL2PSOpenGL2 
    RenderingOpenGL2
    IOImage
)

# --- SOURCES (Updated to match your ls output) ---
set(SOURCES 
    main.cpp              # Your C++ entry point
    IsletVisualizer.cpp   # VTK Visualization logic
    ChaNomaCell.cpp       # Cell physics (CPU side)
    GapJunction.cpp       # Network logic
    CudaIntegration.cu    # CUDA Wrapper/Launcher
    CudaModels.cu         # Actual CUDA Kernels
)

add_executable(beta_cell_sim ${SOURCES})

# Include directories
target_include_directories(beta_cell_sim PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# Link libraries
# Linking VTK, Math (m), and CUDA Runtime (cudart)
target_link_libraries(beta_cell_sim PRIVATE ${VTK_LIBRARIES} m cudart)

# VTK Initialization
vtk_module_autoinit(
  TARGETS beta_cell_sim
  MODULES ${VTK_LIBRARIES}
)