#ifndef ISLET_VISUALIZER_HPP
#define ISLET_VISUALIZER_HPP

#include <vector>
#include <string>
#include <vtkSmartPointer.h>
#include <vtkPoints.h>
#include <vtkCellArray.h>
#include <vtkPolyData.h>
#include <vtkUnsignedCharArray.h>
#include <vtkActor.h>
#include <vtkRenderer.h>
#include <vtkRenderWindow.h>
#include <vtkRenderWindowInteractor.h>
#include <vtkSphereSource.h>
#include <vtkGlyph3D.h>
#include <vtkPolyDataMapper.h>
#include <vtkLookupTable.h>
#include <vtkPointData.h>

// Structure to hold cell data for visualization
struct CellVizData {
    double x, y, z; // 3D coordinates
    double Vm;      // Membrane potential for coloring
    int id;         // Unique cell ID
};

class IsletVisualizer {
public:
    IsletVisualizer();
    ~IsletVisualizer();

    // 1. Generate 3D Islet Geometry (stochastic packing within a sphere)
    void generateIsletGeometry(int num_cells, double islet_radius, double cell_radius);

    // 2. Update cell states from simulation data
    void updateCellStates(const std::vector<double>& vm_values, const std::vector<double>& ca_values);

    // 3. Setup the VTK rendering pipeline
    void setupVTKPipeline();

    // 4. Render the 3D scene
    void render();

    // 5. Save Screenshot
    void saveScreenshot(const std::string& filename);

private:
    std::vector<CellVizData> cell_data_;

    vtkSmartPointer<vtkPoints> points_;
    vtkSmartPointer<vtkUnsignedCharArray> colors_;
    vtkSmartPointer<vtkPolyData> polyData_;
    vtkSmartPointer<vtkGlyph3D> glyph3D_;
    vtkSmartPointer<vtkPolyDataMapper> mapper_;
    vtkSmartPointer<vtkActor> actor_;
    vtkSmartPointer<vtkRenderer> renderer_;
    vtkSmartPointer<vtkRenderWindow> renderWindow_;
    vtkSmartPointer<vtkRenderWindowInteractor> renderWindowInteractor_;
    vtkSmartPointer<vtkLookupTable> lookupTable_;
    vtkSmartPointer<vtkSphereSource> sphereSource_;

    void updateCellColors();
};

#endif // ISLET_VISUALIZER_HPP