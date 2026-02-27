#include "IsletVisualizer.hpp"
#include <vtkProperty.h>
#include <vtkRendererCollection.h>
#include <vtkWindowToImageFilter.h>
#include <vtkPNGWriter.h>
#include <cmath>
#include <random>

IsletVisualizer::IsletVisualizer() {
    points_ = vtkSmartPointer<vtkPoints>::New();
    colors_ = vtkSmartPointer<vtkUnsignedCharArray>::New();
    colors_->SetNumberOfComponents(3);
    colors_->SetName("Colors");

    polyData_ = vtkSmartPointer<vtkPolyData>::New();
    sphereSource_ = vtkSmartPointer<vtkSphereSource>::New();
    sphereSource_->SetRadius(1.0);
    sphereSource_->SetThetaResolution(8);
    sphereSource_->SetPhiResolution(8);

    glyph3D_ = vtkSmartPointer<vtkGlyph3D>::New();
    glyph3D_->SetSourceConnection(sphereSource_->GetOutputPort());
    glyph3D_->SetScaleModeToDataScalingOff();

    mapper_ = vtkSmartPointer<vtkPolyDataMapper>::New();
    actor_ = vtkSmartPointer<vtkActor>::New();
    renderer_ = vtkSmartPointer<vtkRenderer>::New();
    renderWindow_ = vtkSmartPointer<vtkRenderWindow>::New();
    renderWindowInteractor_ = vtkSmartPointer<vtkRenderWindowInteractor>::New();
    lookupTable_ = vtkSmartPointer<vtkLookupTable>::New();

    // Setup color lookup table (Blue to Red)
    lookupTable_->SetTableRange(-70, -20);
    lookupTable_->SetHueRange(0.667, 0.0); // Blue to Red
    lookupTable_->Build();
}

IsletVisualizer::~IsletVisualizer() {}

void IsletVisualizer::generateIsletGeometry(int num_cells, double islet_radius, double cell_radius) {
    cell_data_.clear();
    points_->Reset();
    
    std::mt19937 gen(42);
    std::uniform_real_distribution<double> dis(-1.0, 1.0);

    int count = 0;
    while (count < num_cells) {
        double x = dis(gen) * islet_radius;
        double y = dis(gen) * islet_radius;
        double z = dis(gen) * islet_radius;

        if (x*x + y*y + z*z <= islet_radius*islet_radius) {
            // Simple collision check (optional for millions, but good for small sets)
            bool collision = false;
            for (const auto& cell : cell_data_) {
                double dx = x - cell.x;
                double dy = y - cell.y;
                double dz = z - cell.z;
                if (dx*dx + dy*dy + dz*dz < (cell_radius * 2) * (cell_radius * 2)) {
                    collision = true;
                    break;
                }
            }
            if (!collision) {
                cell_data_.push_back({x, y, z, -60.0, count});
                points_->InsertNextPoint(x, y, z);
                count++;
            }
        }
    }
    sphereSource_->SetRadius(cell_radius);
}

void IsletVisualizer::updateCellStates(const std::vector<double>& vm_values, const std::vector<double>& ca_values) {
    for (size_t i = 0; i < cell_data_.size() && i < vm_values.size(); ++i) {
        cell_data_[i].Vm = vm_values[i];
    }
    updateCellColors();
}

void IsletVisualizer::updateCellColors() {
    colors_->Reset();
    colors_->SetNumberOfTuples(cell_data_.size());
    for (size_t i = 0; i < cell_data_.size(); ++i) {
        double rgb[3];
        lookupTable_->GetColor(cell_data_[i].Vm, rgb);
        colors_->SetTuple3(i, rgb[0] * 255, rgb[1] * 255, rgb[2] * 255);
    }
    polyData_->GetPointData()->SetScalars(colors_);
}

void IsletVisualizer::setupVTKPipeline() {
    polyData_->SetPoints(points_);
    updateCellColors();

    glyph3D_->SetInputData(polyData_);
    mapper_->SetInputConnection(glyph3D_->GetOutputPort());
    actor_->SetMapper(mapper_);

    renderer_->AddActor(actor_);
    renderer_->SetBackground(0.1, 0.1, 0.1); // Dark background

    renderWindow_->AddRenderer(renderer_);
    renderWindow_->SetSize(1200, 900);
    renderWindowInteractor_->SetRenderWindow(renderWindow_);
}

void IsletVisualizer::render() {
    renderWindow_->Render();
}

void IsletVisualizer::saveScreenshot(const std::string& filename) {
    vtkSmartPointer<vtkWindowToImageFilter> windowToImageFilter = vtkSmartPointer<vtkWindowToImageFilter>::New();
    windowToImageFilter->SetInput(renderWindow_);
    windowToImageFilter->Update();

    vtkSmartPointer<vtkPNGWriter> writer = vtkSmartPointer<vtkPNGWriter>::New();
    writer->SetFileName(filename.c_str());
    writer->SetInputConnection(windowToImageFilter->GetOutputPort());
    writer->Write();
}