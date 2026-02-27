#ifndef CHANOMACELL_HPP
#define CHANOMACELL_HPP

#include <vector>

// Structure to hold Cha-Noma model parameters
struct ChaNomaParameters {
    // Membrane capacitance
    double Cm;

    // K_ATP channel parameters
    double gK_ATP;
    double EK;
    double K_ATP_Km_ATP;
    double K_ATP_n;

    // K_v channel parameters
    double gKv;
    double Kv_Vhalf;
    double Kv_k;

    // Ca_v channel parameters
    double gCaV;
    double ECa;
    double CaV_Vhalf;
    double CaV_k;

    // K_Ca channel parameters
    double gKCa;
    double KCa_Km_Ca;
    double KCa_n;

    // Calcium dynamics parameters
    double F;
    double Vcyt;
    double kf;
    double kpmca;
    double kserca;
    double J_ER_max;
    double Ca_ER_Km;

    // Metabolic coupling parameters (simplified for now)
    double ATP_ratio_max;
    double ATP_ratio_min;
    double glucose_threshold;
    double glucose_sensitivity;

    // Default constructor with example parameters (these will need to be refined based on literature)
    ChaNomaParameters() :
        Cm(5.3e-6), // uF
        gK_ATP(2.0e-9), // S
        EK(-75.0), // mV
        K_ATP_Km_ATP(0.01), // mM
        K_ATP_n(4.0),
        gKv(1.0e-9), // S
        Kv_Vhalf(-20.0), // mV
        Kv_k(10.0), // mV
        gCaV(1.0e-9), // S
        ECa(100.0), // mV
        CaV_Vhalf(-20.0), // mV
        CaV_k(10.0), // mV
        gKCa(0.5e-9), // S
        KCa_Km_Ca(0.5), // uM
        KCa_n(2.0),
        F(96485.0), // C/mol
        Vcyt(1.0e-12), // L
        kf(0.01), // 1/ms
        kpmca(0.01), // 1/ms
        kserca(0.01), // 1/ms
        J_ER_max(0.01), // uM/ms
        Ca_ER_Km(0.1), // uM
        ATP_ratio_max(0.8),
        ATP_ratio_min(0.2),
        glucose_threshold(5.0), // mM
        glucose_sensitivity(0.1) // per mM
    {}
};

// ChaNomaCell class to represent a single beta-cell
class ChaNomaCell {
public:
    // State variables: Vm (membrane potential), Ca (cytosolic calcium), gating variables
    double Vm; // mV
    double Ca; // uM
    double nKv; // K_v activation gating variable
    double mCaV; // Ca_v activation gating variable
    double hCaV; // Ca_v inactivation gating variable

    ChaNomaParameters params; // Parameters for this cell

    // Constructor
    ChaNomaCell(const ChaNomaParameters& p = ChaNomaParameters()) :
        Vm(-60.0), Ca(0.1), nKv(0.0), mCaV(0.0), hCaV(1.0), params(p) {}

    // Calculate derivatives for all state variables
    // dVm/dt, dCa/dt, dnKv/dt, dmCaV/dt, dhCaV/dt
    std::vector<double> computeDerivatives(double external_glucose, double I_gap = 0.0) const;

private:
    // Helper functions for gating variables and currents
    double alpha_n(double V) const;
    double beta_n(double V) const;
    double alpha_m(double V) const;
    double beta_m(double V) const;
    double alpha_h(double V) const;
    double beta_h(double V) const;

    double I_K_ATP(double ATP_ratio) const;
    double I_Kv() const;
    double I_CaV() const;
    double I_K_Ca() const;
    double J_PMCA() const;
    double J_SERCA() const;
    double J_ER_leak() const;
    double J_in(double external_glucose) const;

    // Simplified ATP ratio calculation based on glucose
    double calculateATPRatio(double external_glucose) const;
};

#endif // CHANOMACELL_HPP
