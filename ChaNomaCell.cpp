#include "ChaNomaCell.hpp"
#include <cmath>
#include <algorithm>

// Helper functions for gating variables
double ChaNomaCell::alpha_n(double V) const {
    return 0.01 * (V + 50.0) / (1.0 - std::exp(-(V + 50.0) / 10.0));
}

double ChaNomaCell::beta_n(double V) const {
    return 0.125 * std::exp(-(V + 60.0) / 80.0);
}

double ChaNomaCell::alpha_m(double V) const {
    return 0.1 * (V + 35.0) / (1.0 - std::exp(-(V + 35.0) / 10.0));
}

double ChaNomaCell::beta_m(double V) const {
    return 4.0 * std::exp(-(V + 60.0) / 18.0);
}

double ChaNomaCell::alpha_h(double V) const {
    return 0.07 * std::exp(-(V + 58.0) / 20.0);
}

double ChaNomaCell::beta_h(double V) const {
    return 1.0 / (1.0 + std::exp(-(V + 28.0) / 10.0));
}

// Ion channel currents
double ChaNomaCell::I_K_ATP(double ATP_ratio) const {
    // K_ATP current is dependent on ATP_ratio
    double f_ATP = 1.0 / (1.0 + std::pow(ATP_ratio / params.K_ATP_Km_ATP, params.K_ATP_n));
    return params.gK_ATP * f_ATP * (Vm - params.EK);
}

double ChaNomaCell::I_Kv() const {
    // K_v current
    return params.gKv * nKv * nKv * nKv * nKv * (Vm - params.EK);
}

double ChaNomaCell::I_CaV() const {
    // Ca_v current
    return params.gCaV * mCaV * mCaV * mCaV * hCaV * (Vm - params.ECa);
}

double ChaNomaCell::I_K_Ca() const {
    // K_Ca current is dependent on cytosolic calcium
    double f_Ca = std::pow(Ca, params.KCa_n) / (std::pow(Ca, params.KCa_n) + std::pow(params.KCa_Km_Ca, params.KCa_n));
    return params.gKCa * f_Ca * (Vm - params.EK);
}

// Calcium fluxes
double ChaNomaCell::J_PMCA() const {
    // Plasma membrane Ca-ATPase pump
    return params.kpmca * Ca;
}

double ChaNomaCell::J_SERCA() const {
    // Sarcoplasmic/endoplasmic reticulum Ca-ATPase pump
    return params.kserca * Ca;
}

double ChaNomaCell::J_ER_leak() const {
    // ER Ca leak
    return params.J_ER_max * (Ca - params.Ca_ER_Km);
}

double ChaNomaCell::J_in(double external_glucose) const {
    // Glucose-dependent Ca influx (simplified)
    if (external_glucose > params.glucose_threshold) {
        return params.glucose_sensitivity * (external_glucose - params.glucose_threshold);
    } else {
        return 0.0;
    }
}

// Simplified ATP ratio calculation based on glucose
double ChaNomaCell::calculateATPRatio(double external_glucose) const {
    // This is a highly simplified model. In a real scenario, this would be a more complex metabolic model.
    // For now, assume ATP ratio increases with glucose above a threshold.
    if (external_glucose > params.glucose_threshold) {
        return std::min(params.ATP_ratio_max, params.ATP_ratio_min + params.glucose_sensitivity * (external_glucose - params.glucose_threshold));
    } else {
        return params.ATP_ratio_min;
    }
}

// Compute derivatives for all state variables
std::vector<double> ChaNomaCell::computeDerivatives(double external_glucose, double I_gap) const {
    std::vector<double> d_states(5); // dVm, dCa, dnKv, dmCaV, dhCaV

    // Calculate ATP ratio based on external glucose
    double ATP_ratio = calculateATPRatio(external_glucose);

    // Calculate currents
    double I_k_atp = I_K_ATP(ATP_ratio);
    double I_kv = I_Kv();
    double I_cav = I_CaV();
    double I_k_ca = I_K_Ca();

    // Total ionic current
    double I_ion = I_k_atp + I_kv + I_cav + I_k_ca;

    // dVm/dt
    d_states[0] = (-I_ion - I_gap) / params.Cm; // I_gap is from gap junctions

    // Calcium fluxes
    double J_pmca = J_PMCA();
    double J_serca = J_SERCA();
    double J_er_leak = J_ER_leak();
    double J_in_glucose = J_in(external_glucose);

    // dCa/dt
    d_states[1] = (J_in_glucose - J_pmca - J_serca + J_er_leak) * (1.0 / params.Vcyt) * (1.0 / (2.0 * params.F)); // Simplified, check units and stoichiometry

    // Gating variable derivatives
    d_states[2] = alpha_n(Vm) * (1.0 - nKv) - beta_n(Vm) * nKv; // dnKv/dt
    d_states[3] = alpha_m(Vm) * (1.0 - mCaV) - beta_m(Vm) * mCaV; // dmCaV/dt
    d_states[4] = alpha_h(Vm) * (1.0 - hCaV) - beta_h(Vm) * hCaV; // dhCaV/dt

    return d_states;
}
