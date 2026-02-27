#ifndef GAPJUNCTION_HPP
#define GAPJUNNCTION_HPP

#include <vector>
#include <cmath>

// Structure to hold Cx36 4-State Model parameters
struct GapJunctionParameters {
    double Lambda;    // s^-1
    double A_alpha;   // mV^-1
    double A_beta;    // mV^-1
    double V0_abs;    // mV (absolute value of V0)
    double k;         // dimensionless
    double Limit;     // dimensionless

    // Default constructor with Cx36 specific parameters [3]
    GapJunctionParameters() :
        Lambda(0.5477),
        A_alpha(0.0505),
        A_beta(0.0357),
        V0_abs(32.21),
        k(0.3015),
        Limit(10.0)
    {}
};

// GapJunction class to represent a single Cx36 gap junction
class GapJunction {
public:
    // State variables for the 4-state model (e.g., open, closed, inactivated states)
    // For simplicity, we'll use a single gating variable 'g' representing conductance fraction
    // The full 4SM has more complex state variables, but for initial implementation, we simplify.
    // The paper [2] defines states O1, O2, C1, C2. Here we will model the overall conductance.
    // A more detailed implementation would track each state's probability.
    double g_state; // Represents the fraction of open channels, or a gating variable related to conductance

    GapJunctionParameters params; // Parameters for this gap junction

    // Constructor
    GapJunction(const GapJunctionParameters& p = GapJunctionParameters()) :
        g_state(1.0), // Start fully open
        params(p) {}

    // Calculate the transjunctional voltage (Vj) given membrane potentials of two connected cells
    double calculateVj(double Vm1, double Vm2) const {
        return Vm1 - Vm2;
    }

    // Calculate the instantaneous junctional conductance (gj) based on Vj and g_state
    double calculateGj(double Vj) const;

    // Compute derivatives for the gap junction state variables based on Vj
    // This will be a simplified representation of the 4SM kinetics.
    // The full 4SM has 4 ODEs for state probabilities. Here we simplify to one effective gating variable.
    double computeDerivative(double Vj) const;

private:
    // Helper functions for 4SM kinetics (simplified for initial implementation)
    // These functions would typically be derived from the full 4SM equations.
    // For now, we'll use a simplified voltage-dependent gating function.
    double m_infinity(double Vj) const;
    double tau_m(double Vj) const;
};

#endif // GAPJUNCTION_HPP
