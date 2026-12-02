"""Physical constants (cgs) and the code-unit system.

Internally the simulation stores lengths in AU, masses in solar masses and
times in years, so that 32-bit floats stay well inside their range.  Every
physics routine converts to cgs where it needs real constants.
"""
import math

# --- cgs constants -------------------------------------------------------
G = 6.67430e-8            # cm^3 g^-1 s^-2
k_B = 1.380649e-16        # erg/K
h = 6.62607015e-27        # erg s
c = 2.99792458e10         # cm/s
m_H = 1.6735575e-24       # g   (hydrogen atom)
m_e = 9.1093837e-28       # g
sigma_SB = 5.670374e-5    # erg cm^-2 s^-1 K^-4
a_rad = 4.0 * sigma_SB / c  # erg cm^-3 K^-4
eV = 1.602176634e-12      # erg

# --- astronomical units --------------------------------------------------
M_sun = 1.98847e33        # g
R_sun = 6.957e10          # cm
L_sun = 3.828e33          # erg/s
AU = 1.495978707e13       # cm
pc = 3.0856775814913673e18  # cm
yr = 3.15576e7            # s

# --- chemistry -----------------------------------------------------------
D_H2 = 4.478 * eV         # H2 dissociation energy from the ground vibrational level
chi_H = 13.598 * eV       # hydrogen ionisation energy
theta_rot = 85.4          # K, H2 rotational temperature  (E_J = J(J+1) k theta_rot)
theta_vib = 6100.0        # K, H2 vibrational quantum (harmonic approximation)

# --- default composition (mass fractions) --------------------------------
X_DEF, Y_DEF, Z_DEF = 0.70, 0.28, 0.02


class CodeUnits:
    """AU / M_sun / yr code units with G expressed in them."""
    L = AU
    M = M_sun
    T = yr
    V = AU / yr                       # cm/s per code velocity unit (~4.74 km/s)
    RHO = M_sun / AU**3               # g/cm^3 per code density unit
    E_SPEC = (AU / yr) ** 2           # erg/g per code specific-energy unit
    G = G * M_sun * yr**2 / AU**3     # ~39.48 = 4 pi^2

    @staticmethod
    def describe():
        return (f"length 1 AU, mass 1 M_sun, time 1 yr; velocity unit {CodeUnits.V/1e5:.3f} km/s; "
                f"density unit {CodeUnits.RHO:.3e} g/cm^3; G = {CodeUnits.G:.4f}")


if __name__ == "__main__":
    print(CodeUnits.describe())
    print("4 pi^2 =", 4 * math.pi**2)
