"""Elemental physical property table and binary mixing enthalpies for SMA/STG alloys.

References & Provenance:
- Metallic/atomic radii (pm): Miracle & Senkov (Acta Mater. 122, 448, 2017; Mater. Res. Bull. 36, 2183, 2001)
  & Greenwood/Earnshaw; Tb = 178.1 pm (Senkov & Miracle).
- Valence electron count (e/a): Standard SMA transition-metal convention (total d + s electrons for
  transition metals, outer s + p electrons for p-block elements, 3.0 for trivalent lanthanides;
  Otsuka & Ren 2005; Chernenko 1999).
- Pure-element shear/bulk moduli (G_GPa, B_GPa) & melting points (Tm_K): Kittel / CRC Handbook /
  Palmer et al. (Proc. R. Soc. A 338, 341, 1974) for Tb. Note: compositional averages of G_GPa and Tm_K
  serve strictly as rule-of-mixtures elemental proxies rather than measured alloy elastic constants or solidus.
- Metallic binary mixing enthalpies Delta H_ij^mix (kJ/mol) in _HMIX_PAIRS: equiatomic binary liquid
  Miedema values from Takeuchi & Inoue, Mater. Trans. 46, 2817 (2005).
- Metal-oxygen pairs in _HMIX_OXIDE_PROXIES: excluded from Takeuchi & Inoue (2005) metallic tables;
  stored separately as approximate oxide-formation enthalpy proxies (kJ/mol-atom) for interstitial-O alloys.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ElementProps:
    symbol: str
    Z: int
    mass: float          # atomic mass (u)
    ea: float            # SMA valence electron concentration (d+s for TM, s+p for main-group)
    r_pm: float          # metallic / atomic radius (pm)
    chi_pauling: float   # Pauling electronegativity
    G_GPa: float         # shear modulus of pure element (GPa); 0 for non-metal gases/interstitials
    B_GPa: float         # bulk modulus (GPa)
    Tm_K: float          # melting point (K)


# Curated elemental properties covering all SMA / Strain Glass / HEA / interstitial species
ELEMENT_DATA: dict[str, ElementProps] = {
    "B":  ElementProps("B",  5,  10.81,  3.0,  82.0,  2.04, 180.0, 185.0, 2349.0),
    "C":  ElementProps("C",  6,  12.01,  4.0,  77.0,  2.55,  50.0,  33.0, 3800.0),
    "N":  ElementProps("N",  7,  14.01,  5.0,  71.0,  3.04,   0.0,   0.0,   63.1),
    "O":  ElementProps("O",  8,  16.00,  6.0,  66.0,  3.44,   0.0,   0.0,   54.4),
    "Mg": ElementProps("Mg", 12, 24.31,  2.0, 160.0,  1.31,  17.0,  45.0,  923.0),
    "Al": ElementProps("Al", 13, 26.98,  3.0, 143.2,  1.61,  26.0,  76.0,  933.5),
    "Si": ElementProps("Si", 14, 28.09,  4.0, 115.3,  1.90,  40.0, 100.0, 1687.0),
    "Sc": ElementProps("Sc", 21, 44.96,  3.0, 164.1,  1.36,  29.0,  57.0, 1814.0),
    "Ti": ElementProps("Ti", 22, 47.87,  4.0, 146.2,  1.54,  44.0, 110.0, 1941.0),
    "V":  ElementProps("V",  23, 50.94,  5.0, 131.6,  1.63,  47.0, 160.0, 2183.0),
    "Cr": ElementProps("Cr", 24, 52.00,  6.0, 124.9,  1.66, 115.0, 160.0, 2180.0),
    "Mn": ElementProps("Mn", 25, 54.94,  7.0, 135.0,  1.55,  79.0, 120.0, 1519.0),
    "Fe": ElementProps("Fe", 26, 55.85,  8.0, 124.1,  1.83,  82.0, 170.0, 1811.0),
    "Co": ElementProps("Co", 27, 58.93,  9.0, 125.1,  1.88,  75.0, 180.0, 1768.0),
    "Ni": ElementProps("Ni", 28, 58.69, 10.0, 124.6,  1.91,  76.0, 180.0, 1728.0),
    "Cu": ElementProps("Cu", 29, 63.55, 11.0, 127.8,  1.90,  48.0, 140.0, 1357.8),
    "Zn": ElementProps("Zn", 30, 65.38, 12.0, 133.2,  1.65,  43.0,  70.0,  692.7),
    "Ga": ElementProps("Ga", 31, 69.72,  3.0, 135.3,  1.81,  37.0,  56.0,  302.9),
    "Ge": ElementProps("Ge", 32, 72.63,  4.0, 124.9,  2.01,  41.0,  75.0, 1211.4),
    "Y":  ElementProps("Y",  39, 88.91,  3.0, 180.1,  1.22,  26.0,  41.0, 1799.0),
    "Zr": ElementProps("Zr", 40, 91.22,  4.0, 160.3,  1.33,  33.0,  91.0, 2128.0),
    "Nb": ElementProps("Nb", 41, 92.91,  5.0, 142.9,  1.60,  38.0, 170.0, 2750.0),
    "Mo": ElementProps("Mo", 42, 95.95,  6.0, 136.3,  2.16, 120.0, 230.0, 2896.0),
    "Ru": ElementProps("Ru", 44, 101.07, 8.0, 133.8,  2.20, 173.0, 220.0, 2607.0),
    "Rh": ElementProps("Rh", 45, 102.91, 9.0, 134.5,  2.28, 150.0, 275.0, 2237.0),
    "Pd": ElementProps("Pd", 46, 106.42,10.0, 137.5,  2.20,  44.0, 180.0, 1828.1),
    "Ag": ElementProps("Ag", 47, 107.87,11.0, 144.5,  1.93,  30.0, 100.0, 1234.9),
    "Cd": ElementProps("Cd", 48, 112.41,12.0, 151.0,  1.69,  19.0,  42.0,  594.2),
    "In": ElementProps("In", 49, 114.82, 3.0, 166.3,  1.78,   4.0,  41.0,  429.7),
    "Sn": ElementProps("Sn", 50, 118.71, 4.0, 162.0,  1.96,  18.0,  58.0,  505.1),
    "Sb": ElementProps("Sb", 51, 121.76, 5.0, 159.0,  2.05,  20.0,  42.0,  903.8),
    "La": ElementProps("La", 57, 138.91, 3.0, 187.7,  1.10,  14.0,  28.0, 1193.0),
    "Ce": ElementProps("Ce", 58, 140.12, 3.0, 182.5,  1.12,  14.0,  22.0, 1068.0),
    "Gd": ElementProps("Gd", 64, 157.25, 3.0, 180.1,  1.20,  22.0,  38.0, 1585.0),
    "Tb": ElementProps("Tb", 65, 158.93, 3.0, 178.1,  1.20,  22.0,  39.0, 1629.0),
    "Hf": ElementProps("Hf", 72, 178.49, 4.0, 157.8,  1.30,  30.0, 110.0, 2506.0),
    "Ta": ElementProps("Ta", 73, 180.95, 5.0, 143.0,  1.50,  69.0, 200.0, 3290.0),
    "W":  ElementProps("W",  74, 183.84, 6.0, 136.7,  2.36, 161.0, 310.0, 3695.0),
    "Pt": ElementProps("Pt", 78, 195.08,10.0, 138.7,  2.28,  61.0, 230.0, 2041.4),
    "Au": ElementProps("Au", 79, 196.97,11.0, 144.2,  2.54,  27.0, 180.0, 1337.3),
}

# Miedema binary mixing enthalpies Delta H_ij^mix (kJ/mol) from Takeuchi & Inoue (2005)
# Stored as sorted pairs (a, b) -> Delta H_ab^mix
_HMIX_PAIRS: dict[tuple[str, str], float] = {
    # Ti-based pairs
    ("Ni", "Ti"): -35.0, ("Fe", "Ti"): -17.0, ("Co", "Ti"): -28.0, ("Cr", "Ti"): -7.0,
    ("Mn", "Ti"): -8.0,  ("Cu", "Ti"): -9.0,  ("Pd", "Ti"): -65.0, ("Pt", "Ti"): -74.0,
    ("Au", "Ti"): -47.0, ("Ag", "Ti"): -2.0,  ("Al", "Ti"): -30.0, ("Ga", "Ti"): -23.0,
    ("Sn", "Ti"): -21.0, ("In", "Ti"): -5.0,  ("Si", "Ti"): -66.0, ("Nb", "Ti"): 2.0,
    ("Ti", "Zr"): 0.0,   ("Hf", "Ti"): 0.0,   ("Ta", "Ti"): 1.0,   ("Mo", "Ti"): -4.0,
    ("Ti", "V"):  -2.0,  ("Ti", "W"):  -6.0,  ("B",  "Ti"): -58.0, ("C",  "Ti"): -109.0,
    ("N",  "Ti"): -190.0,("Ti", "Zn"): -15.0, ("Sc", "Ti"): 8.0,
    # Ni-based pairs
    ("Fe", "Ni"): -2.0,  ("Co", "Ni"): 0.0,   ("Cr", "Ni"): -7.0,  ("Mn", "Ni"): -8.0,
    ("Cu", "Ni"): 4.0,   ("Ni", "Pd"): 0.0,   ("Ni", "Pt"): -5.0,  ("Au", "Ni"): 7.0,
    ("Al", "Ni"): -22.0, ("Ga", "Ni"): -15.0, ("In", "Ni"): 2.0,   ("Ni", "Sn"): -4.0,
    ("Ni", "Sb"): -1.0,  ("Ni", "Si"): -40.0, ("Nb", "Ni"): -30.0, ("Ni", "Zr"): -49.0,
    ("Hf", "Ni"): -42.0, ("Ni", "Ta"): -29.0, ("Mo", "Ni"): -7.0,  ("Ni", "V"):  -18.0,
    ("Ni", "W"):  -3.0,  ("Ni", "Zn"): -9.0,  ("B",  "Ni"): -24.0, ("C",  "Ni"): -39.0,
    # Beta-Ti (Nb, Zr, Ta, Mo, V, Sn, Al, O) cross pairs
    ("Nb", "Zr"): 4.0,   ("Nb", "Ta"): 0.0,   ("Mo", "Nb"): -6.0,  ("Nb", "V"):  -1.0,
    ("Nb", "Sn"): -1.0,  ("Al", "Nb"): -18.0, ("Cr", "Nb"): -7.0,  ("Fe", "Nb"): -16.0,
    ("Co", "Nb"): -25.0, ("Cu", "Nb"): 3.0,   ("Hf", "Nb"): 4.0,   ("Nb", "Pd"): -53.0,
    ("N",  "Nb"): -170.0,
    ("Ta", "Zr"): 3.0,   ("Mo", "Zr"): -6.0,  ("V",  "Zr"): -4.0,  ("Sn", "Zr"): -43.0,
    ("Al", "Zr"): -44.0, ("Cr", "Zr"): -12.0, ("Fe", "Zr"): -25.0, ("Co", "Zr"): -41.0,
    ("Cu", "Zr"): -23.0, ("Hf", "Zr"): 0.0,   ("Pd", "Zr"): -91.0,
    ("Mo", "Ta"): -5.0,  ("Ta", "V"):  -1.0,  ("Al", "Ta"): -19.0, ("Sn", "Ta"): -1.0,
    ("Mo", "V"):  0.0,   ("Al", "Mo"): -5.0,  ("Cr", "Mo"): 0.0,   ("Fe", "Mo"): -2.0,
    ("Al", "V"):  -16.0, ("Cr", "V"):  -2.0,  ("Fe", "V"):  -7.0,
    # Pd / Pt / Fe / Co / Mn / Heusler pairs
    ("Fe", "Pd"): -4.0,  ("Co", "Pd"): -1.0,  ("Cr", "Pd"): -15.0, ("Mn", "Pd"): -23.0,
    ("Cu", "Pd"): -14.0, ("Al", "Pd"): -46.0, ("Ga", "Pd"): -42.0, ("Pd", "Pt"): 2.0,
    ("Hf", "Pd"): -80.0, ("Pd", "Ta"): -52.0, ("Mo", "Pd"): -15.0, ("Pd", "V"):  -35.0,
    ("Fe", "Pt"): -13.0, ("Co", "Fe"): -1.0,  ("Cr", "Fe"): -1.0,  ("Fe", "Mn"): 0.0,
    ("Cu", "Fe"): 13.0,  ("Al", "Fe"): -11.0, ("Fe", "Ga"): -2.0,  ("Fe", "In"): 19.0,
    ("Fe", "Sn"): 11.0,  ("Fe", "Si"): -35.0, ("Co", "Cr"): -4.0,  ("Co", "Mn"): -5.0,
    ("Co", "Cu"): 6.0,   ("Al", "Co"): -19.0, ("Co", "Ga"): -11.0, ("Co", "In"): 7.0,
    ("Co", "Sn"): 0.0,   ("Cr", "Mn"): 2.0,   ("Cu", "Mn"): 4.0,   ("Al", "Mn"): -19.0,
    ("Ga", "Mn"): -16.0, ("In", "Mn"): 1.0,   ("Mn", "Sn"): -7.0,  ("Mn", "Sb"): -11.0,
    # Cu-based & Au-based SMA pairs
    ("Al", "Cu"): -1.0,  ("Cu", "Zn"): 1.0,   ("Cu", "Sn"): 7.0,   ("Cu", "Ga"): 1.0,
    ("Cu", "In"): 10.0,  ("Cu", "Si"): -19.0, ("Al", "Zn"): 1.0,   ("Al", "Au"): -22.0,
    ("Au", "Cu"): -9.0,  ("Au", "Cd"): -11.0, ("Ag", "Cd"): -6.0,  ("Al", "Sn"): 4.0,
    ("Al", "Ga"): 1.0,   ("Ga", "In"): 3.0,   ("In", "Sn"): 0.0,   ("Al", "Cr"): -10.0,
    # Additional verified Takeuchi & Inoue (2005) pairs covering full curated StrainGlassDB
    ("Al", "B"):   0.0,  ("Al", "Si"): -19.0, ("Au", "Cr"):  0.0,  ("B",  "Co"): -24.0,
    ("B",  "Fe"): -26.0, ("B",  "Ta"): -54.0, ("C",  "Fe"): -50.0, ("C",  "Mn"): -66.0,
    ("Co", "Hf"): -35.0, ("Co", "Ta"): -24.0, ("Co", "Tb"): -23.0, ("Cr", "Si"): -37.0,
    ("Cr", "Sn"):  10.0, ("Cu", "Hf"): -17.0, ("Fe", "Ta"): -15.0, ("Ga", "Tb"): -40.0,
    ("Mg", "Sc"):  -3.0, ("Mn", "Si"): -45.0, ("Mn", "Tb"):  -3.0, ("Ni", "Tb"): -32.0,
}

# Metal-oxygen interaction proxies (kJ/mol-atom, separate from Takeuchi & Inoue 2005 metallic table)
# Approximate standard oxide formation enthalpies per atom for interstitial-O beta-Ti / refractory alloys.
_HMIX_OXIDE_PROXIES: dict[tuple[str, str], float] = {
    ("Hf", "O"): -275.0,
    ("Nb", "O"): -210.0,
    ("O",  "Ti"): -240.0,
    ("O",  "Zr"): -270.0,
}


def get_element(symbol: str) -> ElementProps:
    if symbol not in ELEMENT_DATA:
        raise KeyError(f"Element '{symbol}' not in ELEMENT_DATA; add its verified physical properties first.")
    return ELEMENT_DATA[symbol]


def get_hmix_pair(el1: str, el2: str) -> Optional[float]:
    """Return binary mixing enthalpy Delta H_ij^mix (kJ/mol) from metallic Miedema or oxide proxy table."""
    if el1 == el2:
        return 0.0
    key = tuple(sorted((el1, el2)))
    val = _HMIX_PAIRS.get(key)
    if val is not None:
        return val
    return _HMIX_OXIDE_PROXIES.get(key)
