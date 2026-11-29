import numpy as np
from numpy.testing import assert_allclose

from bforge import KEV, MEGAWATT_HOUR, MU_0, YEAR
from bforge.constants import _ELECTRON_REST_ENERGY


def test_mu_0_is_the_codata_2022_value() -> None:
    # CODATA 2022 recommended value, 1.256 637 061 27(20)e-6 N A^-2
    # (Mohr et al., Rev. Mod. Phys. 97, 025002 (2025), DOI 10.1103/RevModPhys.97.025002).
    assert MU_0 == 1.25663706127e-6


def test_mu_0_is_close_to_but_not_the_pre_2019_defined_value() -> None:
    # Before the 2019 SI redefinition MU_0 was exactly 4 pi * 1e-7 H/m. The measured
    # value now differs from it by a few parts in 1e10.
    assert 4e-7 * np.pi != MU_0
    assert_allclose(MU_0, 4e-7 * np.pi, rtol=1e-9)


def test_megawatt_hour_is_a_megawatt_for_an_hour() -> None:
    assert MEGAWATT_HOUR == 1.0e6 * 3600.0


def test_year_is_the_8760_hours_of_the_cost_model() -> None:
    # Sheffield and Spong, Fusion Sci. Technol. 70, 36 (2016), Eq. (A.20), divides the
    # yearly costs by the power times 8760 hours.
    assert YEAR == 8760.0 * 3600.0


def test_electron_rest_energy_is_the_codata_2022_value() -> None:
    # CODATA 2022: m_e c**2 = 0.510 998 950 69(16) MeV (Mohr et al., Rev. Mod. Phys. 97,
    # 025002 (2025), DOI 10.1103/RevModPhys.97.025002). The constant is the CODATA mass
    # times c**2, so it agrees with the printed energy to the 11 figures printed.
    assert_allclose(_ELECTRON_REST_ENERGY / KEV, 510.99895069, rtol=1e-11)
