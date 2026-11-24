from numpy.testing import assert_allclose

from bforge import MU_0


def test_mu_0_is_the_codata_2022_value() -> None:
    # CODATA 2022 recommended value of the vacuum magnetic permeability,
    # 1.256 637 061 27(20)e-6 N A^-2 (doi:10.1103/RevModPhys.97.025002).
    assert_allclose(MU_0, 1.25663706127e-6, rtol=1e-15)
