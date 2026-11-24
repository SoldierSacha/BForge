"""Physical constants in SI units.

``MU_0`` is the vacuum magnetic permeability in H/m: the CODATA 2022 recommended
value, 1.256 637 061 27(20)e-6 N A^-2. Since the 2019 redefinition of the SI it is
a measured quantity, no longer exactly ``4e-7 * pi``.

References
----------
.. [1] P. J. Mohr, D. B. Newell, B. N. Taylor and E. Tiesinga, "CODATA recommended
   values of the fundamental physical constants: 2022", Rev. Mod. Phys. 97, 025002
   (2025). https://doi.org/10.1103/RevModPhys.97.025002
"""

from typing import Final

MU_0: Final = 1.25663706127e-6
