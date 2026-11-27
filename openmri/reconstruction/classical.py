"""Classical and iterative MRI reconstruction algorithms.

References:
    - Pruessmann et al. (1999), SENSE: Sensitivity encoding for fast MRI, Magn. Reson. Med.
    - Griswold et al. (2002), GRAPPA, Magn. Reson. Med.
    - Lustig et al. (2007), Sparse MRI, Magn. Reson. Med.
    - Beck & Teboulle (2009), FISTA, SIAM J. Imaging Sci.
"""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from openmri.core.complex import ifft2c, validate_complex_array
from openmri.core.operators import SenseForwardOperator
from openmri.reconstruction.base import BaseReconstructor, ReconstructionOutput