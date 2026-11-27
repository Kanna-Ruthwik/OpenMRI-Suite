from __future__ import annotations
from abc import ABC ,abstractmethod
import numpy as np
from numpy.typing import NDArray

from openmri.core.complex import fft2c,ifft2c,validate_complex_array

class LinearOperator(ABC):
    """Abstract Linear Operator A with explicit adjoint A^H"""
    @abstractmethod
    def forward(self,x:NDArray[np.complex128])->NDArray[np.complex128]:
        ...
    @abstractmethod
    def adjoint(self,y:NDArray[np.complex128])->NDArray[np.complex128]:
        ...
    @abstractmethod
    def normal(self, x:NDArray[np.complex128])->NDArray[np.complex128]:
        """Normal operator A^H(A(x))"""
        return self.adjoint(self.forward(x))

class FourierOperator(LinearOperator):
    """Unitary 2D centered Fourier operator."""
    def forward(self, x):
        return fft2c(x)
    def adjoint(self, y):
        return ifft2c(y)

class SensitivityOperator(LinearOperator):
    """Multi-coil sensitivity encoding S: (H,W) -> (C,H,W)."""
    
    def __init__(self,sensitivities:NDArray[np.complex128]) -> None:
        self.sens = validate_complex_array(sensitivities,name="sensitivities",min_ndim=3)

    def forward(self, x):
        x_c = validate_complex_array(x,name="image",min_ndim=2)
        if x_c.shape != self.sens.shape[-2:]:
            raise ValueError(f"Image shape {x_c.shape} does not match coil FOV {self.sens.shape[-2:]}.")
        return self.sens*x_c[None,:,:]
    def adjoint(self, y):
        y_c = validate_complex_array(y,name="coil_images",min_ndim=3)
        if y_c.shape != self.sens.shape:
            raise ValueError(f"Coil stack shape {y_c.shape} does not match sensitivites {self.sens.shape}.")
        return np.sum(np.conj(self.sens)*y_c,axis = 0)

class SamplingOperator(LinearOperator):
    """K-space binary or weighted sampling mask M"""
    def __init__(self,mask:NDArray[np.floating|np.bool_])->None:
        self.mask = np.asarray(mask,dtype=np.float64)

    def forward(self, x):
        return x*self.mask

    def adjoint(self, y):
        return y*self.mask

class SenseForwardOperator(LinearOperator):
    """Composite parallel-imaging SENSE operator A = M*F*S."""
    def __init__(self,sensitivities:NDArray[np.complex128],mask:NDArray[np.floating|np.bool_],line_weights:NDArray[np.float64]|None=None,)->None:
        self.s_op = SensitivityOperator(sensitivities)
        self.f_op = FourierOperator()
        combined_mask = np.asarray(mask,dtype=np.float64)
        if line_weights is not None:
            combined_mask = combined_mask * np.asarray(line_weights,dtype=np.float64)[:,None]
        self.m_op = SamplingOperator(combined_mask)

    def forward(self, x):
        return self.m_op.forward(self.f_op.forward(self.s_op.forward(x)))

    def adjoint(self, y):
        return self.s_op.adjoint(self.f_op.adjoint(self.m_op.adjoint(y)))