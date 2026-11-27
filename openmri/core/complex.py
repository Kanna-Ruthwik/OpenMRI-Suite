from __future__ import annotations
import numpy as np
from numpy.typing import NDArray

def validate_complex_array(arr:NDArray,name:str = "array",min_ndim:int =2)-> NDArray[np.complex128]:
    """Validate that an array preserves complex representation and has expected dimensionality."""
    if not isinstance(arr,np.ndarray):
        arr = np.asarray(arr)
    if arr.ndim < min_ndim:
        raise ValueError(f"{name} expected at least {min_ndim} dimensions, got shape {arr.shape}.")
    if not np.iscomplexobj(arr):
        raise TypeError(
            f"{name} must be complex-valued (complex64/complex128)."
            f"Got {arr.dtype}; refusing to silently discard phase"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or Inf entries.")
    return arr.astype(np.complex128,copy=False)

def fft2c(image: NDArray[np.complex128])-> NDArray[np.complex128]:
    """Centered unitary 2D Fast Fourier Transform over the last two axes"""
    x = validate_complex_array(image,name="image",min_ndim=2)
    shifted = np.fft.ifftshift(x,axes=(-2,-1))
    kspace = np.fft.fft2(shifted,axes=(-2,-1),norm="ortho")
    return np.fft.fftshift(kspace,axes=(-2,-1))

def ifft2c(kspace:NDArray[np.complex128])->NDArray[np.complex128]:
    "Centered unitary 2D Inverse Fast Fourier Transform over the last two axes"
    k = validate_complex_array(kspace,name="kspace",min_ndim=2)
    shifted = np.fft.ifftshift(k,axes=(-2,-1))
    image = np.fft.ifft2(shifted,axes=(-2,-1),norm="ortho")
    return np.fft.fftshift(image,axes=(-2,-1))

def root_sum_of_squares(coil_images:NDArray[np.complex128], coil_axis: int= 0)->NDArray[np.float64]:
    """Combine multi-coil complex images via Root-Sum-of-Squares magnitude."""
    arr = validate_complex_array(coil_images,name="coil_images",min_ndim=3)
    return np.sqrt(np.sum(np.abs(arr)**2, axis=coil_axis))
