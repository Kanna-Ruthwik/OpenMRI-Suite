"""MRI dataset loaders preserving complex raw k-sapce and acquisition"""

from __future__ import annotations
from pathlib import Path
import numpy as np
from numpy.typing import NDArray

def load_sample(source:str,slice_idx:int|None=None,num_coils:int=8,size:int=128)->dict[str,object]:
    """Load either a numerical phantom or a local .h5 / .nii / .m"""

    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"Dataset path not found: {path}")
    if path.suffix in {".h5",".hdf5"}:
        import h5py

        with h5py.File(path,"r") as hf:
            kspace_ds = hf["kspace"]
            s_idx = slice_idx if slice_idx is not None else kspace_ds.shape[0] // 2
            kspace = np.asarray(kspace_ds[s_idx],dtype=np.complex128)
            ref = np.asarray(hf["reconstruction_rss"][s_idx],dtype=np.float64) if "reconstruction_rss" in hf else None
            return {
                "source": str(path),
                "kspace": kspace,
                "reference": ref,
                "sensitivities": None,
                "format": "fastmri_hdf5",
                "attrs": dict(hf.attrs),
            }

        if path.name.lower().endswith((".nii", ".nii.gz")):
            import nibabel as nib  # optional dependency

            vol = np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float64)
            s_idx = slice_idx if slice_idx is not None else vol.shape[2] // 2
            sl = vol[:, :, s_idx] if vol.ndim >= 3 else vol
            sl = sl / max(1e-12, float(np.max(sl)))
            coils = simulate_birdcage_coils(sl.shape[0], sl.shape[1], num_coils=num_coils)
            kspace = fft2c(coils * sl[None, :, :].astype(np.complex128))
            return {
                "source": str(path),
                "kspace": kspace,
                "reference": sl,
                "sensitivities": coils,
                "format": "nifti",
            }

        if path.suffix.lower() == ".mat":
            from scipy.io import loadmat

            data = loadmat(str(path))

            # Remove MATLAB metadata fields
            data = {
                key: value
                for key, value in data.items()
                if not key.startswith("__")
            }

            # Find available numerical arrays
            arrays = {
                key: value
                for key, value in data.items()
                if isinstance(value, np.ndarray)
                and np.issubdtype(value.dtype, np.number)
            }

            if not arrays:
                raise ValueError(f"No numerical arrays found in {path}")

            # Select the first available image array
            key, image = next(iter(arrays.items()))
            image = np.asarray(image)

            # Extract a 2D slice if necessary
            if image.ndim >= 3:
                s_idx = (
                    slice_idx
                    if slice_idx is not None
                    else image.shape[2] // 2
                )
                image = image[:, :, s_idx]

            image = np.abs(image).astype(np.float64)

            # Normalize image
            image = image / max(1e-12, float(np.max(image)))

            # Simulate multi-coil acquisition
            coils = simulate_birdcage_coils(
                image.shape[0],
                image.shape[1],
                num_coils=num_coils,
            )

            kspace = fft2c(
                coils * image[None, :, :].astype(np.complex128)
            )

            return {
                "source": str(path),
                "kspace": kspace,
                "reference": image,
                "sensitivities": coils,
                "format": "mat",
                "variable": key,
            }



    raise ValueError(f"Unsupported dataset format: {path.suffix}")


    