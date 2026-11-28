
from pathlib import Path
import numpy as np


def load_sample(source: str) -> dict[str, object]:
    """Load a dataset without modifying its original contents."""

    path = Path(source)

    if not path.exists():
        raise FileNotFoundError(f"Dataset path not found: {path}")

    # HDF5
    if path.suffix.lower() in {".h5", ".hdf5"}:
        import h5py

        with h5py.File(path, "r") as hf:

            def read_group(group):
                result = {}

                for key, item in group.items():
                    if isinstance(item, h5py.Dataset):
                        result[key] = np.asarray(item)

                    elif isinstance(item, h5py.Group):
                        result[key] = read_group(item)

                return result

            return {
                "source": str(path),
                "data": read_group(hf),
                "format": "hdf5",
                "attrs": dict(hf.attrs),
            }

    # NIfTI
    if path.name.lower().endswith((".nii", ".nii.gz")):
        import nibabel as nib

        nii = nib.load(str(path))

        return {
            "source": str(path),
            "data": np.asanyarray(nii.dataobj),
            "format": "nifti",
            "attrs": {
                "affine": nii.affine,
                "header": nii.header,
            },
        }

    # MATLAB
    if path.suffix.lower() == ".mat":
        from scipy.io import loadmat

        mat = loadmat(str(path))

        data = {
            key: value
            for key, value in mat.items()
            if not key.startswith("__")
            and isinstance(value, np.ndarray)
        }

        if not data:
            raise ValueError(f"No arrays found in {path}")

        return {
            "source": str(path),
            "data": data,
            "format": "mat",
            "attrs": {},
        }

    raise ValueError(f"Unsupported dataset format: {path.suffix}")
