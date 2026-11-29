import numpy as np
import h5py



def save_dict_to_hdf5(dic, filename):
    """Save strings, bytes, numbers, and NumPy arrays from a dict to HDF5.

    Every nested dictionary, including an empty one, becomes an HDF5 group.
    """
    with h5py.File(filename, 'w') as h5file:
        recursively_save_dict_contents_to_group(h5file, '/', dic)

def recursively_save_dict_contents_to_group(h5file, path, dic):
    """
    Take an already open HDF5 file and insert the contents of a dictionary
    at the current path location. Can call itself recursively to fill
    out HDF5 files with the contents of a dictionary.
    """
    for key, item in dic.items():
        if isinstance(item, (np.ndarray, np.integer, np.floating, int, float, str, bytes)):
            h5file[path + key] = item
        elif isinstance(item, dict):
            if not item:
                # Non-empty groups are created implicitly by their datasets.
                h5file.require_group(path + key)
            recursively_save_dict_contents_to_group(h5file, path + key + '/', item)
        else:
            raise ValueError('Cannot save %s type'%type(item))

def load_dict_from_hdf5(filename):
    """Load a dictionary saved by save_dict_to_hdf5().

    Groups become nested dictionaries. UTF-8 datasets return str values
    or arrays of str. Other datasets keep the values h5py returns.
    """
    with h5py.File(filename, 'r') as h5file:
        return recursively_load_dict_contents_from_group(h5file, '/')


def _read_dataset(dataset):
    """Decode UTF-8 string datasets."""
    string_info = h5py.check_string_dtype(dataset.dtype)
    if string_info is not None and string_info.encoding == 'utf-8':
        return dataset.asstr()[()]
    return dataset[()]


def recursively_load_dict_contents_from_group(h5file, path):
    """
    Load contents of an HDF5 group. If further groups are encountered,
    treat them like dicts and continue to load them recursively.
    """
    ans = {}
    for key, item in h5file[path].items():
        if isinstance(item, h5py.Dataset):
            ans[key] = _read_dataset(item)
        elif isinstance(item, h5py.Group):
            ans[key] = recursively_load_dict_contents_from_group(h5file, path + key + '/')
    return ans
