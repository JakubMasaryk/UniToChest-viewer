# #### __libraries__
import numpy as np
import pandas as pd
import SimpleITK as sitk
from numbers import Real
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
import os
import cv2 as cv

# #### __functions__
# * __normalize__
def normalize_ct_volume(ct_array):

    """
    Normalize a 2D/3D CT volume using min-max normalization.

    Description
    -----------
    Scales CT voxel intensities across the entire volume to a range
    of 0-255 and converts the resulting array to uint8.

    Parameters
    ----------
    ct_array : np.ndarray
        Non-empty 2D/3D NumPy array containing finite numeric
        CT voxel intensities.

    Returns
    -------
    np.ndarray
        Normalized 2D/3D CT volume with uint8 data type and values
        ranging from 0 to 255.

    Raises
    ------
    TypeError
        If ct_array is not a NumPy array or does not contain
        real numeric values.

    ValueError
        If ct_array is empty, has an unsupported number of
        dimensions, or contains non-finite values.
    """

    #check inputs
    if not isinstance(ct_array, np.ndarray):
        raise TypeError("ct_array must be a NumPy array")

    if ct_array.ndim not in (2, 3) or ct_array.size == 0:
        raise ValueError("ct_array must be a non-empty 2D or 3D array")

    if not np.issubdtype(ct_array.dtype, np.number) or np.issubdtype(ct_array.dtype, np.complexfloating):
        raise TypeError("ct_array must contain real numeric values")

    if not np.all(np.isfinite(ct_array)):
        raise ValueError("ct_array must contain only finite values")

    #convert to floating point
    ct_array = ct_array.astype(np.float64)

    #define minimum and maximum intensities
    _min = np.min(ct_array)
    _max = np.max(ct_array)

    #handle potential constant-intensity volumes
    if _max == _min:
        return np.zeros(ct_array.shape, dtype=np.uint8)

    #normalize to 0-255
    normalized = (ct_array - _min) / (_max - _min) * 255

    #clip and convert to uint8
    normalized = np.clip(normalized, 0, 255).astype(np.uint8)

    return normalized

# * __window and normalize__
def window_and_normalize_ct_volume(ct_array, window_level=40, window_width=400):

    """
    Apply intensity windowing to a 2D/3D CT volume.

    Description
    -----------
    Clips CT voxel intensities to a specified Hounsfield Unit (HU)
    range and normalizes the resulting values to 8-bit grayscale
    (0-255).

    Parameters
    ----------
    ct_array : np.ndarray
        Non-empty 2D/3D NumPy array containing finite CT voxel
        intensities.

    window_level : int or float, optional
        Centre of the intensity window in HU (default=40).

    window_width : int or float, optional
        Width of the intensity window in HU (default=400).

    Returns
    -------
    np.ndarray
        Windowed and normalized 2D/3D CT volume with uint8 data
        type and values ranging from 0 to 255.

    Raises
    ------
    TypeError
        If ct_array is not a NumPy array, contains non-real numeric
        values, or if window parameters are not real numbers.

    ValueError
        If ct_array is empty, has an unsupported number of dimensions,
        contains non-finite values, or if window parameters are
        non-finite or window_width is not positive.
    """

    #check inputs
    if not isinstance(ct_array, np.ndarray):
        raise TypeError("ct_array must be a NumPy array")

    if ct_array.ndim not in (2, 3) or ct_array.size == 0:
        raise ValueError("ct_array must be a non-empty 2D or 3D array")

    if not np.issubdtype(ct_array.dtype, np.number) or np.issubdtype(ct_array.dtype, np.complexfloating):
        raise TypeError("ct_array must contain real numeric values")

    if not np.all(np.isfinite(ct_array)):
        raise ValueError("ct_array must contain only finite values")

    # Validate window parameters
    if isinstance(window_level, (bool, np.bool_)) or not isinstance(window_level, Real):
        raise TypeError("window_level must be numeric")

    if isinstance(window_width, (bool, np.bool_)) or not isinstance(window_width, Real):
        raise TypeError("window_width must be numeric")

    if not np.isfinite(window_level):
        raise ValueError("window_level must be finite")

    if not np.isfinite(window_width):
        raise ValueError("window_width must be finite")

    if window_width <= 0:
        raise ValueError("window_width must be positive")

    #convert to floating point
    ct_array = ct_array.astype(np.float64)

    #define window boundaries
    _min = window_level - window_width / 2
    _max = window_level + window_width / 2

    #apply intensity windowing
    windowed = np.clip(ct_array, _min, _max)

    #normalize to 0-255
    windowed_and_normalized = ((windowed - _min) / window_width * 255)

    #clip and convert to uint8
    windowed_and_normalized = np.clip(windowed_and_normalized, 0, 255).astype(np.uint8)

    return windowed_and_normalized