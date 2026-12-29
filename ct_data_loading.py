#!/usr/bin/env python
# coding: utf-8

# #### __libraries__
import numpy as np
import pandas as pd
import SimpleITK as sitk
import matplotlib.pyplot as plt
import os


# #### __functions__

# * __load the reconstructed CT array and CT image from CT/DICOM directory__
def load_ct_array_and_image(ct_directory, **kwargs):
    
    """
    Load a DICOM CT series from a directory and reconstruct its 3D volume.

    Parameters
    ----------
    ct_directory : str or Path
        Directory containing DICOM files.
    **kwargs
        optional argument(s):
        series_id_index : int, optional
            Index of the DICOM series to load (default=0).

    Returns
    -------
    ct_array : numpy.ndarray
        3D CT volume with dimensions (Z, Y, X).
    ct_image : SimpleITK.Image
        Reconstructed 3D CT image containing spatial metadata.
    """
    
    #chck directory
    if not os.path.isdir(ct_directory):
        raise FileNotFoundError(f'CT directory not found: {ct_directory}')
        
    #chck available DICOM series'
    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(ct_directory)
    if not series_ids:
        raise ValueError('no DICOM series found in the directory')
        
    #select a DICOM series by index (default=0, usually only single series present)
    series_id_index = kwargs.get('series_id_index', 0)
    if isinstance(series_id_index, bool) or not isinstance(series_id_index, int):
        raise TypeError(f'series_id_index must be an integer ({type(series_id_index)} given)')
    if not 0 <= series_id_index < len(series_ids):
        raise ValueError(f'invalid series_id_index: {series_id_index} (outside of the range of available DICOM series)')
    if len(series_ids) > 1:
        print(f'multiple DICOM series found in the directory ({len(series_ids)}), series ID index {series_id_index} selected')

    #get the DICOM filenames in correct slice order (based on metadata)
    dicom_files = reader.GetGDCMSeriesFileNames(ct_directory, series_ids[series_id_index])
    if not dicom_files:
        raise ValueError('no DICOM files found in the selected series')

    #read in the DICOM files    
    reader.SetFileNames(dicom_files)

    #reconstruct 3D CT volume
    try:
        ct_image = reader.Execute()
    except RuntimeError as e:
        raise RuntimeError(f'Failed to reconstruct CT volume: {e}') from e
        
    #chck the reconstructed 3D image
    if ct_image.GetDimension() != 3 or ct_image.GetNumberOfPixels() == 0: #missing dimesions or an empty array
        raise ValueError('Invalid or empty CT volume')

    #convert to NumPy array
    ct_array = sitk.GetArrayFromImage(ct_image)

    #print basic description
    print('Selected series:', series_ids[series_id_index])
    print(f"Number of slices: {ct_array.shape[0]}")
    print(f"Volume dimensions (Z, Y, X): {ct_array.shape}")
    print(f"Voxel spacing (X, Y, Z): {ct_image.GetSpacing()}")
    print(f"Origin: {ct_image.GetOrigin()}")
    print(f"Direction: {ct_image.GetDirection()}")

    #return the CT array and the CT image
    return ct_array, ct_image

# ct_array, _ =load_ct_array_and_image(ct_directory= "sample_data_images\patient_001\exam_1",
#                                      series_id_index= 0)


# * __extract 3D-image metadata__
def load_ct_image_metadata(ct_directory, **kwargs):
    
    """
    Load a DICOM CT series, reconstruct the 3D volume, and return its metadata
    as a single-row pandas DataFrame.

    Parameters
    ----------
    ct_directory : str
        Path to the directory containing the DICOM files.
    **kwargs
        optional argument(s):
        - series_id_index (int, default=0): Index of the DICOM series to load
          when multiple series are present.

    Returns
    -------
    pd.DataFrame
        Single-row DataFrame containing patient and exam identifiers,
        DICOM series ID, image dimensions, voxel spacing, origin, and
        direction matrix.
    """
    
    #chck directory
    if not os.path.isdir(ct_directory):
        raise FileNotFoundError(f'CT directory not found: {ct_directory}')
        
    #chck available DICOM series'
    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(ct_directory)
    if not series_ids:
        raise ValueError('no DICOM series found in the directory')
        
    #select a DICOM series by index (default=0, usually only single series present)
    series_id_index = kwargs.get('series_id_index', 0)
    if isinstance(series_id_index, bool) or not isinstance(series_id_index, int):
        raise TypeError(f'series_id_index must be an integer ({type(series_id_index)} given)')
    if not 0 <= series_id_index < len(series_ids):
        raise ValueError(f'invalid series_id_index: {series_id_index} (outside of the range of available DICOM series)')
    if len(series_ids) > 1:
        print(f'multiple DICOM series found in the directory ({len(series_ids)}), series ID index {series_id_index} selected')

    #get the DICOM filenames in correct slice order (based on metadata)
    dicom_files = reader.GetGDCMSeriesFileNames(ct_directory, series_ids[series_id_index])
    if not dicom_files:
        raise ValueError('no DICOM files found in the selected series')
        
    #read in the DICOM files    
    reader.SetFileNames(dicom_files)
 
    #reconstruct 3D CT volume
    try:
        ct_image = reader.Execute()
    except RuntimeError as e:
        raise RuntimeError(f'Failed to reconstruct CT volume: {e}') from e
        
    #chck the reconstructed 3D image
    if ct_image.GetDimension() != 3 or ct_image.GetNumberOfPixels() == 0: #missing dimesions or an empty array
        raise ValueError('Invalid or empty CT volume')

    #get the metadata
    patient = os.path.basename(os.path.dirname(ct_directory))
    exam = os.path.basename(ct_directory)
    metadata = {'patient': patient,
                'exam': exam,
                'series_id': series_ids[series_id_index],
                'no_of_pixels':ct_image.GetNumberOfPixels(),
                'array_dimension_x': ct_image.GetSize()[0],
                'array_dimension_y': ct_image.GetSize()[1],
                'array_dimension_z': ct_image.GetSize()[2],
                'voxel_spacing_x': ct_image.GetSpacing()[0],
                'voxel_spacing_y': ct_image.GetSpacing()[1],
                'voxel_spacing_z': ct_image.GetSpacing()[2],
                'origin_x': ct_image.GetOrigin()[0],
                'origin_y': ct_image.GetOrigin()[1],
                'origin_z': ct_image.GetOrigin()[2],
                'direction': ct_image.GetDirection()}

    return pd.DataFrame([metadata])

# load_ct_image_metadata(ct_directory= "sample_data_images\patient_001\exam_1",
#                        series_id_index= 0)


# * __extract patient metadata__
def load_ct_patient_metadata(ct_directory, **kwargs):
    
    """
    Extract patient metadata from a selected DICOM series and return it
    as a single-row pandas DataFrame.

    Patient metadata includes sex, age, ethnic group, height, and weight.
    Patient and examination identifiers are extracted from the directory path.
    Only the DICOM header is read; pixel data is not loaded.

    Parameters
    ----------
    ct_directory : str
        Path to the directory containing the DICOM files.
    **kwargs
        Optional arguments:
        - series_id_index (int, default=0): Index of the DICOM series to select.
        - dicom_index (int, default=0): Index of the DICOM file within the
          selected series from which patient metadata is extracted.

    Returns
    -------
    pd.DataFrame
        Single-row DataFrame containing patient and examination identifiers,
        sex, age (years), ethnic group, height (metres), and weight (kg).
    """
    
    #chck directory
    if not os.path.isdir(ct_directory):
        raise FileNotFoundError(f'CT directory not found: {ct_directory}')
        
    #chck available DICOM series'
    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(ct_directory)
    if not series_ids:
        raise ValueError('no DICOM series found in the directory')
        
    #select a DICOM series by index (default=0, usually only single series present)
    series_id_index = kwargs.get('series_id_index', 0)
    if isinstance(series_id_index, bool) or not isinstance(series_id_index, int):
        raise TypeError(f'series_id_index must be an integer ({type(series_id_index)} given)')
    if not 0 <= series_id_index < len(series_ids):
        raise ValueError(f'invalid series_id_index: {series_id_index} (outside of the range of available DICOM series)')
    if len(series_ids) > 1:
        print(f'multiple DICOM series found in the directory ({len(series_ids)}), series ID index {series_id_index} selected')

    #get the DICOM filenames in correct slice order (based on metadata)
    dicom_files = reader.GetGDCMSeriesFileNames(ct_directory, series_ids[series_id_index])
    if not dicom_files:
        raise ValueError('no DICOM files found in the selected series')
        
    #select a single DICOM file to read in
    dicom_index = kwargs.get('dicom_index', 0)
    if isinstance(dicom_index, bool) or not isinstance(dicom_index, int):
        raise TypeError(f'dicom_index must be an integer ({type(dicom_index)} given)')
    if not 0 <= dicom_index < len(dicom_files):
        raise ValueError(f'invalid dicom_index: {dicom_index} (outside of the range of available DICOM files)')
    
    #read in a single dicom file
    reader = sitk.ImageFileReader()
    reader.SetFileName(dicom_files[dicom_index])
    reader.ReadImageInformation()

    #extract gender
    gender = (reader.GetMetaData('0010|0040').strip() if reader.HasMetaDataKey('0010|0040') else None)

    #extract age
    age = (reader.GetMetaData('0010|1010').strip() if reader.HasMetaDataKey('0010|1010') else None)
    if age.endswith('Y') and age[:-1].isdigit():
        age = int(age[:-1])
    else:
        age = None
    
    #extract ethnic group
    ethnic_group = (reader.GetMetaData('0010|2160').strip() if reader.HasMetaDataKey('0010|2160') else None)

    #extract height (metres)
    height = (reader.GetMetaData('0010|1020').strip() if reader.HasMetaDataKey('0010|1020') else None)
    try:
        height = float(height) if height else None
    except ValueError:
        height = None

    #extract weight (kg)
    weight = (reader.GetMetaData('0010|1030').strip() if reader.HasMetaDataKey('0010|1030') else None)
    try:
        weight = float(weight) if weight else None
    except ValueError:
        weight = None
        
    #get the metadata
    patient = os.path.basename(os.path.dirname(ct_directory))
    exam = os.path.basename(ct_directory)
    metadata = {'patient': patient,
                'exam': exam,
                'series_id': series_ids[series_id_index],
                'gender': gender,
                'age': age,
                'ethnic_group': ethnic_group,
                'height_m': height,
                'weight_kg': weight}
    
    return pd.DataFrame([metadata])

# load_ct_patient_metadata(ct_directory= "sample_data_images\patient_001\exam_1",
#                          series_id_index= 0,
#                          dicom_index= 0)


# * __extract intensity metadata__
def load_ct_intensity_metadata(ct_directory, **kwargs):
    
    """
    Reconstruct a 3D CT volume and calculate its intensity statistics.

    Extracts rescale slope, intercept, and units from a selected DICOM file
    and calculates descriptive statistics (minimum, maximum, mean, median,
    and standard deviation) from the reconstructed CT volume.

    Parameters
    ----------
    ct_directory : str
        Path to the directory containing the DICOM files.
    **kwargs
        Optional arguments:
        - series_id_index (int, default=0): Index of the DICOM series to load.
        - dicom_index (int, default=0): Index of the DICOM file used to
          extract rescale metadata.

    Returns
    -------
    pd.DataFrame
        Single-row DataFrame containing patient and exam identifiers,
        series ID, rescale slope, intercept, units, and CT intensity statistics.
    """
    
    #chck directory
    if not os.path.isdir(ct_directory):
        raise FileNotFoundError(f'CT directory not found: {ct_directory}')
        
    #chck available DICOM series'
    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(ct_directory)
    if not series_ids:
        raise ValueError('no DICOM series found in the directory')
        
    #select a DICOM series by index (default=0, usually only single series present)
    series_id_index = kwargs.get('series_id_index', 0)
    if isinstance(series_id_index, bool) or not isinstance(series_id_index, int):
        raise TypeError(f'series_id_index must be an integer ({type(series_id_index)} given)')
    if not 0 <= series_id_index < len(series_ids):
        raise ValueError(f'invalid series_id_index: {series_id_index} (outside of the range of available DICOM series)')
    if len(series_ids) > 1:
        print(f'multiple DICOM series found in the directory ({len(series_ids)}), series ID index {series_id_index} selected')

    #get the DICOM filenames in correct slice order (based on metadata)
    dicom_files = reader.GetGDCMSeriesFileNames(ct_directory, series_ids[series_id_index])
    if not dicom_files:
        raise ValueError('no DICOM files found in the selected series')

    #read in the DICOM files    
    reader.SetFileNames(dicom_files)

    #reconstruct 3D CT volume
    try:
        ct_image = reader.Execute()
    except RuntimeError as e:
        raise RuntimeError(f'Failed to reconstruct CT volume: {e}') from e
        
    #chck the reconstructed 3D image
    if ct_image.GetDimension() != 3 or ct_image.GetNumberOfPixels() == 0: #missing dimesions or an empty array
        raise ValueError('Invalid or empty CT volume')

    #convert to NumPy array
    ct_array = sitk.GetArrayFromImage(ct_image)
    
    #extract rescale metadata from the selected DICOM file (default= 0)
    dicom_index = kwargs.get('dicom_index', 0)
    if isinstance(dicom_index, bool) or not isinstance(dicom_index, int):
        raise TypeError(f'dicom_index must be an integer ({type(dicom_index)} given)')
    if not 0 <= dicom_index < len(dicom_files):
        raise ValueError(f'invalid dicom_index: {dicom_index} (outside of the range of available DICOM files)')
    dicom_reader = sitk.ImageFileReader()
    dicom_reader.SetFileName(dicom_files[dicom_index])
    dicom_reader.ReadImageInformation()

    def get_dicom_value(tag):
        return (dicom_reader.GetMetaData(tag).strip() if dicom_reader.HasMetaDataKey(tag) else None)

    slope = get_dicom_value('0028|1053')
    intercept = get_dicom_value('0028|1052')
    units = get_dicom_value('0028|1054')

    slope = float(slope) if slope is not None else None
    intercept = float(intercept) if intercept is not None else None


    #get the metadata
    patient = os.path.basename(os.path.dirname(ct_directory))
    exam = os.path.basename(ct_directory)
    min_intensity= np.min(ct_array)
    max_intensity= np.max(ct_array)
    mean_intensity= np.mean(ct_array)
    median_intensity= np.median(ct_array)
    std_intensity= np.std(ct_array)
    metadata = {'patient': patient,
                'exam': exam,
                'series_id': series_ids[series_id_index],
                'rescale_slope': slope,
                'rescale_intercept': intercept,
                'rescale_units': units,
                'min_intensity': min_intensity,
                'max_intensity': max_intensity,
                'mean_intensity': mean_intensity,
                'median_intensity': median_intensity,
                'std_intensity': std_intensity}
    
    return pd.DataFrame([metadata])

# load_ct_intensity_metadata(ct_directory= "sample_data_images\patient_001\exam_1",
#                            series_id_index= 0)


# * __HU histogram__
def hu_histogram(ct_array, **kwargs):
    
    """
    Plot a histogram of CT voxel intensities.

    Parameters
    ----------
    ct_array : np.ndarray
        Non-empty 3D NumPy array containing CT voxel intensities.
    **kwargs
        Optional plotting arguments:
        - log (bool, default=False): Display voxel counts on a logarithmic scale.
        - color (str, default='#151B54'): Histogram bar color.
        - bins (int, default=30): Number of histogram bins.

    Returns
    -------
    fig : matplotlib.figure.Figure
        Histogram figure.
    ax : matplotlib.axes.Axes
        Histogram axes.
    """
    
    if not isinstance(ct_array, np.ndarray):
        raise TypeError('input must be a NumPy array')
    if ct_array.ndim != 3 or ct_array.size == 0:
        raise ValueError('input must be a non-empty 3D array')

    fig, ax= plt.subplots()

    log= kwargs.get('log', False)
    color= kwargs.get('color', '#151B54')
    bins= kwargs.get('bins', 30)

    #validate plotting parameters
    if not isinstance(log, bool):
        raise TypeError('log must be a boolean')
    if isinstance(bins, bool) or not isinstance(bins, int) or bins <= 0:
        raise ValueError('bins must be a positive integer')

    ax.hist(ct_array.ravel(),
            bins= bins,
            color= color,
            log= log,
            edgecolor= 'white',
            linewidth= 0.66)

    ax.set_xlabel('Intensity (HU)', weight= 'bold')
    ax.set_ylabel('Voxel count', weight= 'bold')
    ax.set_title('CT Intensity Histogram', weight= 'bold')

    return fig, ax

# hu_histogram(ct_array)
