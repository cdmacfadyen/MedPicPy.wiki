# MedPicPy Wiki
MedPicPy is a library designed to abstract over 
reading in medical imaging data, which can have varying file 
formats and dataset structures. There is a toy example 
below and several examples of how MedPicPy can be used 
on real datasets in the sidebar. The MedPicPy config module 
provides some optional functionality that will probably 
be desired for any machine learning projects (e.g. feature scaling).


## Basic Usage
Generally for a machine learning dataset the 
metadata about the image will be stored in a csv, in the 
directory structure, or a combination of those two things. 
This package has functions for obtaining paths to 
images by searching a dataset for paths containing 
certain strings (e.g. "CT" or "DX"). These paths can
then be passed into a MedPicPy image loading function
which takes the paths and returns the image data in 
numpy format, ready to be used in a machine learning model. 
See the examples in the sidebar for more information or 
the [API Reference](https://cdmacfadyen.github.io/MedPicPy/) for detailed 
documentation.

## Simple Example
Assuming a dataset structured like so:
```
data/
    metadata.csv
    patient-001/
        DX/
            scan.dcm
        MR/
            t1.dcm
            flair.dcm
    patient-002/
        DX/
            scan.dcm
        MR/
            t1.dcm
            flair.dcm
```
Say you want to create an array containing 
the flair scan for each patient, and that 
the metadata has a column containing each patient id. 
MedPicPy has functions to search for paths which contain 
the patient ids and any extra filters (in this case "flair").
These paths can be passed into a general image loading function
which can read many common medical imaging file types. 
```python
import MedPicPy as med
import pandas as pd

metadata = pd.read_csv("data/metadata.csv")
patient_ids = metadata["patient_ids"]
filters = ["flair"] # a list because there can be multiple filters

image_paths = med.get_paths_from_ids(
    "data/",
    patient_ids,
    filters
)
print(image_paths)
# ["data/patient-001/MR/flair.dcm", "data/patient-002/MR/flair.dcm"]

slice_output_shape = (128, 128) # whatever size of image the model expects
slices_to_take = range(60, 100) # extract the middle part of the scan

images = med.load_series_from_paths(
    image_paths, 
    slice_output_shape,
    slices_to_take
)
print(images.shape)
# (2, 40, 128, 128)
```
## FAQs
This section will be updated when there are some 
frequently asked questions.
