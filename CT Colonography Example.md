## CT Colonography Dataset
This dataset was taken from [the Cancer Imaging Archive](https://wiki.cancerimagingarchive.net/display/Public/CT+COLONOGRAPHY). It is a large dataset so you might want to download a subset of the data. The metadata is contained in three `.xlsx` files so first they should be exported to `.csv` files so they can be easily parsed. The metadata tells us which slices in the CT scans contain polyps (if any). We can use this information along with the `load_specific_slices_from_series` function to load in  these slices for use in a 2D classification model. 

There are a few ways to approach reading in this data since the metadata is spread
across 3 files. This example will look at reading in from just one of them. Say we want to only read in the prone CT scans. 

We can see from the directory 
structure that every patient ID is a directory, and this directory
contains a few other directories for different kinds of scans (modalities). 
This is a common dataset structure (especially with TCIA datasets) and MedPicPy provides a function that takes a list of directories (in this case that would be the patient ids) and finds the paths to the image files within them. 
We can pass a filter on the path that allows us to choose only one modality.

Another thing to be aware of is that DICOM series 
are spread over multiple files, so we need to set
`read_individual_files=False` so we are getting directories 
rather than individual .dcm files.
```python
import matplotlib.pyplot as plt
import pandas as pd

import medpicpy as med

# read in one of the csvs
df = pd.read_csv("colonography/large_polyps.csv")

# find the paths that start with the patient ID's and contain "PRONE"
paths = med.get_paths_from_ids("colonography/CT COLONOGRAPHY/",
    df["TCIA Number"],
    path_filters=["PRONE"],
    read_individual_files=False)

# if you didn't download the full dataset
# you will need to find remove results that don't have scans
missing_paths = [index for index, element in enumerate(paths) if element is None]

# now we can remove those patients from the metadata since we have 
# no scan for them
slices_to_take = df["Slice# polyp Prone"]
slices_to_take = slices_to_take.drop(missing_paths) 
paths = [path for path in paths if path is not None]

# the slices to take from an image are separated by a "/", 
# so we need to split on / and then cast to numeric data type 
slices_to_take = slices_to_take.apply(lambda x : str(x).split("/")) 
slices_to_take = [[int(slice_index) for slice_index in slices] for slices in list(slices_to_take)]

# now we pass this information in to the function 
# along with a desired output shape for each slice
filtered_slices = med.load_specific_slices_from_series(paths,
    (128, 128), 
    slices_to_take)

# display one of the images
fig, ax = plt.subplots()
ax.imshow(filtered_slices[0], cmap="gray")
plt.show()
```

This process could be repeated for the other two csvs, or the csvs could be 
stitched together before reading in the images. The same process could also 
be done to read the supine scans which also have polyp slices provided.

