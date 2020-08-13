Table of Contents
=================

* [mini-MIAS Breast Cancer Classification](#mini-mias-breast-cancer-classification)
    * [Full Script](#full-script)
* [CT Colonography Dataset](#ct-colonography-dataset)

## mini-MIAS Breast Cancer Classification

You can find this dataset at [this link](http://peipa.essex.ac.uk/info/mias.html). It's small ~100Mb so its a good place to get started with medical imaging data. Once you download it the metadata is contained in the README, so open that and copy it into a new file. For this example it has been moved into a file called `data.txt`. 

Import pandas and medpicpy and read the data using pandas.
```python
import medpicpy as med
import pandas as pd

description = pd.read_csv("mini-MIAS/data.txt", header=None, delim_whitespace=True) # delim whitespace because the data is space separated
```
Next we need to format the data so that we can feed it into our csv reading function. Currently the image names in the metadata do not match the actual image names. The lambda function appends ".pgm" to the end of all of the image names in this dataframe. 
```python
description[0] = description[0].apply(lambda x : "{}.pgm".format(x)) # append .pgm to image names
```
Now we can load in all the images with `load_images_from_csv` which takes the dataframe, where the image names are in the dataframe, the path to the image directory, and the desired output shape of each image (which will depend on the model you are using). This loads all of the images in to memory.
```python
images = med.load_images_from_csv(description, 0, "mini-MIAS/", (224, 224))
```
The mini-MIAS data also has class and bounding box information and we can read those in too. First the data needs cleaned. We also resized the images in the last step so we need to move the bounding boxes by the right amount. We know from the metadata that the images were originally 1024 x 1024 so we can find the scale factor by finding our output image size over our input image size.
```python
classes = description[3]
classes = classes.fillna("N")

# convert bounding box data to numeric data type
description[4] = pd.to_numeric(description[4], errors="coerce")
description[5] = pd.to_numeric(description[5], errors="coerce")

x_scale_factor = 224 / 1024
y_scale_factor = 224 / 1024

xs, ys, widths, heights = med.load_bounding_boxes_from_csv(
    description, 
    4, 
    5, 
    6, 
    6, 
    x_scale_factor=x_scale_factor, 
    y_scale_factor=y_scale_factor
)
```
You will probably want to convert your class data to a one-hot array, 
sklearn's [OneHotEncoder](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html#sklearn.preprocessing.OneHotEncoder) is 
useful for this. 
### Full Script
See the full script here with a some simple visualisation code at the end.
```python
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

import medpicpy as med

description = pd.read_csv("mini-MIAS/data.txt", header=None, delim_whitespace=True) # delim whitespace because the data is space separated

description[0] = description[0].apply(lambda x : "{}.pgm".format(x))
array = med.load_images_from_csv(description, 0, "mini-MIAS/", (224, 224))


description[4] = pd.to_numeric(description[4], errors="coerce")
description[5] = pd.to_numeric(description[5], errors="coerce")

classes = description[3]
classes = classes.fillna("N")   # N for normal

x_scale_factor = 224 / 1024
y_scale_factor = 224 / 1024

xs, ys, widths, heights = med.load_bounding_boxes_from_csv(
    description, 
    4, 
    5, 
    6, 
    6, 
    x_scale_factor=x_scale_factor, 
    y_scale_factor=y_scale_factor
)

print(classes)
image = array[0]

fig, ax = plt.subplots()

ax.imshow(image, cmap="gray")
bbox = patches.Circle((xs[0], ys[0]), widths[0],
    linewidth=1,
    edgecolor="r",
    fill=False)

ax.add_patch(bbox)
plt.show()

``` 


## CT Colonography Dataset
This dataset was taken from [the Cancer Imaging Archive](https://wiki.cancerimagingarchive.net/display/Public/CT+COLONOGRAPHY). It is a large dataset so you might want to download a subset of the data. The metadata is contained in three `.xlsx` files so first they should be exported to `.csv` files so they can be easily parsed. The metadata tells us which slices in the CT scans contain polyps (if any). We can use this information along with the `load_specific_slices_from_series` function to load in  these slices for use in a 2D classification model. 

There are a few ways to approach reading in this data since the metadata is spread
across 3 files. This example will look at reading in from just one of them. Say we want to only read in the prone CT scans. 

We can see from the directory 
structure that every patient ID is a directory, and this directory
contains a few other directories for different kinds of scans (modalities). 
This is a common dataset structure (especially with TCIA datasets) and MedPicPy provides a function that takes a list of directories (in this case that would be the patient ids) and finds the paths to the image files within them. 
We can pass a filter on the path that allows us to choose only one modality. 
```python
import matplotlib.pyplot as plt
import pandas as pd

import medpicpy as med

# read in one of the csvs
df = pd.read_csv("colonography/large_polyps.csv")

# find the paths that start with the patient ID's and contain "PRONE"
paths = med.get_paths_from_ids("colonography/CT COLONOGRAPHY/",
    df["TCIA Number"],
    path_filters=["PRONE"])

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

