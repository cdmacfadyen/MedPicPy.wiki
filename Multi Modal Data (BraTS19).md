## Multi-Modal Segmentation using the BraTS19 Dataset
This example will show how to read in multimodal MR 
data in the .nii.gz format and how to combine these 
scans into one multi-modal dataset that could be 
used in a 3D or 2D CNN. 

The metadata for this dataset is stored in a csv 
so first we read that in to memory and get the list 
of patient ids.

```python
csv = "brats_2019/MICCAI_BraTS_2019_Data_Training/survival_data.csv"
metadata = pd.read_csv(csv)
ids = metadata["BraTS19ID"]
```

With that data we can use the get_paths_for_ids function that 
takes all of these ids and searches directories for paths 
that contain them. This funciton optionally takes filters on the 
returned paths. This can be used to get an array of paths 
for each modality we want to read in. If we look at the 
data the image names contain one of "flair", "t1", "t1ce" or 
"t2" and these are the different modalities. 

```python
# the path to the dataset
data_path = "brats_2019/MICCAI_BraTS_2019_Data_Training/HGG"
# the modalities (t1. so it is distinct from t1ce)
filters =["flair", "t1ce","t1.", "t2"]

# wrap the function in a list comprehension to do it for each modality
paths_for_modalities = [
    med.get_paths_from_ids(
    data_path,
    ids,
    path_filters=[modality]
) for modality in filters]

# wrap the function in a list comprehension to do it for each modality
# load scans from paths takes the paths, image shape and 
# which slices to take from the scan. 
# in this example we cut out slices 60 to 80, so 20 slices
images = [
    med.load_series_from_paths(paths, (128, 128), range(60, 80))
    for paths in paths_for_modalities
]

for i in range(0, len(images)):
    print("{} shape: {}".format(filters[i], images[i].shape))
# (259, 20, 128, 128)
```
We fed the array we got from the paths function straight 
into load_series_from_paths which gives us 
4 arrays, one for each modality. MedPicPy 
provides a stack_modalities function which takes
these arrays and stacks them on top of 
each other to create one multimodal array.

```python
multi_modal = med.stack_modalities(images)
print("multimodal shape: ", multi_modal.shape)
# (259, 20, 128, 128, 4)
```

The masks for segmentation can be read in with the same process. 
```python
mask_paths = med.get_paths_from_ids(
    data_path,
    ids,
    path_filters=["seg"]
)

masks = med.load_series_from_paths(
    mask_paths,
    (128, 128),
    range(60, 80)
)

print("masks shape: ", masks.shape)
# (259, 20, 128, 128)
```

This data could be fed into e.g. a network using 
keras Conv3D layers. I assume pytorch provides something similar. 

### Conversion from 3D scan to 2D
If you want to use this data in something like a 2D 
U-Net you would want to flatten the first two dimensions 
like so: 
```python
flat_multi_modal = multi_modal.reshape(-1, *multi_modal.shape[2:])
flat_masks = masks.reshape(-1, *masks.shape[2:])
print("multi modal shape: ", flat_multi_modal.shape)
# (5180, 128, 128, 4)
print("mask shape: ", flat_masks.shape)
# (5180, 128, 128)
```
For more info on how that works see the docs for [numpy.reshape](https://numpy.org/doc/stable/reference/generated/numpy.reshape.html).

### Full script
This is the full unbroken script for reference.

```python
csv = "brats_2019/MICCAI_BraTS_2019_Data_Training/survival_data.csv"
metadata = pd.read_csv(csv)
ids = metadata["BraTS19ID"]

data_path = "brats_2019/MICCAI_BraTS_2019_Data_Training/HGG"
filters =["flair", "t1ce","t1.", "t2"]

paths_for_modalities = [
    med.get_paths_from_ids(
    data_path,
    ids,
    path_filters=[modality]
) for modality in filters]

images = [
    med.load_series_from_paths(paths, (128, 128), range(60, 80))
    for paths in paths_for_modalities
]

for i in range(0, len(images)):
    print("{} shape: {}".format(filters[i], images[i].shape))
# (259, 20, 128, 128)

multi_modal = med.stack_modalities(images)
print("multimodal shape: ", multi_modal.shape)
# (259, 20, 128, 128, 4)

mask_paths = med.get_paths_from_ids(
    data_path,
    ids,
    path_filters=["seg"]
)

masks = med.load_series_from_paths(
    mask_paths,
    (128, 128),
    range(60, 80)
)

print("masks shape: ", masks.shape)
# (259, 20, 128, 128)
```