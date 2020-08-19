# Wiki
This is the MedPicPy wiki. Check out the examples in the sidebar. 

MedPicPy is a library designed to abstract over 
reading in medical imaging data, which can have varying file 
formats and dataset structures. 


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

## FAQs
This section will be updated when there are some 
frequently asked questions.
