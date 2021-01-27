# MedPicPy Config Module

## Suppress Errors
Sometimes when working with medical data 
the data is not in the format expected. 
E.g. .dcm files can either be an image file or 
just metadata about a different image. When working with 
very large datasets it can be unfeasible to 
manually remove all of the invalid files 
so MedPicPy provides an option to just skip over 
any files that cause an error. This can be set like 
so:

```python
import medpicpy as med

med.config.suppress_errors = True
```
If this value is set to true, instead of throwing an exception 
MedPicPy will output any error information to a log file so it 
is recommended to use the [logging package](https://docs.python.org/3/howto/logging.html) if this value is set.


## MedPicPy Cache
When the `use_memory_mapping` option is set for 
using larger than memory datasets the Numpy mmap
function call is used. This creates a copy of the 
array on disk, which is the mentioned MedPicPy cache.
By default the cache folder is created 
in the working directory but this can be changed by 
setting the `medpicpy.config.cache_location` like so:

```python
import medpicpy as med

path = "/path/to/different/location/"
med.config.set_cache_location(path)
```


## Feature Scaling
Generally if you want to use data for a machine learning 
application you will want to rescale the data. MedPicPy returns 
the data as a Numpy array so this can be done after the data is loaded 
but also provides an option in the config file 
to rescale the data as it is loaded. To enable 
this:

```python
import medpicpy as med

med.config.rescale = True
```
This will rescale all the images between 0 and 1 
using the minimum and maximum pixel values in 
each image. 