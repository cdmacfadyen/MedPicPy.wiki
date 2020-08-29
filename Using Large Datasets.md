# Loading Datasets That Don't Fit in Memory
Often medical imaging datasets are large, in the 10's or 100's of GB's. MedPicPy can 
use Numpy's [memmap](https://numpy.org/doc/stable/reference/generated/numpy.memmap.html) to store the arrays on disk and only read them in 
to memory when they are needed. This allows datasets that are larger than the machine's 
memory to be used. Most MedPicPy functions have a `use_memory_mapping` optional argument 
that can be set to `True` whenever this functionality is desired, and then the 
resulting arrays can be used just like any other. This does slow down the 
data loading process so it should only be used when needed. 

## TensorFlow
When you pass a memory mapped array to TensorFlow it still 
allocates memory for the array, defeating the purpose of the memory 
mapping. You need to create a generator to pass to 
the model.fit() function call. A basic example is:
```python
def data_generator(x, y):
    i = 0
    while True:
        i += 1
        if i == x.shape[0]:
            i = 0
        yield (np.expand_dims(x[i], axis=0), y[i])

gen = data_generator(x, y)
model_history = model.fit(gen,
    epochs=10,
    steps_per_epoch=x.shape[0])
```
The np.expand dims call is there because TensorFlow 
expects an extra dimension for the batch size, alternatively 
the generator could return batches like so:

```python
BATCH_SIZE = 16
def data_generator(x, y):
    i = 0
    while True:
        i += BATCH_SIZE
        if i == x.shape[0] // BATCH_SIZE:
            i = 0
        yield x[i : i+BATCH_SIZE], y[i : i+BATCH_SIZE])

gen = data_generator(x, y)
model_history = model.fit(gen,
    epochs=10,
    steps_per_epoch=x.shape[0] // BATCH_SIZE)
```

## PyTorch
I am not very experienced with PyTorch so this is subject to 
change but it seems as though you can easily cast the memory 
mapped arrays to tensors in the training loop as and when they are needed, 
which would look something like:
```python 
for epoch in range(2):  # loop over the dataset multiple times
    running_loss = 0.0
    for i in range(0, memory_mapped_array.shape[0]):
        x = memory_mapped_array[i]
        x = torch.Tensor(x)
        x = x.unsqueeze(0)  # add a batch dimension
        y = torch.empty(1, dtype=torch.long).random_(1) # make a random target
# get the inputs; data is a list of [inputs, labels]

        # zero the parameter gradients
        optimizer.zero_grad()

        # forward + backward + optimize
        outputs = net(x)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()

```