# Machine learning labs

Lab exercises from my AI course at university. They start with a perceptron written in plain NumPy and end with a generative network in Keras.

| Lab | Topic | Built with |
|---|---|---|
| 1 | Perceptron from scratch: the AND gate, then 2D and 3D data | NumPy, pandas |
| 2 | The same perceptron on MNIST digits, with confusion matrix, precision, recall and F1 | NumPy, scikit-learn |
| 3 | Neural network with hand-written backpropagation, comparing online and batch training | NumPy |
| 4 | Convolutional network for MNIST digits | TensorFlow, Keras |
| 5 | Convolutional network for CIFAR-10 images with k-fold cross-validation | TensorFlow, Keras |
| 6 | Forecasting PM10 air pollution from sensor data, LSTM against GRU | TensorFlow, Keras |
| 7 | GAN that generates cat images | TensorFlow, Keras |

## Running a lab

```bash
pip install numpy pandas matplotlib scikit-learn tensorflow pillow
python lab1/Zadanie1.py
```

Run the scripts from the main folder. MNIST in lab 4 and CIFAR-10 download by themselves. The data files for labs 2, 6 and 7 are not in the repository.
