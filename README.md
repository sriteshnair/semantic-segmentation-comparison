# Human Silhouette Segmentation: Architectural Comparison

This repository implements and compares three neural network architectures for semantic silhouette segmentation on the Tiktok dance sequence dataset: a naive baseline (`SimpleConv`), an encoder-decoder bottleneck network (`HourGlass`), and a structural `UNet` utilizing skip connections.

## Project Structure

* **`train.py`**: Coordinates data loading and optimization loops to train the baseline `SimpleConv` architecture.
* **`train_hourglass.py`**: Coordinates data loading and optimization loops to train the `HourGlass` architecture.
* **`train_unet.py`**: Coordinates data loading and optimization loops to train the `UNet` architecture.
* **`predict.py`**: Loads the trained model, samples random examples from the test split, and saves comparative validation graphics.
* **`model/config.py`**: Centralizes operational settings, dataset directories, and training parameters such as learning rate and batch size.
* **`model/dataset.py`**: Implements the custom PyTorch dataset to handle image and target mask parsing.
* **`model/network.py`**: Declares structural layers for all three neural network architectures.
