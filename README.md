# Cat Breed Classifier: CNN from Scratch in PyTorch

A convolutional neural network built and trained from scratch in PyTorch to classify **12 cat breeds** from the Oxford-IIIT Pet dataset. Course project, Hult International Business School (Spring 2026).

## What I did
- **Data**: the Oxford-IIIT Pet dataset has 37 cat and dog breeds. I filtered it to the 12 cat breeds (Abyssinian, Bengal, Birman, Bombay, British Shorthair, Egyptian Mau, Maine Coon, Persian, Ragdoll, Russian Blue, Siamese, Sphynx) with a custom `CatsOnlyDataset` wrapper that remaps the labels to 0 to 11. Images are resized to 128x128 and split 80/20 (950 train / 238 validation) with a fixed seed.
- **Model** (`SimpleCNN`): three Conv2d + ReLU + MaxPool blocks (32, 64, 128 channels), global average pooling, then a 256-unit dense layer with dropout and a 12-class output. Adam optimizer, cross-entropy loss.
- **Experiments**: a small grid over learning rate (1e-3, 1e-4), dropout (0.3, 0.5), and batch size (32, 64). The best checkpoint by validation accuracy is saved.

## Results
| Config | Learning rate | Dropout | Batch | Epochs | Best val. accuracy |
|---|---|---|---|---|---|
| 1 (best) | 1e-3 | 0.3 | 32 | 5 | about 16% |
| 2 | 1e-4 | 0.5 | 32 | 5 | about 14% |
| 3 | 1e-3 | 0.3 | 64 | 6 | about 15% |

Chance is 8.3% for 12 classes, so the network learns something, but not much.

## What I learned
Telling a British Shorthair from a Russian Blue takes fine detail, and 950 training images are not enough for a small CNN trained from scratch to learn it. In a later project ([food-image-classifier](https://github.com/tshaimi/food-image-classifier)), transfer learning with a pre-trained MobileNetV2 solved the same small-data problem: accuracy went from 47% to 88%.

## Run it
Open `cat_breed_cnn.ipynb` in Google Colab (GPU recommended). The dataset downloads automatically through `torchvision`.

**Stack:** Python, PyTorch, torchvision, pandas
