# Portfolio-
# Image Classifier project : 
Comprehensive Deep Learning Project: Cat Breed Classification using a Custom CNN
1. Project Overview & Objectives
This project focuses on building, training, and evaluating a Convolutional Neural Network (CNN) entirely from scratch using PyTorch. The primary objective is to accurately classify 12 distinct cat breeds from a subset of the Oxford-IIIT Pet dataset.

Beyond simply training a model, this project serves as an experimental framework to conduct hyperparameter tuning. By evaluating multiple configurations of learning rates, dropout probabilities, and batch sizes, the project identifies the optimal settings for this specific architecture and dataset.

2. Environment & Dependencies
The code is designed to be executed within a Google Colab notebook environment.

Hardware: The script is written to be hardware-agnostic, automatically detecting and utilizing a CUDA-enabled GPU if available, or falling back to the CPU if necessary.

Storage: The Google Drive API is utilized to mount the user's drive (/content/drive), allowing for persistent storage of trained model weights.

Core Libraries:

torch and torch.nn for building and training the neural network.

torchvision.datasets and torchvision.transforms for data acquisition and image manipulation.

torch.utils.data for handling dataset batching and splitting (using DataLoader, Subset, and random_split).
+1

pandas for organizing and displaying the final hyperparameter comparison results.
+1

3. Data Acquisition and Preprocessing
Handling the data required significant curation to ensure the model was learning exactly what was intended.

The Dataset and "Option 4 Fix"

The project utilizes the trainval split of the OxfordIIITPet dataset. Originally, this dataset contains 37 different categories of both cats and dogs.
+2

To fulfill the specific requirements of this project, an explicit filtering step ("OPTION 4 FIX: Proper Cats-Only Filtering") was implemented to isolate only the true cat breeds. The dataset was successfully narrowed down to the following 12 breeds:

Abyssinian, Bengal, Birman, Bombay, British Shorthair, Egyptian Mau, Maine Coon, Persian, Ragdoll, Russian Blue, Siamese, and Sphynx.

To manage this newly filtered data, a custom Python class called CatsOnlyDataset was created. This wrapper ensures that the original dataset labels (which spanned from 0 to 36) are cleanly remapped to a continuous 0-11 range for the 12 selected breeds.
+2

Image Transformations and Splitting

Before being fed to the network, all images undergo a strict transformation pipeline:

Resizing: All images are uniformly resized to 128x128 pixels to ensure tensor shape consistency.

Tensor Conversion: Images are transformed into PyTorch tensors.

The filtered dataset of cat images is then divided into two subsets using a fixed manual seed (42) to guarantee repeatable experiments.

Training Set: 80% of the data (950 samples) is used to train the model.
+2

Validation Set: 20% of the data (238 samples) is held back to evaluate the model's performance on unseen images.
+1

4. Model Architecture: SimpleCNN
The classification engine is a custom-built Convolutional Neural Network named SimpleCNN. The architecture is designed with a standard feature-extraction pipeline followed by a classification head.
+1

Feature Extractor (Convolutional Layers):

Layer 1: A 2D Convolutional layer taking 3 input channels (RGB) and outputting 32 channels using a 3x3 kernel with a padding of 1. This is followed by a ReLU activation function and a 2x2 Max Pooling layer to reduce spatial dimensions.
+1

Layer 2: A 2D Convolutional layer taking 32 channels and outputting 64 channels (3x3 kernel, padding=1), followed by ReLU and Max Pooling.

Layer 3: A final 2D Convolutional layer taking 64 channels and outputting 128 channels (3x3 kernel, padding=1), followed by ReLU and Max Pooling.

Global Pooling:
Instead of flattening the spatial dimensions immediately, the network uses an AdaptiveAvgPool2d((1,1)) layer. This ensures the output is always a consistent size before entering the dense layers, regardless of slight variations in prior mathematical operations.

Classifier (Fully Connected Layers):

The output is flattened and passed into a Linear layer that reduces the 128 features down to 256.

After a ReLU activation, a configurable Dropout layer is applied to mitigate overfitting during training.

The final Linear layer reduces the 256 features to 12 output nodes, corresponding directly to the NUM_CLASSES of our cat breeds.

5. Experimental Setup & Hyperparameter Tuning
The training process utilizes the Adam optimizer to update network weights and Cross-Entropy Loss (nn.CrossEntropyLoss) to calculate the error.

To find the most effective training strategy, a custom train_config function was written to automate the testing of different hyperparameter combinations. Three distinct configurations were evaluated:

Configuration 1:

Learning Rate: 0.001 

Dropout Rate: 0.3 

Batch Size: 32 

Epochs: 5 

Configuration 2:

Learning Rate: 0.0001 

Dropout Rate: 0.5 

Batch Size: 32 

Epochs: 5 

Configuration 3:

Learning Rate: 0.001 

Dropout Rate: 0.3 

Batch Size: 64 

Epochs: 6 

6. Results & Performance Analysis
After training all three configurations, the results were tabulated for comparison. The primary metric for success was the highest validation accuracy achieved across the epochs.

Config 1 Performance: Reached a final training accuracy of 0.1347 and a best validation accuracy of 0.1639.
+1

Config 2 Performance: Reached a final training accuracy of 0.0905 and a best validation accuracy of 0.1387.
+1

Config 3 Performance: Reached a final training accuracy of 0.1284 and a best validation accuracy of 0.1471.
+1

Model Selection:
Configuration 1 was selected as the optimal setup because it yielded the highest validation accuracy (0.1639) among the tested group. The state dictionary of this winning model was successfully saved to Google Drive at the path /content/drive/MyDrive/CNN_Project/best_cats_only_cnn.pt so it can be deployed or evaluated later without retraining.
+3

7. Conclusion & Future Work
While the script executed flawlessly and the neural network successfully demonstrated the capacity to learn, the overall predictive accuracy plateaued at approximately 16%.

Given that random guessing across 12 classes would yield an accuracy of ~8.3%, the model is extracting meaningful features, but it is heavily bottlenecked. The SimpleCNN architecture is fundamentally too basic to capture the highly nuanced morphological differences between similar cat breeds (e.g., telling a British Shorthair from a Russian Blue). Furthermore, the limited size of the training set restricts the model's ability to generalize.
+1

Recommended Next Steps to Improve Accuracy:

Transfer Learning: Discard the custom SimpleCNN and utilize state-of-the-art, pre-trained architectures such as ResNet, VGG, or EfficientNet.

Data Augmentation: Implement robust image augmentation within the transforms.Compose pipeline (e.g., random horizontal flips, slight rotations, color jitter) to artificially expand the training dataset and force the model to learn invariant features.

Extended Tuning: Test a wider grid of hyperparameters over a significantly larger number of epochs, potentially implementing learning rate schedulers to help the optimizer converge more effectively.
