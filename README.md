# Fashion-MNIST Image Generation with DCGAN

## Project Overview

This project implements a Deep Convolutional Generative Adversarial Network (DCGAN) to generate synthetic images of clothing items. The model is trained on the popular **Fashion-MNIST** dataset, learning to create novel images that resemble the real-world examples of shirts, trousers, shoes, and other fashion products.

---

## Dataset

The model was trained on the **Fashion-MNIST** dataset, which consists of 60,000 training images and 10,000 testing images of 10 different clothing categories.

**Preprocessing Steps:**
- All images were resized from 28x28 to **64x64 pixels**.
- Pixel values were normalized to a range of `[-1, 1]` using `transforms.Normalize((0.5,), (0.5,))` to match the generator's output activation function (Tanh).

---

## Model Architecture

The DCGAN consists of two core neural networks that are trained simultaneously in a competitive, adversarial process.

### 1. The Generator
The Generator's role is to create realistic-looking images from a random noise vector. It is essentially an inverse-convolutional network.

- **Input:** A random noise vector of shape `(batch_size, 256, 1, 1)`.
- **Architecture:** It uses a series of `ConvTranspose2d` layers to progressively upsample the noise vector into a 64x64 pixel image.
- **Activations:** `ReLU` is used in the hidden layers, and `BatchNorm2d` is applied for training stability. The final output layer uses a `Tanh` activation to scale the image pixels to the range `[-1, 1]`.

### 2. The Discriminator
The Discriminator's role is to act as a binary classifier, determining whether a given image is a real sample from the dataset or a fake one created by the Generator.

- **Input:** A 64x64 pixel grayscale image.
- **Architecture:** It consists of a series of `Conv2d` layers that downsample the image into a single probability score.
- **Activations:** `LeakyReLU(0.2)` is used to prevent vanishing gradients, and `BatchNorm2d` is applied for stability. The final layer uses a `Sigmoid` activation to output a probability between 0 (fake) and 1 (real).

---

## Training Process

The two models were trained in an adversarial manner:
1.  **Train the Discriminator:** The Discriminator is shown a batch of real images and a batch of fake images (from the Generator). Its weights are updated to minimize the Binary Cross-Entropy loss, improving its ability to distinguish real from fake.
2.  **Train the Generator:** The Generator produces a batch of fake images, which are then passed to the Discriminator. The Generator's loss is calculated based on how well it "fooled" the Discriminator. Its weights are then updated to produce even more realistic images in the next iteration.

This cycle is repeated, causing both models to improve over time.

---

## Results and Generated Images

After several epochs of training, the Generator is able to produce recognizable, albeit low-fidelity, images of clothing items from random noise. The image below shows a sample grid of 16 generated images.

<img width="404" height="405" alt="image" src="https://github.com/user-attachments/assets/327b5bd9-f5f3-4c83-a1eb-c6dad2f9349d" />

---

## Challenges and Solutions

A common challenge in GAN training is balancing the learning process between the Generator and the Discriminator.

- **Problem:** During initial training, the **Discriminator's loss decreased rapidly while the Generator's loss increased**. This indicated that the Discriminator was learning much faster than the Generator, leaving the Generator unable to produce images good enough to fool it.
- **Solution:** While adjusting learning rates was attempted, the most effective solution was to **modify the network architectures**. The **Generator was made more complex** (deeper/wider layers) to increase its expressive power, while the **Discriminator's architecture was simplified**. This rebalancing allowed the Generator to catch up, leading to a more stable training process and the successful results shown above.
