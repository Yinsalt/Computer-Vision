# Computer Vision from the ground up

Code for a YouTube tutorial series on deep learning and computer vision in PyTorch.

Every part is one self-contained script. The series starts with a small MLP on MNIST and gets a bit harder with each step: first classification, then autoencoders and VAEs, later residual networks, U-Nets and GANs.

Videos: TODO link

## Idea

Each script adds one or two new things on top of the previous one, and nothing else. If you go through them in order, you never have to deal with a dataset, an architecture and a training trick that are all new at the same time.

There is no shared utils module on purpose. Each file contains everything it needs: data loading, model, training loop, evaluation. That means some code repeats, but you can open any single file and read it from top to bottom.

## Part 1: Classification

| # | File | Dataset | What is new |
|---|------|---------|-------------|
| 01 | `classification_01_MNIST.py` | MNIST | MLP, training loop, evaluation loop, cosine LR schedule |
| 02 | `classification_02_FMNIST.py` | Fashion-MNIST | first CNN: convolutions, max pooling, dropout |
| 03 | `classification_03_CIFAR10.py` | CIFAR-10 | color images, conv blocks with BatchNorm, data augmentation, global average pooling, weight decay |
| 04 | `classification_04_SVHN.py` | SVHN | real-world photos, Dropout2d, OneCycleLR stepped per batch |
| 05 | `classification_05_GTSRB.py` | GTSRB | 43 classes, images of different sizes, class imbalance handled with a weighted loss |

## Part 2: Autoencoders and VAEs

From here on the model no longer predicts a label. It learns to compress an image and rebuild it, and later to produce new images. All parts in this section use the same dataset of 64×64 cat faces, so the only thing that changes from one part to the next is the model and the loss.

| # | File | Dataset | What is new |
|---|------|---------|-------------|
| 06 | `generative_06_AutoEncoder.py` | Cat faces | custom `Dataset` for a folder of images, encoder and decoder, bottleneck, upsampling + conv instead of transposed conv, reconstruction loss, train/validation split, saving the best checkpoint, mixed precision |
| 07 | `generative_07_naive_VAE.py` | Cat faces | the encoder predicts a distribution (mean and log-variance), reparameterization trick, KL divergence, ELBO, sampling new images from the prior |
| 08 | `generative_08_gmm_VAE.py` | Cat faces | why the naive VAE gives blurry samples, and what helps: residual blocks, perceptual loss (LPIPS), KL warm-up, sampling temperature, fitting a Gaussian mixture to the latent codes and sampling from it, latent interpolation |

## Roadmap

Planned, not in the repo yet. Order and scope may still change.

- VQ-VAE: a discrete latent space with a learned codebook
- ResNet: residual connections in depth, a small ResNet for classification
- U-Net: encoder-decoder with skip connections, segmentation
- GANs: generator and discriminator, adversarial training

Diffusion models, Vision Transformers (ViT) and masked autoencoders (MAE) are not part of this series. They get their own playlist.

## Setup

You need Python 3 and PyTorch with torchvision.

```bash
pip install torch torchvision scipy matplotlib pillow
```

For a CUDA build of PyTorch, use the install command from [pytorch.org](https://pytorch.org/get-started/locally/).

Extra packages for single parts:

- **SVHN (04)** needs `scipy`, because torchvision reads the dataset from `.mat` files.
- **Part 08** needs `lpips` for the perceptual loss and `scikit-learn` for the Gaussian mixture.

```bash
pip install lpips scikit-learn
```

## Datasets

| Dataset | Used in | Content | Images | Download |
|---------|---------|---------|--------|----------|
| [MNIST](http://yann.lecun.com/exdb/mnist/) | 01 | handwritten digits, 10 classes, 28×28 grayscale | 60,000 train / 10,000 test | automatic (torchvision) |
| [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) | 02 | clothing items from Zalando, 10 classes, 28×28 grayscale | 60,000 train / 10,000 test | automatic (torchvision) |
| [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) | 03 | everyday objects and animals, 10 classes, 32×32 color | 50,000 train / 10,000 test | automatic (torchvision) |
| [SVHN](http://ufldl.stanford.edu/housenumbers/) | 04 | house numbers from Google Street View, digits 0–9, 32×32 color | 73,257 train / 26,032 test | automatic (torchvision) |
| [GTSRB](https://benchmark.ini.rub.de/) | 05 | German traffic signs, 43 classes, color, different sizes | torchvision `train` / `test` split | automatic (torchvision) |
| [Cat faces 64×64](https://www.kaggle.com/datasets/spandan2/cats-faces-64x64-for-generative-models) | 06, 07, 08 | cropped cat faces, no labels, 64×64 color | all images, 10 % held out for validation | by hand (Kaggle) |

SVHN also has an `extra` split with more than 500,000 easier images. It is not used here.

All datasets end up in `./data`. The torchvision datasets are downloaded on the first run of the script that uses them.

The cat faces have to be downloaded once by hand. The easiest way is the Kaggle CLI, which needs a Kaggle account and an API token (see the [Kaggle API docs](https://github.com/Kaggle/kaggle-api)):

```bash
pip install kaggle
kaggle datasets download -d spandan2/cats-faces-64x64-for-generative-models -p data/cats --unzip
```

The scripts search `./data/cats` recursively for `.jpg`, `.jpeg` and `.png` files, so the folder structure inside does not matter.

## Running

Start every script from the repository root:

```bash
python classification_01_MNIST.py
```

All paths (`./data`, `./outputs`) are relative to the directory you start the script from. The scripts use the GPU if one is available and fall back to the CPU otherwise. Parts 01 and 02 are fine on a CPU, from 03 on a GPU saves a lot of time, and for Part 2 a GPU is strongly recommended. On a GPU, Part 2 trains in bfloat16 mixed precision.

What you get:

- **Classification:** loss and accuracy for train and test, printed once per epoch.
- **Autoencoders and VAEs:** train and validation loss once per epoch (for the VAEs split into reconstruction and KL term). The best checkpoint is saved to `./outputs`. After training, the script plots reconstructions and, from Part 07 on, generated samples. Part 08 also saves all plots as PNG files to `./outputs`.

The plots open with `plt.show()`, so you need a display. On a headless machine, switch matplotlib to a non-interactive backend or save the figures instead.

## Notes

- Hyperparameters are constants at the top of each file or right above the training loop. Change them and see what happens, that is the point.
- The scripts are written to be read, not to reach the best possible accuracy or image quality.
- In Part 1 the test split is used for evaluation after every epoch. For a tutorial that is fine, for real work you would hold out a separate validation set. Part 2 does exactly that: 10 % of the images are held out as a validation set and used to pick the best checkpoint.
