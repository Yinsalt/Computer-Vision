!kaggle datasets download -d spandan2/cats-faces-64x64-for-generative-models -p data/cats --unzip

import os
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms
from PIL import Image


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_PATH = os.path.join(os.getcwd(), "data", "cats")
OUTPUT_PATH = os.path.join(os.getcwd(), "outputs")
MODEL_PATH = os.path.join(OUTPUT_PATH, "cat_autoencoder_best.pt")
IMAGE_SIZE = 128
BATCH_SIZE = 256
EPOCHS = 30
LR = 1e-3
BOTTLENECK = 256
USE_AMP = DEVICE == "cuda"

cat_tf = transforms.Compose([
	transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
	transforms.ToTensor(),
	transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])


class CatDataset(Dataset):
	def __init__(self, root, transform=None):
		extensions = (".jpg", ".jpeg", ".png")
		self.files = sorted(
			os.path.join(folder, file)
			for folder, _, files in os.walk(root)
			for file in files if file.lower().endswith(extensions)
		)
		self.transform = transform

	def __len__(self):
		return len(self.files)

	def __getitem__(self, idx):
		with Image.open(self.files[idx]) as image:
			image = image.convert("RGB")
		return self.transform(image) if self.transform else image


def down_block(in_ch, out_ch):
	return nn.Sequential(
		nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
		nn.BatchNorm2d(out_ch),
		nn.LeakyReLU(0.2, inplace=True)
	)


def up_block(in_ch, out_ch):
	return nn.Sequential(
		nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
		nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
		nn.BatchNorm2d(out_ch),
		nn.LeakyReLU(0.2, inplace=True)
	)


class VanillaAutoEncoder(nn.Module):
	def __init__(self, bottleneck=256):
		super().__init__()
		self.encoder_conv = nn.Sequential(
			down_block(3, 32),
			down_block(32, 64),
			down_block(64, 128),
			down_block(128, 256),
			down_block(256, 256)
		)
		self.flat_dim = 256 * 4 * 4
		self.fc_enc = nn.Linear(self.flat_dim, bottleneck)
		self.fc_dec = nn.Linear(bottleneck, self.flat_dim)
		self.decoder_conv = nn.Sequential(
			up_block(256, 256),
			up_block(256, 128),
			up_block(128, 64),
			up_block(64, 32),
			nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
			nn.Conv2d(32, 3, kernel_size=3, stride=1, padding=1),
			nn.Tanh()
		)

	def encode(self, x):
		return self.fc_enc(self.encoder_conv(x).flatten(1))

	def decode(self, z):
		return self.decoder_conv(self.fc_dec(z).view(-1, 256, 4, 4))

	def forward(self, x):
		return self.decode(self.encode(x))


def train(model, optimizer, loss_fn, dataloader):
	model.train()
	total_loss, count = 0.0, 0
	for images in dataloader:
		images = images.to(DEVICE, non_blocking=True)
		optimizer.zero_grad(set_to_none=True)
		with torch.autocast(device_type=DEVICE, dtype=torch.bfloat16, enabled=USE_AMP):
			reconstruction = model(images)
			loss = loss_fn(reconstruction, images)
		loss.backward()
		optimizer.step()
		total_loss += loss.item() * len(images)
		count += len(images)
	return total_loss / count


def validate(model, loss_fn, dataloader):
	model.eval()
	total_loss, count = 0.0, 0
	with torch.no_grad():
		for images in dataloader:
			images = images.to(DEVICE, non_blocking=True)
			with torch.autocast(device_type=DEVICE, dtype=torch.bfloat16, enabled=USE_AMP):
				reconstruction = model(images)
				loss = loss_fn(reconstruction, images)
			total_loss += loss.item() * len(images)
			count += len(images)
	return total_loss / count


def denormalize(images):
	return (images.float() * 0.5 + 0.5).clamp(0, 1).permute(0, 2, 3, 1).cpu()


def show_reconstructions(model, dataset, count=10):
	model.eval()
	indices = torch.randperm(len(dataset))[:count]
	originals = torch.stack([dataset[i] for i in indices]).to(DEVICE)
	with torch.no_grad():
		reconstructions = model(originals)
	originals = denormalize(originals)
	reconstructions = denormalize(reconstructions)

	fig, axes = plt.subplots(2, count, figsize=(2 * count, 4.5))
	for i in range(count):
		axes[0, i].imshow(originals[i])
		axes[1, i].imshow(reconstructions[i])
		axes[0, i].axis("off")
		axes[1, i].axis("off")
	axes[0, 0].set_title("Original", loc="left")
	axes[1, 0].set_title("Reconstruction", loc="left")
	plt.tight_layout()
	plt.show()


if __name__ == "__main__":
	torch.manual_seed(0)
	os.makedirs(OUTPUT_PATH, exist_ok=True)

	cat_ds = CatDataset(DATA_PATH, transform=cat_tf)
	n_val = int(0.1 * len(cat_ds))
	train_ds, val_ds = random_split(cat_ds, [len(cat_ds) - n_val, n_val])

	train_dataloader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
		num_workers=4, pin_memory=True, drop_last=True)
	val_dataloader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
		num_workers=4, pin_memory=True)

	model = VanillaAutoEncoder(BOTTLENECK).to(DEVICE)
	loss_fn = nn.MSELoss()
	optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
	scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

	best_val_loss = float("inf")
	for epoch in range(1, EPOCHS + 1):
		train_loss = train(model, optimizer, loss_fn, train_dataloader)
		val_loss = validate(model, loss_fn, val_dataloader)
		scheduler.step()
		print(f"Epoch {epoch:3d}/{EPOCHS} | Train-Loss: {train_loss:.4f} | Val-Loss: {val_loss:.4f}")
		if val_loss < best_val_loss:
			best_val_loss = val_loss
			torch.save(model.state_dict(), MODEL_PATH)

	model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
	show_reconstructions(model, val_ds)
