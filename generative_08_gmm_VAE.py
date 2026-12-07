import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib.pyplot as plt
import lpips
from sklearn.mixture import GaussianMixture
from torch.distributions import Normal
from torch.optim import lr_scheduler
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from PIL import Image


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_PATH = os.path.join(os.getcwd(), "data", "cats")
OUTPUT_PATH = os.path.join(os.getcwd(), "outputs")
MODEL_PATH = os.path.join(OUTPUT_PATH, "cat_vae_best.pt")
IMAGE_SIZE = 64
BATCH_SIZE = 256
EPOCHS = 80
LR = 5e-4
LATENT_DIM = 256
BETA = 1.0
WARMUP_EPOCHS = 10
PERCEPTUAL_WEIGHT = 1.0
TEMPERATURE = 0.7
GMM_COMPONENTS = 10
USE_AMP = DEVICE == "cuda"

train_tf = transforms.Compose([
	transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
	transforms.RandomHorizontalFlip(),
	transforms.ToTensor(),
	transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

eval_tf = transforms.Compose([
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


class ResBlock(nn.Module):
	def __init__(self, ch):
		super().__init__()
		self.block = nn.Sequential(
			nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1, bias=False),
			nn.BatchNorm2d(ch),
			nn.LeakyReLU(0.2, inplace=True),
			nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1, bias=False),
			nn.BatchNorm2d(ch)
		)
		self.act = nn.LeakyReLU(0.2, inplace=True)

	def forward(self, x):
		return self.act(x + self.block(x))


def down_block(in_ch, out_ch):
	return nn.Sequential(
		nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1, bias=False),
		nn.BatchNorm2d(out_ch),
		nn.LeakyReLU(0.2, inplace=True),
		ResBlock(out_ch)
	)


def up_block(in_ch, out_ch):
	return nn.Sequential(
		nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
		nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
		nn.BatchNorm2d(out_ch),
		nn.LeakyReLU(0.2, inplace=True),
		ResBlock(out_ch)
	)


class VariationalAutoEncoder(nn.Module):
	def __init__(self, latent_dim=256):
		super().__init__()
		self.latent_dim = latent_dim
		self.encoder_conv = nn.Sequential(
			down_block(3, 64),
			down_block(64, 128),
			down_block(128, 256),
			down_block(256, 512)
		)
		self.flat_dim = 512 * 4 * 4
		self.fc_mu = nn.Linear(self.flat_dim, latent_dim)
		self.fc_logvar = nn.Linear(self.flat_dim, latent_dim)
		self.fc_dec = nn.Linear(latent_dim, self.flat_dim)
		self.decoder_conv = nn.Sequential(
			up_block(512, 256),
			up_block(256, 128),
			up_block(128, 64),
			up_block(64, 32),
			nn.Conv2d(32, 3, kernel_size=3, stride=1, padding=1),
			nn.Tanh()
		)

	def encode(self, x):
		h = self.encoder_conv(x).flatten(1)
		mu = self.fc_mu(h).float()
		logvar = self.fc_logvar(h).float().clamp(-10.0, 10.0)
		return mu, logvar

	def reparameterize(self, mu, logvar):
		std = torch.exp(0.5 * logvar)
		return Normal(mu, std).rsample()

	def decode(self, z):
		return self.decoder_conv(self.fc_dec(z).view(-1, 512, 4, 4))

	def forward(self, x):
		mu, logvar = self.encode(x)
		z = self.reparameterize(mu, logvar)
		return self.decode(z), mu, logvar


def vae_loss(reconstruction, target, mu, logvar, perceptual, beta=1.0):
	reconstruction, target = reconstruction.float(), target.float()
	pixels = target[0].numel()
	mse = F.mse_loss(reconstruction, target, reduction="sum") / target.size(0)
	p_loss = perceptual(reconstruction, target).mean() * pixels
	recon_loss = mse + PERCEPTUAL_WEIGHT * p_loss
	kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / target.size(0)
	return recon_loss + beta * kl_loss, recon_loss, kl_loss


def train(model, optimizer, dataloader, perceptual, beta=1.0):
	model.train()
	total_loss, total_recon, total_kl, count = 0.0, 0.0, 0.0, 0
	for images in dataloader:
		images = images.to(DEVICE, non_blocking=True)
		optimizer.zero_grad(set_to_none=True)
		with torch.autocast(device_type=DEVICE, dtype=torch.bfloat16, enabled=USE_AMP):
			reconstruction, mu, logvar = model(images)
		loss, recon, kl = vae_loss(reconstruction, images, mu, logvar, perceptual, beta)
		loss.backward()
		optimizer.step()
		bs = len(images)
		total_loss += loss.item() * bs
		total_recon += recon.item() * bs
		total_kl += kl.item() * bs
		count += bs
	return total_loss / count, total_recon / count, total_kl / count


def validate(model, dataloader, perceptual, beta=1.0):
	model.eval()
	total_loss, total_recon, total_kl, count = 0.0, 0.0, 0.0, 0
	with torch.no_grad():
		for images in dataloader:
			images = images.to(DEVICE, non_blocking=True)
			with torch.autocast(device_type=DEVICE, dtype=torch.bfloat16, enabled=USE_AMP):
				reconstruction, mu, logvar = model(images)
			loss, recon, kl = vae_loss(reconstruction, images, mu, logvar, perceptual, beta)
			bs = len(images)
			total_loss += loss.item() * bs
			total_recon += recon.item() * bs
			total_kl += kl.item() * bs
			count += bs
	return total_loss / count, total_recon / count, total_kl / count


def denormalize(images):
	return (images.float() * 0.5 + 0.5).clamp(0, 1).permute(0, 2, 3, 1).cpu()


def plot_row(images, title, filename):
	count = len(images)
	fig, axes = plt.subplots(1, count, figsize=(2 * count, 2.5))
	for ax, image in zip(axes, images):
		ax.imshow(image)
		ax.axis("off")
	axes[0].set_title(title, loc="left")
	plt.tight_layout()
	plt.savefig(os.path.join(OUTPUT_PATH, filename), dpi=150, bbox_inches="tight")
	plt.show()


def show_reconstructions(model, dataset, count=10):
	model.eval()
	indices = torch.randperm(len(dataset))[:count]
	originals = torch.stack([dataset[i] for i in indices]).to(DEVICE)
	with torch.no_grad():
		mu, _ = model.encode(originals)
		reconstructions = model.decode(mu)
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
	plt.savefig(os.path.join(OUTPUT_PATH, "reconstructions.png"), dpi=150, bbox_inches="tight")
	plt.show()


def show_samples(model, count=10, temperature=1.0):
	model.eval()
	with torch.no_grad():
		z = torch.randn(count, model.latent_dim, device=DEVICE) * temperature
		samples = denormalize(model.decode(z))
	plot_row(samples, f"Prior Samples (T={temperature})", f"samples_t{temperature}.png")


def encode_dataset(model, dataset):
	loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
	model.eval()
	mus = []
	with torch.no_grad():
		for images in loader:
			mu, _ = model.encode(images.to(DEVICE, non_blocking=True))
			mus.append(mu.cpu())
	return torch.cat(mus).numpy()


def fit_latent_gmm(model, dataset, components=GMM_COMPONENTS):
	mus = encode_dataset(model, dataset)
	return GaussianMixture(n_components=components, covariance_type="full", random_state=0).fit(mus)


def show_gmm_samples(model, gmm, count=10):
	model.eval()
	z, _ = gmm.sample(count)
	z = torch.from_numpy(z).float()[torch.randperm(count)].to(DEVICE)
	with torch.no_grad():
		samples = denormalize(model.decode(z))
	plot_row(samples, "GMM Samples", "samples_gmm.png")


def show_interpolation(model, dataset, steps=10):
	model.eval()
	idx_a, idx_b = torch.randperm(len(dataset))[:2].tolist()
	images = torch.stack([dataset[idx_a], dataset[idx_b]]).to(DEVICE)
	with torch.no_grad():
		mu, _ = model.encode(images)
		alphas = torch.linspace(0, 1, steps, device=DEVICE).unsqueeze(1)
		z = (1 - alphas) * mu[0] + alphas * mu[1]
		frames = denormalize(model.decode(z))
	plot_row(frames, "Interpolation", "interpolation.png")


if __name__ == "__main__":
	torch.manual_seed(0)
	os.makedirs(OUTPUT_PATH, exist_ok=True)

	train_full = CatDataset(DATA_PATH, transform=train_tf)
	eval_full = CatDataset(DATA_PATH, transform=eval_tf)
	n_val = int(0.1 * len(eval_full))
	indices = torch.randperm(len(eval_full)).tolist()
	train_ds = Subset(train_full, indices[n_val:])
	train_eval_ds = Subset(eval_full, indices[n_val:])
	val_ds = Subset(eval_full, indices[:n_val])

	train_dataloader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
		num_workers=4, pin_memory=True, drop_last=True)
	val_dataloader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
		num_workers=4, pin_memory=True)

	perceptual = lpips.LPIPS(net="vgg", verbose=False).to(DEVICE).eval()
	model = VariationalAutoEncoder(LATENT_DIM).to(DEVICE)
	optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
	scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

	best_val_loss = float("inf")
	for epoch in range(1, EPOCHS + 1):
		beta = BETA * min(1.0, epoch / WARMUP_EPOCHS)
		tr_loss, tr_recon, tr_kl = train(model, optimizer, train_dataloader, perceptual, beta)
		va_loss, va_recon, va_kl = validate(model, val_dataloader, perceptual, BETA)
		scheduler.step()
		print(
			f"Epoch {epoch:3d}/{EPOCHS} | beta {beta:.2f} | "
			f"Train: {tr_loss:.2f} (R: {tr_recon:.2f}, KL: {tr_kl:.2f}) | "
			f"Val: {va_loss:.2f} (R: {va_recon:.2f}, KL: {va_kl:.2f})"
		)
		if epoch >= WARMUP_EPOCHS and va_loss < best_val_loss:
			best_val_loss = va_loss
			torch.save(model.state_dict(), MODEL_PATH)

	model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
	show_reconstructions(model, val_ds)
	show_samples(model, temperature=1.0)
	show_samples(model, temperature=TEMPERATURE)
	gmm = fit_latent_gmm(model, train_eval_ds)
	show_gmm_samples(model, gmm)
	show_interpolation(model, val_ds)
