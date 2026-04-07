from contextlib import asynccontextmanager

import torch
import torch.nn as nn
from fastapi import FastAPI
from fastapi import HTTPException
from fastapi.staticfiles import StaticFiles
from torchvision import datasets, transforms


def build_model() -> nn.Module:
	return nn.Sequential(
		nn.Flatten(),
		nn.Linear(784, 128),
		nn.ReLU(),
		nn.Linear(128, 64),
		nn.ReLU(),
		nn.Linear(64, 10),
	)


@asynccontextmanager
async def lifespan(app: FastAPI):
	model = build_model()
	state_dict = torch.load("model.pth", map_location=torch.device("cpu"))
	model.load_state_dict(state_dict)
	model.eval()
	app.state.model = model

	mnist_test = datasets.MNIST(
		root="./data",
		train=False,
		download=True,
		transform=transforms.ToTensor(),
	)

	# Materialize the entire test set into memory as tensors.
	app.state.mnist_test_images = torch.stack([image for image, _ in mnist_test])
	app.state.mnist_test_labels = torch.tensor([label for _, label in mnist_test])
	yield


app = FastAPI(lifespan=lifespan)


@app.get("/random-image")
def get_random_image():
	random_index = torch.randint(0, app.state.mnist_test_images.shape[0], (1,)).item()
	image = app.state.mnist_test_images[random_index].squeeze(0)
	label = app.state.mnist_test_labels[random_index].item()
	return {"index": random_index, "image": image.tolist(), "label": label}

@app.get("/predict")
def predict(index: int):
	num_images = app.state.mnist_test_images.shape[0]
	if index < 0 or index >= num_images:
		raise HTTPException(status_code=400, detail=f"index must be between 0 and {num_images - 1}")

	image = app.state.mnist_test_images[index].unsqueeze(0)
	with torch.no_grad():
		logits = app.state.model(image)
		prediction = int(torch.argmax(logits, dim=1).item())

	return {"index": index, "prediction": prediction}

app.mount("/", StaticFiles(directory="static", html=True), name="static")
