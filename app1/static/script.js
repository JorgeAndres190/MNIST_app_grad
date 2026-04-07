const loadImageButton = document.getElementById("load-image-button");
const predictButton = document.getElementById("predict-button");
const autoRunButton = document.getElementById("auto-run-button");
const imageIndexElement = document.getElementById("image-index");
const trueLabelElement = document.getElementById("true-label");
const predictionElement = document.getElementById("prediction");
const resultElement = document.getElementById("result");
const faceElement = document.getElementById("face");
const statusElement = document.getElementById("status");
const canvas = document.getElementById("mnist-canvas");
const context = canvas.getContext("2d");
const networkVisual = document.getElementById("network-visual");

let currentSample = null;
let isAutoRunning = false;

function drawImage(pixelRows) {
	const imageData = context.createImageData(28, 28);

	for (let rowIndex = 0; rowIndex < pixelRows.length; rowIndex += 1) {
		const pixelRow = pixelRows[rowIndex];

		for (let columnIndex = 0; columnIndex < pixelRow.length; columnIndex += 1) {
			const pixelValue = Math.max(0, Math.min(255, Math.round(pixelRow[columnIndex] * 255)));
			const pixelOffset = (rowIndex * 28 + columnIndex) * 4;

			imageData.data[pixelOffset] = pixelValue;
			imageData.data[pixelOffset + 1] = pixelValue;
			imageData.data[pixelOffset + 2] = pixelValue;
			imageData.data[pixelOffset + 3] = 255;
		}
	}

	context.putImageData(imageData, 0, 0);
}

function wait(ms) {
	return new Promise((resolve) => {
		setTimeout(resolve, ms);
	});
}

async function loadRandomImage() {
	loadImageButton.disabled = true;
	predictButton.disabled = true;
	statusElement.textContent = "Loading random digit...";

	try {
		const response = await fetch("/random-image");

		if (!response.ok) {
			throw new Error(`Request failed with status ${response.status}`);
		}

		const payload = await response.json();
		drawImage(payload.image);
		currentSample = payload;
		imageIndexElement.textContent = `Index: ${payload.index}`;
		trueLabelElement.textContent = `True Label: ${payload.label}`;
		predictionElement.textContent = "Prediction: -";
		resultElement.textContent = "Result: waiting";
		faceElement.textContent = ":|";
		faceElement.classList.remove("correct", "incorrect");
		networkVisual.classList.remove("active");
		statusElement.textContent = "Image loaded. Click Run Prediction.";
		predictButton.disabled = false;
	} catch (error) {
		currentSample = null;
		imageIndexElement.textContent = "Index: -";
		trueLabelElement.textContent = "True Label: -";
		predictionElement.textContent = "Prediction: -";
		resultElement.textContent = "Result: waiting";
		faceElement.textContent = ":|";
		faceElement.classList.remove("correct", "incorrect");
		networkVisual.classList.remove("active");
		statusElement.textContent = "Unable to load a random image right now.";
		console.error(error);
	} finally {
		loadImageButton.disabled = false;
	}
}

async function runPrediction() {
	if (!currentSample) {
		statusElement.textContent = "Load an image first.";
		return null;
	}

	predictButton.disabled = true;
	loadImageButton.disabled = true;
	networkVisual.classList.remove("active");
	void networkVisual.offsetWidth;
	networkVisual.classList.add("active");
	statusElement.textContent = "Running the image through the network...";

	try {
		const response = await fetch(`/predict?index=${currentSample.index}`);

		if (!response.ok) {
			throw new Error(`Request failed with status ${response.status}`);
		}

		const payload = await response.json();
		predictionElement.textContent = `Prediction: ${payload.prediction}`;

		const isCorrect = Number(payload.prediction) === Number(currentSample.label);
		if (isCorrect) {
			resultElement.textContent = "Result: correct";
			faceElement.textContent = ":)";
			faceElement.classList.add("correct");
			faceElement.classList.remove("incorrect");
			statusElement.textContent = "Prediction matches the true label.";
		} else {
			resultElement.textContent = "Result: incorrect";
			faceElement.textContent = ":(";
			faceElement.classList.add("incorrect");
			faceElement.classList.remove("correct");
			statusElement.textContent = `Model predicted ${payload.prediction}, true label is ${currentSample.label}.`;
		}
		return isCorrect;
	} catch (error) {
		resultElement.textContent = "Result: failed";
		faceElement.textContent = ":|";
		faceElement.classList.remove("correct", "incorrect");
		statusElement.textContent = "Prediction request failed.";
		console.error(error);
		return null;
	} finally {
		predictButton.disabled = false;
		loadImageButton.disabled = false;
	}
}

async function startAutoRun() {
	if (isAutoRunning) {
		return;
	}

	isAutoRunning = true;
	autoRunButton.disabled = true;
	autoRunButton.textContent = "Running...";
	statusElement.textContent = "Auto run started.";

	while (isAutoRunning) {
		await loadRandomImage();

		if (!currentSample) {
			statusElement.textContent = "Auto run stopped because image loading failed.";
			break;
		}

		const isCorrect = await runPrediction();
		if (isCorrect === false) {
			statusElement.textContent = `Paused on incorrect prediction at index ${currentSample.index}.`;
			break;
		}

		if (isCorrect === null) {
			statusElement.textContent = "Auto run stopped because prediction failed.";
			break;
		}

		await wait(350);
	}

	isAutoRunning = false;
	autoRunButton.disabled = false;
	autoRunButton.textContent = "Resume Auto Run";
}

loadImageButton.addEventListener("click", loadRandomImage);
predictButton.addEventListener("click", runPrediction);
autoRunButton.addEventListener("click", startAutoRun);
