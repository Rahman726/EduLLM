const promptField = document.querySelector("#prompt");
const strategyField = document.querySelector("#strategy");
const generateButton = document.querySelector("#generate");
const outputField = document.querySelector("#output");
const errorField = document.querySelector("#error");

function clearError() {
  errorField.textContent = "";
  errorField.hidden = true;
}

async function loadStatus() {
  try {
    const response = await fetch("/api/status");
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Could not load model status.");
    document.querySelector("#checkpoint").textContent = data.checkpoint;
    document.querySelector("#training-step").textContent = data.training_step;
    document.querySelector("#device").textContent = data.device.toUpperCase();
  } catch (error) {
    document.querySelector("#checkpoint").textContent = "Unavailable";
    errorField.textContent = `Model status error: ${error.message}`;
    errorField.hidden = false;
    generateButton.disabled = true;
  }
}

generateButton.addEventListener("click", async () => {
  clearError();
  generateButton.disabled = true;
  generateButton.textContent = "Generating...";
  try {
    const response = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt: promptField.value, decoding_strategy: strategyField.value })
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "Generation failed.");
    outputField.textContent = data.continuation;
  } catch (error) {
    errorField.textContent = error.message;
    errorField.hidden = false;
  } finally {
    generateButton.disabled = false;
    generateButton.textContent = "Generate";
  }
});

document.querySelector("#clear-input").addEventListener("click", () => {
  promptField.value = "";
  promptField.focus();
  clearError();
});

document.querySelector("#clear-output").addEventListener("click", () => {
  outputField.textContent = "";
  clearError();
});

loadStatus();
