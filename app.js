const predictionForm = document.querySelector("#prediction-form");
const predictButton = predictionForm.querySelector("button[type='submit']");
const formError = document.querySelector("#form-error");
const resultPanel = document.querySelector("#result-panel");
const scoreNumber = document.querySelector("#score-number");
const scoreBar = document.querySelector("#score-bar");
const resultMessage = document.querySelector("#result-message");
const resetButton = document.querySelector("#reset-result");
const menuToggle = document.querySelector(".menu-toggle");
const primaryNav = document.querySelector("#primary-nav");

predictionForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  formError.hidden = true;
  resultPanel.hidden = true;
  predictButton.disabled = true;
  predictButton.querySelector(".button-label").textContent = "Running quantum simulation…";

  const formData = new FormData(predictionForm);
  const features = Object.fromEntries(
    [...formData.entries()].map(([key, value]) => [key, Number(value)]),
  );

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(features),
    });
    const result = await response.json();

    if (!response.ok) {
      throw new Error(result.error || "The prediction could not be completed.");
    }

    const percentage = Math.round(result.score * 100);
    scoreNumber.textContent = `${percentage}/100`;
    scoreBar.style.width = `${percentage}%`;
    resultMessage.textContent = `${result.output}. This is an illustrative software output, not a medical assessment.`;
    resultPanel.hidden = false;
    resultPanel.scrollIntoView({ behavior: "smooth", block: "nearest" });
  } catch (error) {
    formError.textContent = error instanceof Error
      ? error.message
      : "Unable to reach the local prediction service. Check that the app is running and try again.";
    formError.hidden = false;
  } finally {
    predictButton.disabled = false;
    predictButton.querySelector(".button-label").textContent = "Run hybrid prediction";
  }
});

resetButton.addEventListener("click", () => {
  resultPanel.hidden = true;
  predictionForm.querySelector("input").focus();
});

menuToggle.addEventListener("click", () => {
  const isExpanded = menuToggle.getAttribute("aria-expanded") === "true";
  menuToggle.setAttribute("aria-expanded", String(!isExpanded));
  menuToggle.setAttribute("aria-label", isExpanded ? "Open menu" : "Close menu");
  primaryNav.classList.toggle("is-open", !isExpanded);
});

primaryNav.addEventListener("click", (event) => {
  if (event.target.closest("a")) {
    menuToggle.setAttribute("aria-expanded", "false");
    menuToggle.setAttribute("aria-label", "Open menu");
    primaryNav.classList.remove("is-open");
  }
});

document.querySelector("#current-year").textContent = new Date().getFullYear();
