
document.addEventListener("DOMContentLoaded", function () {

    // =====================================
    // 1. GET FORM ELEMENTS
    // =====================================

    const predictionForm = document.getElementById("prediction-form");
    const predictButton = document.getElementById("predict-button");

    if (!predictionForm || !predictButton) {
        return;
    }


    // =====================================
    // 2. FORM SUBMISSION
    // =====================================

    predictionForm.addEventListener("submit", function (event) {

        // Browser's built-in validation
        if (!predictionForm.checkValidity()) {
            event.preventDefault();
            predictionForm.reportValidity();
            return;
        }

        // Prevent duplicate submissions
        if (predictButton.disabled) {
            event.preventDefault();
            return;
        }

        // Disable button
        predictButton.disabled = true;

        // Update button appearance
        predictButton.classList.add("loading");

        // Update button content
        predictButton.innerHTML = `
            <span class="loading-content">
                <span class="spinner"></span>
                Generating Prediction...
            </span>
        `;

    });


    // =====================================
    // 3. RESULT SECTION AUTO SCROLL
    // =====================================

    const resultPanel = document.querySelector(".result-panel");

    if (resultPanel) {

        setTimeout(function () {

            resultPanel.scrollIntoView({
                behavior: "smooth",
                block: "center"
            });

        }, 200);

    }

});
