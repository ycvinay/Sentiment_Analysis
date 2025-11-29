document.addEventListener('DOMContentLoaded', () => {
    const textInput = document.getElementById('textInput');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const resultContainer = document.getElementById('result');
    const sentimentLabel = document.getElementById('sentimentLabel');
    const sentimentIcon = document.getElementById('sentimentIcon');
    const confidenceScore = document.getElementById('confidenceScore');

    analyzeBtn.addEventListener('click', async () => {
        const text = textInput.value.trim();
        if (!text) return;

        // Reset UI
        analyzeBtn.disabled = true;
        analyzeBtn.textContent = 'Analyzing...';
        resultContainer.classList.add('hidden');
        sentimentLabel.className = '';

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ text: text }),
            });

            if (!response.ok) {
                throw new Error('Network response was not ok');
            }

            const data = await response.json();
            displayResult(data);
        } catch (error) {
            console.error('Error:', error);
            alert('An error occurred while analyzing sentiment. Please try again.');
        } finally {
            analyzeBtn.disabled = false;
            analyzeBtn.textContent = 'Analyze Sentiment';
        }
    });

    function displayResult(data) {
        resultContainer.classList.remove('hidden');
        
        const sentiment = data.sentiment;
        const confidence = (data.confidence * 100).toFixed(1) + '%';

        sentimentLabel.textContent = sentiment;
        confidenceScore.textContent = confidence;

        if (sentiment === 'positive') {
            sentimentLabel.classList.add('positive');
            sentimentIcon.textContent = '😊';
        } else {
            sentimentLabel.classList.add('negative');
            sentimentIcon.textContent = '😔';
        }
    }
});
