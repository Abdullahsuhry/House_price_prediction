// Configuration - Update this to match your backend URL
const API_BASE = 'http://localhost:5000'; // Change if your backend runs on different port

// DOM Elements
const predictionForm = document.getElementById('predictionForm');
const predictBtn = document.getElementById('predictBtn');
const errorMessage = document.getElementById('errorMessage');
const predictionResult = document.getElementById('predictionResult');
const loadingSpinner = document.getElementById('loadingSpinner');
const welcomeMessage = document.getElementById('welcomeMessage');

// Price formatter
const formatCurrency = (amount) => {
    return new Intl.NumberFormat('en-US', {
        style: 'currency',
        currency: 'USD',
        maximumFractionDigits: 0
    }).format(amount);
};

// Show loading state
const showLoading = () => {
    loadingSpinner.style.display = 'flex';
    predictionResult.style.display = 'none';
    welcomeMessage.style.display = 'none';
    errorMessage.style.display = 'none';
    predictBtn.disabled = true;
    predictBtn.textContent = 'Predicting...';
};

// Hide loading state
const hideLoading = () => {
    loadingSpinner.style.display = 'none';
    predictBtn.disabled = false;
    predictBtn.textContent = 'Predict Price';
};

// Show error message
const showError = (message) => {
    errorMessage.textContent = `❌ ${message}`;
    errorMessage.style.display = 'block';
    predictionResult.style.display = 'none';
    welcomeMessage.style.display = 'none';
};

// Show prediction result
const showPrediction = (data) => {
    document.getElementById('predictedPrice').textContent = formatCurrency(data.predicted_price);
    document.getElementById('rfPrediction').textContent = formatCurrency(data.random_forest_prediction);
    document.getElementById('gbrPrediction').textContent = formatCurrency(data.gradient_boosting_prediction);
    
    const confidenceElement = document.getElementById('confidence');
    confidenceElement.textContent = `Confidence: ${data.confidence}`;
    confidenceElement.className = `confidence ${data.confidence}`;
    
    predictionResult.style.display = 'block';
    welcomeMessage.style.display = 'none';
    errorMessage.style.display = 'none';
};

// Form submission handler
predictionForm.addEventListener('submit', async (e) => {
    e.preventDefault();
    
    // Get form data
    const formData = new FormData(predictionForm);
    const data = {};
    formData.forEach((value, key) => {
        // Convert numeric fields to numbers
        data[key] = isNaN(value) ? value : Number(value);
    });

    showLoading();

    try {
        const response = await fetch(`${API_BASE}/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(data)
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.error || 'Prediction failed');
        }

        showPrediction(result);
    } catch (error) {
        console.error('Prediction error:', error);
        if (error.message.includes('Failed to fetch')) {
            showError('Cannot connect to the server. Make sure the backend is running on ' + API_BASE);
        } else {
            showError(error.message);
        }
    } finally {
        hideLoading();
    }
});

// Input validation
const numberInputs = document.querySelectorAll('input[type="number"]');
numberInputs.forEach(input => {
    input.addEventListener('input', (e) => {
        const min = parseFloat(e.target.min);
        const max = parseFloat(e.target.max);
        const value = parseFloat(e.target.value);

        if (value < min) {
            e.target.value = min;
        } else if (value > max) {
            e.target.value = max;
        }
    });
});

// Add some interactive features
document.addEventListener('DOMContentLoaded', () => {
    // Add input animations
    const inputs = document.querySelectorAll('input, select');
    inputs.forEach(input => {
        input.addEventListener('focus', () => {
            input.parentElement.style.transform = 'translateY(-2px)';
        });
        
        input.addEventListener('blur', () => {
            input.parentElement.style.transform = 'translateY(0)';
        });
    });

    // Add keyboard shortcut (Ctrl + Enter to submit)
    document.addEventListener('keydown', (e) => {
        if (e.ctrlKey && e.key === 'Enter') {
            predictionForm.dispatchEvent(new Event('submit'));
        }
    });

    // Test backend connection on load
    checkBackendConnection();
});

// Check if backend is running
async function checkBackendConnection() {
    try {
        const response = await fetch(`${API_BASE}/health`);
        if (response.ok) {
            console.log('Backend connection successful');
        } else {
            console.warn('Backend health check failed');
        }
    } catch (error) {
        console.warn('Backend is not reachable:', error.message);
    }
}