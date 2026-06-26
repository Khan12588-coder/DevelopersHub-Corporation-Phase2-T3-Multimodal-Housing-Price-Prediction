# Task 3: Multimodal ML – Housing Price Prediction Using Images + Tabular Data

## 🎯 Objective
The primary aim of this task is to design a multimodal deep learning framework that predicts continuous real estate valuation metrics (housing prices) by fusing heterogeneous feature dimensions: unstructured images (visual inputs) and structured tabular properties.

## 📊 Dataset Structure
- **Tabular Data Features:** `bedrooms` (Integer), `bathrooms` (Integer), `sqft` (Float).
- **Visual Data Features:** Property exterior/interior image files mapped into a 3-channel RGB matrix.
- **Target Variable:** Continuous value representing the predicted housing evaluation price.

## 🛠️ Methodology & Approach
1. **Visual Feature Extraction (CNN Branch):** Leveraged a deep Convolutional Neural Network backbone (`ResNet18`) initialized with ImageNet parameters. Modified the final fully connected classification layer to capture raw spatial spatial-visual embeddings (512 dimensions).
2. **Tabular Deep Architecture (MLP Branch):** Built a multi-layer feedforward network with Dense linear layers and Rectified Linear Unit (`ReLU`) activations to map input numerical vectors into scaled feature arrays.
3. **Late Feature Fusion Head:** Concatenated outputs from both structural branches into a unified fusion layer vector ($512 + 16 = 528$). This is subsequently passed through regression heads to extract final continuous pricing weights.
4. **Interactive Dashboard:** Deployed a highly scalable web layer using **Streamlit** that accepts file uploads alongside custom sliders.

## 🚀 Key Results & Observations
- **Synergistic Valuations:** Models trained solely on tabular data miss architectural condition elements, while models trained solely on images miss exact dimensional scopes. Combining both modalities bridges this gap.
- **Evaluation Criteria Met:** The system architecture is fully integrated to minimize Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE) metrics by evaluating diverse input channels uniformly.

## 💻 How to Run Locally
1. Install the prerequisite modules:
   ```bash
   pip install streamlit torch torchvision pillow pandas numpy