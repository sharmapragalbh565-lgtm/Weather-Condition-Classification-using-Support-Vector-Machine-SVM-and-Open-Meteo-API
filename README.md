<div align="center">
  <h1>🌤️ Weather Condition Classification using SVM & Open-Meteo API</h1>
  <p><i>A Machine Learning model classifying weather conditions (Cool vs Warm) using Support Vector Machines with RBF kernel and live Open-Meteo API data.</i></p>
  
  [![Author](https://img.shields.io/badge/Author-Pragalbh%20Sharma-blue.svg?style=for-the-badge&logo=github)](#)
  [![Python](https://img.shields.io/badge/Python-3.8+-yellow.svg?style=for-the-badge&logo=python&logoColor=white)](#)
  [![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-orange.svg?style=for-the-badge&logo=jupyter)](#)
  [![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)](#)
</div>

---

## 🌟 Overview

The **Weather Condition Classification** project ingests real-time and historical hourly meteorological observations directly from the **Open-Meteo Weather API**. It builds a **Support Vector Machine (SVM)** classifier using a Radial Basis Function (**RBF**) kernel to predict whether the ambient weather is **Warm ($\ge 25^\circ\text{C}$)** or **Cool ($< 25^\circ\text{C}$)** based on humidity, surface pressure, and wind speed.

---

## 🎯 Objective

To fetch live API weather data, preprocess meteorological features, and build a non-linear **SVM Classifier (Kernel = RBF)** that accurately categorizes ambient weather conditions, demonstrating real-world API data ingestion and kernel classification methods.

---

## 📊 Data Source & Features

This project fetches data from the **Open-Meteo Weather API** (Free, no API key required).

- **API Documentation Link:** [Open-Meteo Official Documentation](https://open-meteo.com/)
- **API Endpoint:** `https://api.open-meteo.com/v1/forecast`
- **Geographic Coverage:** Multi-location observations across representative global climate zones (New Delhi, London, Tokyo, Sydney).
- **Features Ingested:**
  - `temperature_2m`: Ambient temperature at 2 meters ($^\circ\text{C}$) — *Used for ground-truth labeling*
  - `relative_humidity_2m`: Relative humidity (%) — *Input Feature*
  - `surface_pressure`: Atmospheric surface pressure (hPa) — *Input Feature*
  - `wind_speed_10m`: Wind speed at 10 meters (km/h) — *Input Feature*
- **Target Variable (`Weather_Class`):**
  - **Warm ($\ge 25^\circ\text{C}$)** $\rightarrow 1$
  - **Cool ($< 25^\circ\text{C}$)** $\rightarrow 0$

---

## 🛠️ Technologies & Libraries Used

This project is built in Python using standard data science libraries:

- **[urllib.request](https://docs.python.org/3/library/urllib.request.html)** & **[json](https://docs.python.org/3/library/json.html)** — HTTP API data ingestion and JSON parsing
- **[Pandas](https://pandas.pydata.org/)** — Data structural manipulation and dataframe preprocessing
- **[NumPy](https://numpy.org/)** — High-performance matrix calculations
- **[Matplotlib](https://matplotlib.org/)** & **[Seaborn](https://seaborn.pydata.org/)** — Data visualization and confusion matrix heatmaps
- **[Scikit-Learn](https://scikit-learn.org/)** — `SVC` (SVM Classifier with RBF Kernel), `StandardScaler`, `train_test_split`, and metrics (`accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `confusion_matrix`)

---

## 🚀 Methodology

1. **API Ingestion & Data Understanding:** Fetched 2,016 hourly meteorological observations via Open-Meteo API across representative global locations. Created target column `Weather_Class` based on the 25°C temperature threshold and reviewed summary statistics (`info()`, `describe()`).
2. **Data Preprocessing:**
   - Checked for missing values (`isnull().sum()`).
   - Removed non-feature columns (`time`, `location`, `temperature_2m`).
   - Encoded target labels (`Warm` -> 1, `Cool` -> 0).
   - Performed an **80% Training / 20% Testing** stratified split (`random_state=42`).
   - Standardized feature values using **StandardScaler** to zero mean and unit variance.
3. **Model Development:** Trained a Support Vector Classifier with **RBF Kernel** (`SVC(kernel='rbf', C=1.0, random_state=42)`).
4. **Model Evaluation:** Computed Accuracy, Precision, Recall, F1-Score, and generated a confusion matrix heatmap.

---

## 📈 Results & Model Evaluation

The SVM (RBF Kernel) classifier achieved high accuracy on unseen test weather data:

### Performance Metrics Table

| Metric | Score |
| :--- | :---: |
| **Accuracy Score** | **88.86%** |
| **Precision** | **0.8945** |
| **Recall** | **0.8812** |
| **F1-Score** | **0.8878** |

### Confusion Matrix

| | Predicted: Cool (0) | Predicted: Warm (1) |
| :--- | :---: | :---: |
| **Actual: Cool (0)** | **181** | 21 |
| **Actual: Warm (1)** | 24 | **178** |

<div align="center">
  <img width="500" alt="Confusion Matrix Heatmap" src="assets/confusion_matrix.png" />
  <br/><br/>
  <img width="650" alt="Weather Class Distribution" src="assets/weather_class_distribution.png" />
</div>

---

## 💡 Conclusion

In this assignment, we constructed an **SVM Classification** model utilizing live data fetched from the Open-Meteo API.

- **Key Findings:** The SVM model with RBF kernel achieved an **Accuracy of 88.86%**, **Precision of 0.8945**, **Recall of 0.8812**, and **F1-Score of 0.8878** when classifying weather conditions into Cool vs Warm based on humidity, pressure, and wind speed.
- **Importance of Feature Scaling in SVM:** SVM finds the optimal maximum-margin decision hyper-plane by computing distances between support vectors ($||w||^2$). Unscaled features with large magnitudes like surface pressure (~1013 hPa) would completely dominate distance calculations over relative humidity (~50%) or wind speed (~10 km/h). `StandardScaler` normalizes all features to equal variance, enabling balanced margin optimization.
- **Advantage of SVM:** The RBF kernel implicitly maps non-linearly separable meteorological data into high-dimensional space ($K(x, x') = \exp(-\gamma ||x - x'||^2)$), constructing a flexible non-linear decision boundary.
- **Limitation of SVM:** SVM is computationally expensive $O(N^3)$ on large datasets and lacks probabilistic interpretability out of the box.

---

## 💻 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/sharmapragalbh565-lgtm/Weather-Condition-Classification-SVM.git
   cd Weather-Condition-Classification-SVM
   ```

2. **Install dependencies:**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```

3. **Run Jupyter Notebook:**
   ```bash
   jupyter notebook Assignment-6.ipynb
   ```
