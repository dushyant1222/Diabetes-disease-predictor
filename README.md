# 🩺 Diabetes Prediction & Analysis App

## Project Overview
This project predicts **diabetes status** based on health indicators and provides **insights from data analysis**. The app also visualizes key trends in the dataset to help understand risk factors. It uses a **pre-trained Random Forest model** for instant predictions.

---

## 🎯 Objective
- Predict diabetes status:
  - `0` → No Diabetes  
  - `1` → Prediabetes  
  - `2` → Diabetes
- Analyze health indicators to identify risk factors.
- Provide interactive visualization and user-friendly insights.

---

## 📊 Dataset
Dataset: **BRFSS 2015 Health Indicators**

- **Samples:** 253,680  
- **Features:** 22 (health indicators, demographics, lifestyle habits)  
- **Key columns:** `HighBP`, `HighChol`, `BMI`, `Smoker`, `Stroke`, `PhysActivity`, `Fruits`, `Veggies`, `GenHlth`, `MentHlth`, `PhysHlth`, `Age`, `Sex`, `Education`, `Income`  

**Class Distribution:**

| Diabetes_012 | Count   | Percentage |
|--------------|---------|------------|
| 0 (No)       | 190,055 | 82.7%      |
| 1 (Prediabetes) | 4,629  | 2.0%       |
| 2 (Diabetes) | 35,097 | 15.3%      |

> The dataset is heavily imbalanced. SMOTE was used to generate samples for minority classes (`1` and `2`) to balance the data for model training.

---

## 🔍 Data Analysis & Insights

### Class Distribution
- Most samples belong to **No Diabetes**, very few in Prediabetes and Diabetes.
- SMOTE was applied to generate balanced data for minority classes.

### Key Observations
- **BMI:** Higher BMI correlates with higher diabetes risk.
- **Age:** Older age groups show higher prevalence.
- **General Health (GenHlth):** Poor general health is associated with diabetes.
- **Mental Health (MentHlth):** More poor mental health days slightly correlate with diabetes.
- **Physical Activity (PhysActivity):** Less physical activity increases risk.
- **Other factors:** High blood pressure, high cholesterol, smoking, and poor diet increase diabetes risk.

Visualizations included:  
- Class distribution bar chart  
- Boxplots & histograms for BMI, Age, GenHlth, MentHlth, PhysActivity by Diabetes status  
- Correlation heatmap of top features  

---

## 🛠 Model Building

- **Algorithm:** Random Forest Classifier  
- **Why Random Forest:** Handles categorical & numerical features, works well with imbalanced data, provides feature importance.  
- **Training:** On SMOTE-balanced dataset for better prediction of minority classes.  
- **Top Features Influencing Prediction:**
  1. BMI  
  2. Age  
  3. GenHlth  
  4. MentHlth  
  5. PhysActivity  

> Feature importance is visualized in the app for user understanding.

---

## 🌐 App Features

1. **Multiple Pages:**
   - Problem Definition & Understanding  
   - Data Collection & Cleaning  
   - Data Analysis & Charts  
   - Results & Insights  
   - Predict Your Diabetes Status  

2. **User Input for Prediction:**
   - Users manually fill health data.
   - Binary, categorical, and numeric inputs.
   - Gender, education, income, age, and health indicators included.

3. **Prediction Output:**
   - Shows predicted diabetes status: No Diabetes, Prediabetes, Diabetes
   - Color-coded output:
     - 🟢 Green → No Diabetes  
     - 🟡 Yellow → Prediabetes  
     - 🔴 Red → Diabetes  

4. **Interactive Visualizations:**
   - Charts with adjustable size.
   - Insights provided below charts with key takeaways.

---

## 🚀 How to Run the App
1. clone the repository
```bash
```

2. create virtual environment

```bash
conda create -n diabetes_model python==3.8 -y
```
3. Activate the environment
``` bash
conda activate diabetes_model
```

4. Install dependencies:
```bash
pip install streamlit pandas matplotlib seaborn scikit-learn joblib imbalanced-learn
```
5. Run the application
```bash
streamlit run app.py
```
