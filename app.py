# Save as app_pretrained_model.py
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

st.set_page_config(page_title="Diabetes Prediction App", layout="wide")


# Loading Dataset

df = pd.read_csv("diabetes_012_health_indicators_BRFSS2015.csv")  # full dataset for charts & inputs


# Load Pre-trained Model

rf = joblib.load("rf_diabetes_model.pkl", mmap_mode='r')

column_labels = {
    "HighBP": "High Blood Pressure",
    "HighChol": "High Cholesterol",
    "CholCheck": "Cholesterol Checked",
    "BMI": "Body Mass Index",
    "Smoker": "Smoker",
    "Stroke": "Stroke History",
    "HeartDiseaseorAttack": "Heart Disease or Attack",
    "PhysActivity": "Physically Active",
    "Fruits": "Eat Fruits",
    "Veggies": "Eat Vegetables",
    "HvyAlcoholConsump": "Heavy Alcohol Consumption",
    "AnyHealthcare": "Has Healthcare",
    "NoDocbcCost": "No Doctor Due to Cost",
    "GenHlth": "General Health",
    "MentHlth": "Mental Health (Days Poor)",
    "PhysHlth": "Physical Health (Days Poor)",
    "DiffWalk": "Difficulty Walking",
    "Sex": "Gender (Male/Female)",
    "Age": "Age",
    "Education": "Education Level",
    "Income": "Income Level"
}



column_info = {
    "Diabetes_012": "Diabetes Status (0 = No Diabetes, 1 = Prediabetes, 2 = Diabetes) [Model reference]",
    "HighBP": "High Blood Pressure (0 = No High BP, 1 = High BP)",
    "HighChol": "High Cholesterol (0 = No High Cholesterol, 1 = High Cholesterol)",
    "CholCheck": "Cholesterol Checked in last 5 years (0 = No, 1 = Yes)",
    "BMI": "Body Mass Index (numeric)",
    "Smoker": "Smoker (Have you smoked at least 100 cigarettes in your entire life? 0 = No, 1 = Yes)",
    "Stroke": "Stroke History (Ever told you had a stroke? 0 = No, 1 = Yes)",
    "HeartDiseaseorAttack": "Heart Disease or Attack (CHD or MI: 0 = No, 1 = Yes)",
    "PhysActivity": "Physically Active in past 30 days (0 = No, 1 = Yes)",
    "Fruits": "Consume Fruit 1 or more times per day (0 = No, 1 = Yes)",
    "Veggies": "Consume Vegetables 1 or more times per day (0 = No, 1 = Yes)",
    "HvyAlcoholConsump": "Heavy Alcohol Consumption (0 = No, 1 = Yes)",
    "AnyHealthcare": "Has Healthcare (0 = No, 1 = Yes)",
    "NoDocbcCost": "No Doctor Due to Cost (0 = No, 1 = Yes)",
    "GenHlth": "General Health (1=Excellent, 2=Very Good, 3=Good, 4=Fair, 5=Poor)",
    "MentHlth": "Mental Health (Number of days poor in last 30 days, 0-30)",
    "PhysHlth": "Physical Health (Number of days poor in last 30 days, 0-30)",
    "DiffWalk": "Difficulty Walking (0 = No, 1 = Yes)",
    "Sex": "Gender (0 = Female, 1 = Male)",
    "Age": "1 = 18-24, 2 = 25-29, 3 = 30-34, 4 = 35-39, 5 = 40-44, 6 = 45-49, 7 = 50-54, 8 = 55-59, 9 = 60-64, 10 = 65-69, 11 = 70-74, 12 = 75-79, 13 = 80 or olderr",
    "Education": """Education Level (1=Never attended school or only kindergarten, 
                     2=Grades 1-8, 3=Grades 9-11, 4=Grade 12 or GED, 
                     5=College 1-3 years, 6=College 4+ years)""",
    "Income": """Income Level (1 = < $10,000, 2 = $10-14,999, 3 = $15-19,999, 
                4 = $20-24,999, 5 = $25-34,999, 6 = $35-49,999, 
                7 = $50-74,999, 8 = >= $75,000)"""
}



st.sidebar.title("Checkout More pages given below")
page = st.sidebar.selectbox("Go to", [
    "Problem Definition & Understanding",
    "Data Collection & Cleaning",
    "Data Analysis & Charts",
    "Results & Insights",
    "Predict Your Diabetes Status"
])

if page == "Problem Definition & Understanding":
    st.title("Problem Definition & Understanding")
    st.write("""
    **Objective:** Predict Diabetes Status (0 = No Diabetes, 1 = Prediabetes, 2 = Diabetes)  
    **Goal:** Analyze risk factors and provide predictions based on health data.
    """)
    st.image("problem_statement_analysis.jpg", caption="Diabetes Analysis", use_container_width=True)


elif page == "Data Collection & Cleaning":
    st.title("Data Collection & Cleaning")
    st.write("Dataset Overview:")
    st.dataframe(df.head())
    st.write("Summary Statistics:")
    st.write(df.describe())
    st.write("Missing Values Check:")
    st.write(df.isnull().sum())


elif page == "Data Analysis & Charts":
    st.title("Data Analysis & Charts")
    
    st.write("### Class Distribution")
    fig, ax = plt.subplots(figsize=(6,4))
    sns.countplot(x="Diabetes_012", data=df, palette=["#4CAF50","#FFC107","#F44336"], ax=ax)
    ax.set_xlabel("0=No, 1=Prediabetes, 2=Diabetes")
    ax.set_ylabel("Count")
    st.pyplot(fig)
    
    st.write("**Analysis:** The dataset is heavily imbalanced. Most samples belong to 'No Diabetes', with very few in 'Prediabetes' and 'Diabetes' categories. So, i have generteted data for minority class using SMOTE.")

    features = ["BMI", "Age", "GenHlth", "MentHlth", "PhysActivity"]
    
    st.write("### Boxplots")
    fig, axes = plt.subplots(2, 3, figsize=(10,6))
    for i, col in enumerate(features):
        sns.boxplot(x="Diabetes_012", y=col, data=df, palette="Set2", ax=axes[i//3, i%3])
        axes[i//3, i%3].set_title(f"{col} vs Diabetes")
    plt.tight_layout()
    st.pyplot(fig)
    
    st.write("**Analysis:**")
    st.write("- BMI tends to increase with diabetes severity.")
    st.write("- Older age groups show higher risk of prediabetes and diabetes.")
    st.write("- Poorer general health (GenHlth) and more mental health issues (MentHlth) correlate with higher diabetes incidence.")
    st.write("- People reporting physical activity less frequently have slightly higher diabetes prevalence.")

    st.write("### Histograms")
    fig, axes = plt.subplots(2, 3, figsize=(10,6))
    for i, col in enumerate(features):
        sns.histplot(data=df, x=col, hue="Diabetes_012", bins=30, palette="Set1", kde=False, ax=axes[i//3, i%3])
        axes[i//3, i%3].set_title(f"{col} Distribution by Diabetes")
    plt.tight_layout()
    st.pyplot(fig)
    
    st.write("**Analysis:**")
    st.write("- Distribution of BMI shows that higher BMI values are more frequent in diabetic patients.")
    st.write("- Age distribution confirms that older adults have higher diabetes prevalence.")
    st.write("- Mental health and physical health poor days are more concentrated in the diabetic group.")

    st.write("### Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10,5))
    sns.heatmap(df[features + ["Diabetes_012"]].corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
    st.pyplot(fig)
    
    st.write("**Analysis:**")
    st.write("- BMI and Age show positive correlation with Diabetes_012.")
    st.write("- Physical activity has a negative correlation, indicating it is protective.")
    st.write("- General health, mental health, and physical health are moderately correlated with diabetes.")


# Page 4: Results & Insights

# -----------------------------
# Page 4: Results & Insights
# -----------------------------
elif page == "Results & Insights":
    st.title("Results & Insights")
    
    st.markdown(
        "<p style='color:#4CAF50; font-weight:bold;'>"
        "✔ Random Forest model is pre-trained for instant predictions."
        "</p>", unsafe_allow_html=True
    )
    
    st.markdown(
        "<p style='color:#2196F3; font-weight:bold;'>"
        "✔ Top features influencing diabetes risk: BMI, Age, General Health (GenHlth), Mental Health (MentHlth), Physical Activity (PhysActivity)."
        "</p>", unsafe_allow_html=True
    )
    
    st.markdown(
        "<p style='color:#FF5722; font-weight:bold;'>"
        "✔ EDA shows that higher BMI, poor general health, and less physical activity correlate with higher diabetes risk."
        "</p>", unsafe_allow_html=True
    )

    st.markdown(
        "<p style='color:#9C27B0; font-weight:bold;'>"
        "✔ Dataset imbalance observed: No Diabetes >> Diabetes >> Prediabetes. Consider balancing techniques (SMOTE) for training models."
        "</p>", unsafe_allow_html=True
    )

    st.markdown(
        "<p style='color:#607D8B; font-weight:bold;'>"
        "✔ Users should focus on high-priority features for prevention and lifestyle changes."
        "</p>", unsafe_allow_html=True
    )



# Page 5: Predict Your Diabetes Status

elif page == "Predict Your Diabetes Status":
    st.title("Predict Your Diabetes Status")
    st.write("Fill in your health data to predict Diabetes status: 0 = No, 1 = Yes for binary questions")

    input_data = {}
    binary_map = {"No": 0, "Yes": 1}
    gender_map = {"Female": 0, "Male": 1}

    for col in df.drop("Diabetes_012", axis=1).columns:
        readable_name = column_labels.get(col, col)   
        detailed_info = column_info.get(col, "")     

        
        st.markdown(f"<span style='color:blue'>{detailed_info}</span>", unsafe_allow_html=True)

        
        if col not in ["Sex", "Education", "Income", "GenHlth", "Age", "BMI", "MentHlth", "PhysHlth"]:
            selected = st.selectbox(readable_name, options=["No", "Yes"], index=int(df[col].median()))
            input_data[col] = binary_map[selected]

       
        elif col == "Sex":
            selected = st.selectbox(readable_name, options=["Female", "Male"], index=int(df[col].median()))
            input_data[col] = gender_map[selected]

       
        elif col in ["Education", "Income", "GenHlth", "Age"]:
            selected = st.selectbox(readable_name, options=sorted(df[col].unique()), index=int(df[col].median()))
            input_data[col] = int(selected)  # must be integer

        
        else:
            input_data[col] = st.number_input(readable_name,
                                              min_value=float(df[col].min()),
                                              max_value=float(df[col].max()),
                                              value=float(df[col].median()))

    # Prediction
    if st.button("Predict", key="predict_button"):
        input_df = pd.DataFrame([input_data])
        prediction = rf.predict(input_df)[0]
        prediction_map = {0: "No Diabetes", 1: "Prediabetes", 2: "Diabetes"}

    
        if prediction == 0:
            st.success(f"Predicted Diabetes Status: {prediction_map[prediction]}")
        elif prediction == 1:
            st.warning(f"Predicted Diabetes Status: {prediction_map[prediction]}")
        else:
            st.error(f"Predicted Diabetes Status: {prediction_map[prediction]}")

    # Top features influencing prediction
        st.subheader("Top Features Influencing Prediction")
        importances = pd.Series(rf.feature_importances_,
                            index=df.drop("Diabetes_012", axis=1).columns).sort_values(ascending=False)
        st.bar_chart(importances.head(10))




    

    st.subheader("Top Features Influencing Prediction --> more priority topics one should be carefull of atleast")
    st.subheader("Keep Your BMI in check")
    importances = pd.Series(rf.feature_importances_, index=df.drop("Diabetes_012", axis=1).columns).sort_values(ascending=False)
    st.bar_chart(importances.head(10))
