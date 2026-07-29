import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os # Import the os module

# Load the model committed by the pipeline (sits next to this file)
model_path = os.path.join(os.path.dirname(__file__), "best_model_v1.joblib")
model = joblib.load(model_path)

st.title("Prediction App")
st.write("""
This application predicts the likelihood of a customer purchasing a wellness tourism package.
Enter the sensor and configuration data below to get a prediction.
""")



# Create two columns for input
col1, col2 = st.columns(2)

with col1:
    st.subheader("📋 Customer Demographics")

    age = st.number_input("Age", min_value=18, max_value=100, value=35, step=1)

    type_of_contact = st.selectbox(
        "Type of Contact",
        options=["Self Enquiry", "Company Invited"]
    )

    city_tier = st.selectbox(
        "City Tier",
        options=[1, 2, 3],
        help="Tier 1: Metro cities, Tier 2: Mid-sized cities, Tier 3: Smaller cities"
    )

    occupation = st.selectbox(
        "Occupation",
        options=["Salaried", "Small Business", "Free Lancer", "Large Business"]
    )

    gender = st.selectbox("Gender", options=["Male", "Female"])

    marital_status = st.selectbox(
        "Marital Status",
        options=["Single", "Married", "Divorced", "Unmarried"]
    )

    designation = st.selectbox(
        "Designation",
        options=["Executive", "Manager", "Senior Manager", "AVP", "VP"]
    )

    monthly_income = st.number_input(
        "Monthly Income (₹)",
        min_value=0.0,
        max_value=200000.0,
        value=25000.0,
        step=1000.0
    )

with col2:
    st.subheader("🎯 Customer Interaction & Preferences")

    duration_of_pitch = st.number_input(
        "Duration of Pitch (minutes)",
        min_value=0.0,
        max_value=60.0,
        value=15.0,
        step=0.5
    )

    number_of_persons_visiting = st.number_input(
        "Number of Persons Visiting",
        min_value=1,
        max_value=10,
        value=2,
        step=1
    )

    number_of_followups = st.number_input(
        "Number of Follow-ups",
        min_value=0.0,
        max_value=10.0,
        value=3.0,
        step=1.0
    )

    product_pitched = st.selectbox(
        "Product Pitched",
        options=["Basic", "Standard", "Deluxe", "Super Deluxe", "King"]
    )

    preferred_property_star = st.selectbox(
        "Preferred Property Star Rating",
        options=[3.0, 4.0, 5.0]
    )

    number_of_trips = st.number_input(
        "Number of Trips (per year)",
        min_value=0.0,
        max_value=20.0,
        value=3.0,
        step=1.0
    )

    passport = st.selectbox("Has Passport?", options=["Yes", "No"])

    pitch_satisfaction_score = st.slider(
        "Pitch Satisfaction Score",
        min_value=1,
        max_value=5,
        value=3,
        step=1
    )

    own_car = st.selectbox("Owns Car?", options=["Yes", "No"])

    number_of_children_visiting = st.number_input(
        "Number of Children Visiting",
        min_value=0.0,
        max_value=5.0,
        value=0.0,
        step=1.0
    )

# Convert Yes/No to 0/1 for 'Passport' and 'OwnCar' (identified as numerical features)
passport_val = 1 if passport == "Yes" else 0
own_car_val = 1 if own_car == "Yes" else 0

# Prepare input data with raw categorical feature values
# The model's pipeline will handle one-hot encoding and scaling
input_data = pd.DataFrame([{    
    'Age': age,
    'TypeofContact': type_of_contact, # Pass raw string
    'CityTier': city_tier,
    'DurationOfPitch': duration_of_pitch,
    'Occupation': occupation,         # Pass raw string
    'Gender': gender,                 # Pass raw string
    'NumberOfPersonVisiting': number_of_persons_visiting,
    'NumberOfFollowups': number_of_followups,
    'ProductPitched': product_pitched, # Pass raw string
    'PreferredPropertyStar': preferred_property_star,
    'MaritalStatus': marital_status,   # Pass raw string
    'NumberOfTrips': number_of_trips,
    'Passport': passport_val,          # Numerical, already converted
    'PitchSatisfactionScore': pitch_satisfaction_score,
    'OwnCar': own_car_val,             # Numerical, already converted
    'NumberOfChildrenVisiting': number_of_children_visiting,
    'Designation': designation,        # Pass raw string
    'MonthlyIncome': monthly_income
}])

# Predict button
st.markdown("---")
if st.button("🔮 Predict Purchase Likelihood", use_container_width=True):
    if model is not None:
        try:
            # Make prediction
            prediction = model.predict(input_data)[0]
            prediction_proba = model.predict_proba(input_data)[0]

            # Display results
            st.markdown("### 📊 Prediction Results")

            if prediction == 1:
                st.markdown(
                    f'<div class="prediction-box success-box">'
                    f'<h2 style="color: #155724;">✅ High Likelihood of Purchase!</h2>'
                    f'<p style="font-size: 18px;">This customer is <b>likely to purchase</b> the Wellness Tourism Package.</p>'
                    f'<p style="font-size: 16px;">Confidence: <b>{prediction_proba[1]*100:.2f}%</b></p>'
                    f'</div>',
                    unsafe_allow_html=True
                )
                st.success("💡 **Recommendation:** Prioritize follow-up with this customer!")
            else:
                st.markdown(
                    f'<div class="prediction-box warning-box">'
                    f'<h2 style="color: #856404;">⚠️ Low Likelihood of Purchase</h2>'
                    f'<p style="font-size: 18px;">This customer is <b>unlikely to purchase</b> the Wellness Tourism Package.</p>'
                    f'<p style="font-size: 16px;">Confidence: <b>{prediction_proba[0]*100:.2f}%</b></p>'
                    f'</div>',
                    unsafe_allow_html=True
                )
                st.info("💡 **Recommendation:** Consider alternative packages or additional engagement strategies.")

            # Show probability breakdown
            col_prob1, col_prob2 = st.columns(2)
            with col_prob1:
                st.metric("Probability of No Purchase", f"{prediction_proba[0]*100:.2f}%")
            with col_prob2:
                st.metric("Probability of Purchase", f"{prediction_proba[1]*100:.2f}%")

        except Exception as e:
            st.error(f"Error making prediction: {e}")
    else:
        st.error("Model not loaded. Please check the model repository.")
