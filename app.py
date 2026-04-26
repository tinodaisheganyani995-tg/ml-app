import streamlit as st
import pickle
import numpy as np
import matplotlib.pyplot as plt

# Load model
model = pickle.load(open("model.pkl", "rb"))

# Page config
st.set_page_config(page_title="AI House Price Predictor", layout="wide")

# Sidebar
st.sidebar.title("🏠 Input Features")

area = st.sidebar.slider("Living Area (sq ft)", 500, 4000, 1500)
bedrooms = st.sidebar.slider("Bedrooms", 1, 6, 3)
bathrooms = st.sidebar.slider("Bathrooms", 1, 4, 2)

# Main UI
st.title("🏠 AI House Price Prediction System")
st.write("A professional ML model trained on synthetic Kaggle-style dataset")

# Prediction
if st.button("Predict Price 💰"):
    input_data = np.array([[area, bedrooms, bathrooms]])
    prediction = model.predict(input_data)

    st.success(f"Estimated Price: ₹{prediction[0]:,.0f}")

    st.subheader("📊 Feature Visualization")

    fig, ax = plt.subplots()
    ax.bar(
        ["Area", "Bedrooms", "Bathrooms"],
        [area, bedrooms, bathrooms]
    )
    st.pyplot(fig)

# Insights Section
st.markdown("---")
st.subheader("📈 Model Insights")

st.write("""
- Larger area increases price significantly 📈  
- More bedrooms moderately increase value 🛏️  
- Bathrooms add comfort value 🚿  
- Model: RandomForestRegressor 🌳  
""")

# Footer
st.markdown("---")
st.caption("Built with Streamlit + Scikit-learn | Portfolio Project")