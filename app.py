
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import joblib

# ---------------- LOAD MODEL ----------------

model = joblib.load("models/heart_disease_model.pkl")

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Heart AI | Smart Healthcare",
    page_icon="❤️",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');

.stApp {
    background:
        radial-gradient(circle at 10% 10%, #35101e, transparent 35%),
        radial-gradient(circle at 90% 90%, #171b38, transparent 35%),
        #090b14;
    color: white;
    font-family: 'Inter', sans-serif;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
}

.panel-title {
    color: #ff526f;
    font-size: 24px;
    font-weight: 700;
}

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(90deg, #ff1744, #ff5577);
    color: white;
    border: none;
    border-radius: 12px;
    height: 48px;
    font-weight: bold;
    width: 100%;
}

.stFormSubmitButton > button:hover {
    background: #e60036;
    color: white;
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background-color: #171a29;
    border-radius: 10px;
}

label {
    color: #eeeeF5 !important;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown("## ❤️ Heart AI")
    st.caption("Machine Learning Dashboard")
    st.divider()

    st.markdown("### About Project")
    st.write(
        "A machine learning project that classifies "
        "inputs using the Cleveland Heart Disease dataset."
    )

    st.divider()
    st.write("**Model:** Random Forest")
    st.write("**Dataset:** UCI Heart Disease")
    st.write("**Mode:** Educational Demo")


# ---------------- ANIMATED HERO SECTION ----------------

components.html("""
<!DOCTYPE html>
<html>
<head>
<style>
body {
    margin: 0;
    background: transparent;
    font-family: Arial, sans-serif;
}

.hero {
    display: flex;
    justify-content: space-around;
    align-items: center;
    flex-wrap: wrap;
    min-height: 270px;
    padding: 25px;
    box-sizing: border-box;
    border-radius: 22px;
    border: 1px solid #472536;
    background: linear-gradient(120deg, #24101e, #171a2d);
}

.tag {
    color: #ff6684;
    font-size: 13px;
    font-weight: bold;
    letter-spacing: 3px;
}

h1 {
    color: white;
    font-size: 42px;
    margin: 15px 0;
}

p {
    color: #c5c3d2;
    font-size: 15px;
    line-height: 1.6;
}

.heart {
    width: 190px;
    filter: drop-shadow(0 0 20px #ff1744)
            drop-shadow(0 0 35px #ff1744);
    animation: beat 1s infinite;
    transform-origin: center;
}

@keyframes beat {
    0%, 100% { transform: scale(1); }
    20% { transform: scale(1.15); }
    40% { transform: scale(1); }
    60% { transform: scale(1.1); }
}

.eye {
    animation: blink 4s infinite;
    transform-origin: center;
}

@keyframes blink {
    0%, 45%, 48%, 100% { transform: scaleY(1); }
    46%, 47% { transform: scaleY(.08); }
}
</style>
</head>

<body>
<div class="hero">

    <div>
        <div class="tag">
            ARTIFICIAL INTELLIGENCE • HEALTHCARE
        </div>

        <h1>Heart AI ❤️</h1>

        <p>
            Smart Heart Disease Classification
            using Machine Learning.
        </p>

        <p>
            Powered by a trained Random Forest model
        </p>
    </div>

    <div>
        <svg class="heart" viewBox="0 0 100 100"
             xmlns="http://www.w3.org/2000/svg">

            <defs>
                <linearGradient id="heartColor"
                    x1="0" y1="0" x2="1" y2="1">

                    <stop offset="0%" stop-color="#ff9aab"/>
                    <stop offset="45%" stop-color="#ff1744"/>
                    <stop offset="100%" stop-color="#9b001f"/>

                </linearGradient>
            </defs>

            <path fill="url(#heartColor)"
                d="M50 88 C42 78 7 56 7 31
                C7 4 39 1 50 24
                C61 1 93 4 93 31
                C93 56 58 78 50 88Z"/>

            <g class="eye">

                <ellipse cx="37" cy="43" rx="7" ry="9"
                    fill="white"/>

                <ellipse cx="64" cy="43" rx="7" ry="9"
                    fill="white"/>

                <circle cx="39" cy="44" r="3.5"
                    fill="#28111b"/>

                <circle cx="66" cy="44" r="3.5"
                    fill="#28111b"/>

                <circle cx="40" cy="42" r="1.3"
                    fill="white"/>

                <circle cx="67" cy="42" r="1.3"
                    fill="white"/>

            </g>

            <path d="M43 59 Q50 67 58 59"
                stroke="#65051b"
                stroke-width="2.5"
                fill="none"
                stroke-linecap="round"/>

            <circle cx="26" cy="55" r="5"
                fill="#ff9eaa" opacity=".6"/>

            <circle cx="73" cy="55" r="5"
                fill="#ff9eaa" opacity=".6"/>

        </svg>
    </div>

</div>
</body>
</html>
""", height=310, scrolling=False)


st.markdown(
    "<p style='text-align:center;color:#ff8198;'>"
    "♥ Your Friendly AI Heart Assistant ♥</p>",
    unsafe_allow_html=True
)


# ---------------- INPUT FORM ----------------

st.markdown(
    '<div class="panel-title">✦ Enter Dataset Features</div>',
    unsafe_allow_html=True
)

st.caption("Enter the feature values used by the dataset.")

with st.form("prediction_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### Personal Features")

        age = st.number_input(
            "Age", 1, 120, 45
        )

        sex = st.selectbox(
            "Sex Code (dataset)", [0, 1]
        )

        cp = st.selectbox(
            "Chest Pain Type", [1, 2, 3, 4]
        )

        trestbps = st.number_input(
            "Resting Blood Pressure", 0, 300, 120
        )

    with col2:
        st.markdown("### Blood & Heart Features")

        chol = st.number_input(
            "Serum Cholesterol", 0, 1000, 200
        )

        fbs = st.selectbox(
            "Fasting Blood Sugar Category", [0, 1]
        )

        restecg = st.selectbox(
            "Resting ECG Result", [0, 1, 2]
        )

        thalach = st.number_input(
            "Maximum Heart Rate Achieved", 0, 300, 150
        )

    with col3:
        st.markdown("### Additional Features")

        exang = st.selectbox(
            "Exercise Induced Angina", [0, 1]
        )

        oldpeak = st.number_input(
            "Oldpeak", 0.0, 10.0, 1.0, step=0.1
        )

        slope = st.selectbox(
            "Slope", [1, 2, 3]
        )

        ca = st.selectbox(
            "Number of Major Vessels", [0, 1, 2, 3]
        )

        thal = st.selectbox(
            "Thal Category", [3, 6, 7]
        )

    st.markdown("---")

    submit = st.form_submit_button(
        "❤️ ANALYZE DATASET INPUT"
    )


# ---------------- PREDICTION RESULT ----------------

if submit:

    input_data = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }])

    prediction = model.predict(input_data)[0]

    st.markdown("---")
    st.markdown("## ✦ Model Output")

    if prediction == 1:
        st.warning(
            "The model classified this input "
            "in the positive dataset category."
        )
    else:
        st.success(
            "The model classified this input "
            "in the negative dataset category."
        )

    st.caption(
        "This is an educational, dataset-based ML output. "
        "It is not an assessment of actual medical risk "
        "or a medical diagnosis."
    )


# ---------------- FOOTER ----------------

st.markdown("""
<hr>
<div style="text-align:center;color:#85859a;padding:15px;">
    ❤️ Heart AI | Machine Learning Project<br>
    Built with Python • Streamlit • Scikit-learn
</div>
""", unsafe_allow_html=True)
