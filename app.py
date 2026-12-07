
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="PhoneOveruseGuard",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# CUSTOM STYLING
# =====================================================

st.markdown("""
<style>

.stApp {
    background-color: #F3F7F8;
}

/* Main content */
.block-container {
    max-width: 1180px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #123B46;
}

section[data-testid="stSidebar"] * {
    color: #FFFFFF;
}

section[data-testid="stSidebar"] hr {
    border-color: #41616A;
}

/* Headings */
h1, h2, h3 {
    color: #153D4A;
}

/* Sidebar navigation buttons */
section[data-testid="stSidebar"] .stButton > button {
    background-color: transparent;
    color: white;
    border: 1px solid #41616A;
    border-radius: 10px;
    text-align: left;
    min-height: 43px;
    font-weight: 500;
}

section[data-testid="stSidebar"] .stButton > button:hover {
    background-color: #245563;
    border-color: #66C5C5;
    color: white;
}

/* Main buttons */
.stButton > button,
.stFormSubmitButton > button {
    background-color: #087F8C;
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 43px;
    font-weight: 600;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #08636D;
    color: white;
    border: none;
}

/* Cards */
[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 15px;
    border-color: #DCE7EA;
    background-color: #FFFFFF;
}

/* Input fields */
div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
    border-radius: 8px;
}

/* Dialog */
[data-testid="stDialog"] {
    border-radius: 18px;
}

# /* Brand */
# .brand {
#     font-size: 23px;
#     font-weight: 800;
#     color: white;
# }

# .brand-caption {
#     color: #C4DADD;
#     font-size: 13px;
# }
/* Highlighted Sidebar Brand */
.brand-box {
    background: linear-gradient(135deg, #087F8C, #1B6572);
    padding: 16px 12px;
    border-radius: 14px;
    border: 1px solid #55A6AA;
    margin-bottom: 8px;
    text-align: center;
}

.brand-title {
    color: #FFFFFF;
    font-size: 21px;
    font-weight: 800;
    letter-spacing: 0.3px;
}

.brand-caption {
    color: #D7F0F0;
    font-size: 12px;
    margin-top: 5px;
}
/* Dashboard hero */
.hero {
    background: linear-gradient(120deg, #153D4A, #087F8C);
    padding: 10px;
    border-radius: 18px;
    color: white;
    margin-bottom: 20px;
}

.hero h2 {
    color: white;
    font-size: 29px;
    margin-bottom: 10px;
}

.hero p {
    color: #E4F2F3;
    font-size: 15px;
}

/* Small labels */
.small-label {
    color: #64818A;
    font-size: 13px;
    font-weight: 600;
}


div[data-testid="stMetricValue"] {
    font-size: 20px !important;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# SESSION STATE
# =====================================================

defaults = {
    "active_page": "Dashboard",
    "prediction": None,
    "show_popup": False,
    "latest_input": None,
    "form_version": 0,
    "assessment_history": [],
    "habit_goals": {
        "Limit social media usage": False,
        "Avoid phone before bedtime": False,
        "Take regular screen breaks": False,
        "Spend more time on offline activities": False
    }
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =====================================================
# LOAD SAVED MODEL
# =====================================================

@st.cache_resource
def load_model():

    model_path = (
        Path(__file__).resolve().parent
        / "random_forest_model.joblib"
    )

    return joblib.load(model_path)


try:
    model = load_model()

except Exception:
    st.error(
        "Unable to load the assessment system. "
        "Make sure random_forest_model.joblib is "
        "in the same folder as app.py."
    )
    st.stop()


# =====================================================
# MODEL FEATURES
# =====================================================

FEATURES = [
    "age",
    "daily_screen_time_hours",
    "social_media_hours",
    "gaming_hours",
    "work_study_hours",
    "sleep_hours",
    "notifications_per_day",
    "app_opens_per_day",
    "weekend_screen_time",
    "stress_level_Low",
    "stress_level_Medium",
    "academic_work_impact_Yes"
]

FEATURE_LABELS = {
    "age": "Age",
    "daily_screen_time_hours": "Daily screen time",
    "social_media_hours": "Social media usage",
    "gaming_hours": "Gaming hours",
    "work_study_hours": "Work / study usage",
    "sleep_hours": "Sleep hours",
    "notifications_per_day": "Notifications per day",
    "app_opens_per_day": "App opens per day",
    "weekend_screen_time": "Weekend screen time",
    "stress_level_Low": "Stress: Low",
    "stress_level_Medium": "Stress: Medium",
    "academic_work_impact_Yes": "Study / work impact"
}

if hasattr(model, "n_features_in_"):
    if model.n_features_in_ != len(FEATURES):
        st.error(
            "The saved model does not match "
            "the assessment features."
        )
        st.stop()


# =====================================================
# SIDEBAR NAVIGATION
# =====================================================

pages = [
    ("🏠", "Dashboard"),
    ("📝", "Assessment"),
    ("📊", "Insights & Analytics"),
    ("ℹ️", "About")
]

with st.sidebar:
    # st.divider()
    st.markdown("""
        <div class="brand-box">
        <div class="brand-title">📱 PhoneOveruseGuard</div>
        <div class="brand-caption">
            Your Digital Wellness Companion
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### MENU")

    for icon, page_name in pages:

        if st.session_state.active_page == page_name:
            button_text = f"●  {icon}  {page_name}"
        else:
            button_text = f"{icon}  {page_name}"

        if st.button(
            button_text,
            key=f"nav_{page_name}",
            use_container_width=True
        ):

            st.session_state.active_page = page_name

            # Close the prediction popup when navigating
            st.session_state.show_popup = False

            st.rerun()

    st.divider()

    st.markdown("### 🌿 Our Purpose")

    st.write(
        "Helping you understand your smartphone habits "
        "and build a healthier digital lifestyle."
    )

    st.divider()

    st.caption("Small changes. Healthier habits.")


page = st.session_state.active_page


# =====================================================
# PREDICTION POPUP
# =====================================================

@st.dialog("Your Digital Wellness Report", width="small")
def prediction_popup():

    prediction = int(st.session_state.prediction)

    # Popup styling
    st.markdown("""
    <style>
    .result-card {
        padding: 25px 18px;
        border-radius: 16px;
        text-align: center;
        margin: 5px 0 20px 0;
        border: 1px solid;
    }

    .warning-card {
        background: #FFF6EA;
        border-color: #F2C58F;
    }

    .success-card {
        background: #EAF7F0;
        border-color: #A9D9BC;
    }

    .result-icon {
        font-size: 45px;
        margin-bottom: 10px;
    }

    .result-title {
        font-size: 25px;
        font-weight: 800;
        margin-bottom: 8px;
    }

    .warning-title {
        color: #A85B13;
    }

    .success-title {
        color: #207448;
    }

    .result-status {
        font-size: 16px;
        font-weight: 700;
        margin-bottom: 12px;
    }

    .warning-status {
        color: #C27625;
    }

    .success-status {
        color: #278653;
    }

    .result-description {
        font-size: 14px;
        line-height: 1.7;
        color: #455A64;
    }
    </style>
    """, unsafe_allow_html=True)

    if prediction == 1:

        st.markdown("""
        <div class="result-card warning-card">
            <div class="result-icon">⚠️</div>
            <div class="result-title warning-title">
                Needs Attention
            </div>
            <div class="result-status warning-status">
                Possible Phone Overuse
            </div>
            <div class="result-description">
                Your submitted usage patterns indicate signs
                of possible phone overuse. Consider making
                small changes to develop healthier digital habits.
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 💡 Suggestions for You")

        st.markdown("""
        - 📱 Set daily limits for social media and gaming.
        - 🌙 Reduce phone usage before bedtime.
        - ⏰ Take regular breaks from your screen.
        - 🌿 Spend more time on offline activities.
        """)

    else:

        st.markdown("""
        <div class="result-card success-card">
            <div class="result-icon">🌿</div>
            <div class="result-title success-title">
                Balanced Usage
            </div>
            <div class="result-status success-status">
                Healthy Usage Pattern
            </div>
            <div class="result-description">
                Your submitted usage patterns do not indicate
                possible phone overuse. Keep maintaining a
                healthy balance between screen time and daily life.
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### ✨ Keep It Up")

        st.markdown("""
        - 🌙 Maintain a consistent sleep schedule.
        - 📱 Continue managing your screen time.
        - 🏃 Balance phone usage with offline activities.
        - 💚 Keep following healthy digital habits.
        """)

    st.divider()

    st.caption(
        "Your result is an estimate based on the information "
        "provided, not a medical diagnosis."
    )

    if st.button("Done ✓", use_container_width=True):
        st.session_state.show_popup = False
        st.rerun()

# =====================================================
# PAGE 1 - DASHBOARD
# =====================================================

if page == "Dashboard":

    # Hero section
    st.markdown("""
    <div class="hero">
        <h2 style="text-align:center;">
        Welcome to Your Digital Wellness Space 🌿
    </h2>
        <p style="text-align:center;">
            Understand your smartphone habits, discover your usage
            patterns and take small steps towards a healthier
            digital lifestyle.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Quick action
    col1, col2 = st.columns([3, 1])

    with col1:
        st.subheader("Your Digital Life, In Balance")

        st.write(
            "A healthier relationship with your phone starts "
            "with understanding how you use it."
        )

    with col2:
        if st.button(
            "Start Assessment →",
            use_container_width=True
        ):

            st.session_state.active_page = "Assessment"
            st.rerun()

    st.write("")
    st.divider()

    # Overview
    st.subheader("📌 Your Overview")

    if st.session_state.latest_input is not None:

        latest = st.session_state.latest_input
        prediction = st.session_state.prediction

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Screen Time",
            f"{latest['daily_screen_time_hours']} hrs"
        )

        col2.metric(
            "Sleep Duration",
            f"{latest['sleep_hours']} hrs"
        )

        col3.metric(
            "App Opens",
            latest["app_opens_per_day"]
        )

        col4.metric(
            "Assessments",
            len(st.session_state.assessment_history)
        )

        if prediction == 1:
            st.warning(
                "Latest Assessment: Needs Attention – Possible Phone Overuse"
            )
        else:
            st.success(
                "Latest Assessment: Balanced Phone Usage"
            )

        st.write("")

        # Usage breakdown
        col1, col2 = st.columns(2)

        with col1:

            with st.container(border=True):

                st.markdown("### 📱 Screen Time Breakdown")

                usage_df = pd.DataFrame(
                    {
                        "Hours": [
                            latest["social_media_hours"],
                            latest["gaming_hours"],
                            latest["work_study_hours"]
                        ]
                    },
                    index=[
                        "Social Media",
                        "Gaming",
                        "Work / Study"
                    ]
                )

                # st.bar_chart(usage_df)
                st.bar_chart(
                        usage_df,
                        height=200,
                        horizontal=True
                    )

        with col2:

            with st.container(border=True):

                st.markdown("### 🌙 Daily Routine")

                routine_df = pd.DataFrame(
                    {
                        "Hours": [
                            latest["daily_screen_time_hours"],
                            latest["sleep_hours"],
                            latest["weekend_screen_time"]
                        ]
                    },
                    index=[
                        "Daily Screen Time",
                        "Sleep",
                        "Weekend Screen Time"
                    ]
                )

                # st.bar_chart(routine_df)
                st.bar_chart(
                        routine_df,
                        height=200,
                        horizontal=True
                    )

    else:

        col1, col2, col3 = st.columns(3)

        col1.metric("Assessments", "0")
        col2.metric("Latest Result", "Not available")
        col3.metric("Usage Overview", "Not available")

        with st.container(border=True):

            st.markdown("### 🌱 Begin Your Digital Wellness Journey")

            st.write(
                "You haven't completed an assessment yet. "
                "Start your first assessment to discover your "
                "smartphone usage patterns."
            )

            if st.button("Take My First Assessment"):

                st.session_state.active_page = "Assessment"
                st.rerun()

    st.divider()

    # Wellness tips
    st.subheader("✨ Daily Digital Wellness Tips")

    tip_col1, tip_col2, tip_col3 = st.columns(3)

    with tip_col1:
        with st.container(border=True):
            st.markdown("### 🌙 Better Sleep")
            st.write(
                "Keep your phone away before bedtime "
                "to support a consistent sleep routine."
            )

    with tip_col2:
        with st.container(border=True):
            st.markdown("### ⏰ Screen Breaks")
            st.write(
                "Take short breaks between long periods "
                "of smartphone usage."
            )

    with tip_col3:
        with st.container(border=True):
            st.markdown("### 🌿 Offline Time")
            st.write(
                "Make time for hobbies, exercise and "
                "activities away from your screen."
            )

    st.divider()


# =====================================================
# PAGE 2 - ASSESSMENT
# =====================================================

elif page == "Assessment":

    st.title("📝 Smartphone Usage Assessment")

    st.write(
        "Answer these questions based on your usual smartphone habits. "
        "Your answers will help us understand your usage patterns."
    )

    version = st.session_state.form_version

    with st.container(border=True):

        with st.form(key=f"assessment_form_{version}"):

            st.subheader("👤 Personal Details")

            col1, col2 = st.columns(2)

            with col1:
                age = st.number_input(
                    "Age",
                    min_value=10,
                    max_value=100,
                    value=22,
                    key=f"age_{version}"
                )

            with col2:
                stress_level = st.selectbox(
                    "Stress Level",
                    ["Low", "Medium", "High"],
                    key=f"stress_{version}"
                )

            st.divider()

            st.subheader("📱 Screen Time")

            col1, col2 = st.columns(2)

            with col1:

                daily_screen_time = st.number_input(
                    "Daily screen time (hours)",
                    min_value=0.0,
                    max_value=24.0,
                    value=5.0,
                    step=0.5,
                    key=f"screen_{version}"
                )

                social_media_hours = st.number_input(
                    "Social media usage (hours)",
                    min_value=0.0,
                    max_value=24.0,
                    value=2.0,
                    step=0.5,
                    key=f"social_{version}"
                )

                gaming_hours = st.number_input(
                    "Gaming usage (hours)",
                    min_value=0.0,
                    max_value=24.0,
                    value=1.0,
                    step=0.5,
                    key=f"gaming_{version}"
                )

            with col2:

                work_study_hours = st.number_input(
                    "Work / study usage (hours)",
                    min_value=0.0,
                    max_value=24.0,
                    value=2.0,
                    step=0.5,
                    key=f"work_{version}"
                )

                weekend_screen_time = st.number_input(
                    "Weekend screen time (hours)",
                    min_value=0.0,
                    max_value=24.0,
                    value=6.0,
                    step=0.5,
                    key=f"weekend_{version}"
                )

                sleep_hours = st.number_input(
                    "Daily sleep (hours)",
                    min_value=0.0,
                    max_value=24.0,
                    value=7.0,
                    step=0.5,
                    key=f"sleep_{version}"
                )

            st.divider()

            st.subheader("🔔 Phone Activity")

            col1, col2 = st.columns(2)

            with col1:
                notifications = st.number_input(
                    "Notifications per day",
                    min_value=0,
                    max_value=1000,
                    value=50,
                    step=5,
                    key=f"notifications_{version}"
                )

            with col2:
                app_opens = st.number_input(
                    "App opens per day",
                    min_value=0,
                    max_value=1000,
                    value=60,
                    step=5,
                    key=f"app_opens_{version}"
                )

            academic_impact = st.radio(
                "Does phone usage affect your studies or work?",
                ["No", "Yes"],
                horizontal=True,
                key=f"impact_{version}"
            )

            st.write("")

            submitted = st.form_submit_button(
                "✨ Check My Digital Habits",
                use_container_width=True
            )

    if submitted:

        stress_low = 1 if stress_level == "Low" else 0
        stress_medium = 1 if stress_level == "Medium" else 0
        impact_yes = 1 if academic_impact == "Yes" else 0

        input_data = pd.DataFrame(
            [[
                age,
                daily_screen_time,
                social_media_hours,
                gaming_hours,
                work_study_hours,
                sleep_hours,
                notifications,
                app_opens,
                weekend_screen_time,
                stress_low,
                stress_medium,
                impact_yes
            ]],
            columns=FEATURES
        )

        try:

            prediction = int(model.predict(input_data)[0])

            st.session_state.prediction = prediction

            st.session_state.latest_input = (
                input_data.iloc[0].to_dict()
            )

            result_text = (
                "Possible Phone Overuse"
                if prediction == 1
                else "Balanced Phone Usage"
            )

            st.session_state.assessment_history.append({
                "Assessment": len(
                    st.session_state.assessment_history
                ) + 1,
                "Daily Screen Time": daily_screen_time,
                "Sleep Hours": sleep_hours,
                "Social Media Hours": social_media_hours,
                "Result": result_text
            })

            st.session_state.show_popup = True

        except Exception as error:

            st.error(
                f"Unable to complete assessment: {error}"
            )

    if st.session_state.latest_input is not None:

        if st.button("🔄 Start a New Assessment"):

            st.session_state.prediction = None
            st.session_state.latest_input = None
            st.session_state.show_popup = False
            st.session_state.form_version += 1

            st.rerun()


# =====================================================
# PAGE 3 - INSIGHTS & ANALYTICS
# =====================================================

elif page == "Insights & Analytics":

    st.title("📊 Insights & Analytics")

    st.write(
        "Explore the important factors behind phone-overuse "
        "predictions and understand your usage patterns."
    )

    st.divider()

    # Feature importance
    st.subheader("🔍 Factors Influencing Predictions")

    st.write(
        "This graph shows which features have the greatest "
        "overall importance in the saved assessment model."
    )

    if hasattr(model, "feature_importances_"):

        importance_df = pd.DataFrame({
            "Feature": [
                FEATURE_LABELS[feature]
                for feature in FEATURES
            ],
            "Importance": model.feature_importances_
        })

        importance_df = importance_df.sort_values(
            "Importance",
            ascending=False
        )

        importance_df["Importance Score"] = (
            importance_df["Importance"] * 100
        )

        chart_df = importance_df.set_index("Feature")[
            ["Importance Score"]
        ]

        with st.container(border=True):

            st.markdown("### Feature Importance Ranking")

            st.bar_chart(
                chart_df,
                horizontal=True
            )

        st.caption(
            "Higher scores mean the model relies more on that feature "
            "overall. This does not mean the feature causes phone overuse."
        )

        st.dataframe(
            importance_df[
                ["Feature", "Importance Score"]
            ].round(2),
            use_container_width=True,
            hide_index=True
        )

        top_feature = importance_df.iloc[0]["Feature"]

        st.info(
            f"Most influential feature in the saved model: **{top_feature}**."
        )

    else:

        st.warning(
            "Feature importance is not available for this saved model."
        )

    st.divider()

    # Personal usage graphs
    st.subheader("📱 Your Usage Insights")

    if st.session_state.latest_input is not None:

        latest = st.session_state.latest_input

        col1, col2 = st.columns(2)

        with col1:

            with st.container(border=True):

                st.markdown("### Screen Time by Activity")

                screen_df = pd.DataFrame(
                    {
                        "Hours": [
                            latest["social_media_hours"],
                            latest["gaming_hours"],
                            latest["work_study_hours"]
                        ]
                    },
                    index=[
                        "Social Media",
                        "Gaming",
                        "Work / Study"
                    ]
                )

                st.bar_chart(screen_df)

        with col2:

            with st.container(border=True):

                st.markdown("### Daily Usage Overview")

                routine_df = pd.DataFrame(
                    {
                        "Hours": [
                            latest["daily_screen_time_hours"],
                            latest["weekend_screen_time"],
                            latest["sleep_hours"]
                        ]
                    },
                    index=[
                        "Daily Screen Time",
                        "Weekend Screen Time",
                        "Sleep"
                    ]
                )

                st.bar_chart(routine_df)

    else:

        st.info(
            "Complete an assessment to view your personal usage insights."
        )

    st.divider()

    # History
    st.subheader("📅 Assessment History")

    if st.session_state.assessment_history:

        history_df = pd.DataFrame(
            st.session_state.assessment_history
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Assessment history is stored for the current app session only."
        )

    else:

        st.info(
            "Your completed assessments will appear here."
        )


# =====================================================
# PAGE 4 - ABOUT
# =====================================================

elif page == "About":

    st.title("ℹ️ About PhoneOveruseGuard")

    st.write(
        "PhoneOveruseGuard is a digital-wellness application "
        "that helps users understand their smartphone usage habits."
    )

    with st.container(border=True):

        st.subheader("🌿 Our Mission")

        st.write(
            "Encourage healthier digital habits by identifying "
            "usage patterns that may indicate possible phone overuse."
        )

    st.subheader("How It Works")

    st.markdown("""
    **1. Complete an assessment**

    Provide details about screen time, phone activity, sleep
    and other daily habits.

    **2. Receive your result**

    Get an easy-to-understand assessment of your smartphone
    usage patterns.

    **3. Explore your insights**

    View graphs that explain the overall importance of
    different features and your own usage breakdown.

    **4. Build healthier habits**

    Follow practical suggestions to maintain a balanced
    digital lifestyle.
    """)

    st.divider()

    st.subheader("What Makes It Useful?")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📊 Usage Insights")
        st.write(
            "Understand important smartphone usage patterns "
            "through visual graphs."
        )

    with col2:
        st.markdown("### 🌱 Healthy Habits")
        st.write(
            "Use simple suggestions and a daily habit checklist "
            "to encourage healthier routines."
        )

    st.divider()

    st.subheader("Important Note")

    st.info(
        "This application is intended for general digital-wellness "
        "awareness. Its predictions are estimates based on submitted "
        "information and are not medical diagnoses."
    )


# =====================================================
# DISPLAY PREDICTION POPUP
# =====================================================

if st.session_state.show_popup:
    prediction_popup()


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "📱 PhoneOveruseGuard | Make your screen time count."
)

st.caption(
    "For digital-wellness awareness only. Not a medical diagnosis."
)
