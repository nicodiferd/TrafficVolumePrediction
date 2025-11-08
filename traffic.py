import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

st.set_page_config(page_title="Traffic Volume Prediction", layout="wide")


# Used ai to help me write functions for the feature enginering aspect of the dataset
# I had used ugly syntax cleaning the datasets in one long line and used ai to help me
# plan and organize the code in a way to better utilize naming conventions and better organizational
## structure of the code
## ^^ this also happened as a result of creating complicated code and having to start over 
def add_cyclical_features(df, hour_col='hour'):
    df['hour_sin'] = np.sin(2 * np.pi * df[hour_col] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df[hour_col] / 24)
    return df

def add_time_period_features(df, hour_col='hour'):
    def get_time_period(hour):
        if 0 <= hour <= 5:
            return 'night'
        elif 6 <= hour <= 9:
            return 'morning_rush'
        elif 10 <= hour <= 15:
            return 'midday'
        elif 16 <= hour <= 19:
            return 'evening_rush'
        else:
            return 'evening'

    df['time_period'] = df[hour_col].apply(get_time_period)
    return df

def add_rush_hour_features(df, hour_col='hour', weekday_col='weekday'):
    if df[weekday_col].dtype in ['int64', 'int32']:
        is_weekday = df[weekday_col] <= 4
    else:
        is_weekday = ~df[weekday_col].isin(['Saturday', 'Sunday'])

    df['is_morning_rush'] = ((df[hour_col] >= 6) & (df[hour_col] <= 9) & is_weekday).astype(int)
    df['is_evening_rush'] = ((df[hour_col] >= 16) & (df[hour_col] <= 19) & is_weekday).astype(int)
    df['is_rush_hour'] = (df['is_morning_rush'] | df['is_evening_rush']).astype(int)

    return df

def add_is_business_hours(df, hour_col='hour', weekday_col='weekday'):
    if df[weekday_col].dtype in ['int64', 'int32']:
        is_weekday = df[weekday_col] <= 4
    else:
        is_weekday = ~df[weekday_col].isin(['Saturday', 'Sunday'])

    df['is_business_hours'] = ((df[hour_col] >= 9) & (df[hour_col] <= 17) & is_weekday).astype(int)
    return df

def add_weekend_night_feature(df, hour_col='hour', weekday_col='weekday'):
    if df[weekday_col].dtype in ['int64', 'int32']:
        is_friday_saturday = df[weekday_col].isin([4, 5])
    else:
        is_friday_saturday = df[weekday_col].isin(['Friday', 'Saturday'])

    is_night = (df[hour_col] >= 20) | (df[hour_col] <= 2)
    df['is_weekend_night'] = (is_friday_saturday & is_night).astype(int)

    return df

def add_all_time_features(df, hour_col='hour', weekday_col='weekday'):
    original_cols = df.columns.tolist()

    df = add_cyclical_features(df, hour_col)
    df = add_time_period_features(df, hour_col)
    df = add_rush_hour_features(df, hour_col, weekday_col)
    df = add_is_business_hours(df, hour_col, weekday_col)
    df = add_weekend_night_feature(df, hour_col, weekday_col)

    new_features = [col for col in df.columns if col not in original_cols]

    return df, new_features

## Cache statements
@st.cache_resource
def load_model():
    model_path = 'models/mapie_model.pkl'
    if os.path.exists(model_path):
        with open(model_path, 'rb') as f:
            return pickle.load(f)
    return None

@st.cache_resource
def load_feature_columns(): 
    columns_path = 'models/feature_columns.pkl'
    if os.path.exists(columns_path):
        with open(columns_path, 'rb') as f:
            return pickle.load(f)
    return None

@st.cache_resource
def load_categorical_columns():
    cat_path = 'models/categorical_columns.pkl'
    if os.path.exists(cat_path):
        with open(cat_path, 'rb') as f:
            return pickle.load(f)
    return ['holiday', 'weather_main', 'month', 'weekday', 'time_period']



def preprocess_input(data, feature_columns, categorical_cols):
    try:
        data_processed = data.copy()
        data_processed, _ = add_all_time_features(
            data_processed,
            hour_col='hour',
            weekday_col='weekday'
        )

        for col in categorical_cols:
            if col in data_processed.columns:
                data_processed[col] = data_processed[col].astype(str)

        data_encoded = pd.get_dummies(
            data_processed,
            columns=categorical_cols,
            prefix=categorical_cols,
            drop_first=False
        )

        for col in feature_columns:
            if col not in data_encoded.columns:
                data_encoded[col] = 0

        data_encoded = data_encoded[feature_columns]
        return data_encoded

    except Exception as e:
        st.error(f"Error preprocessing data: {e}")
        return None

def get_sample_dataframe():
    sample_data = {
        'holiday': ['nan', 'nan'],
        'temp': [289.49, 279.35],
        'rain_1h': [0.0, 0.0],
        'snow_1h': [0.0, 0.0],
        'clouds_all': [1, 1],
        'weather_main': ['Fog', 'Clear'],
        'month': ['July', 'October'],
        'weekday': ['Friday', 'Monday'],
        'hour': [7, 21]
    }
    return pd.DataFrame(sample_data)

mapie_model = load_model()
feature_columns = load_feature_columns()
categorical_cols = load_categorical_columns()

# Sidebar
st.sidebar.image('images/traffic_sidebar.jpg', use_container_width=True)
st.sidebar.title("Traffic Volume Predictor")

input_method = st.sidebar.radio("Select Input Method:", ["Manual Form Entry", "CSV Upload"])

user_input = None
csv_uploaded = False

# Manual Form Entry
## wrap inside of an if statement
### Used ai autotab to generate long input form
if input_method == "Manual Form Entry":
    with st.sidebar.expander("Manual Form Entry", expanded=True):
        holiday = st.selectbox("Holiday", ["nan", "Columbus Day", "Veterans Day", "Thanksgiving Day",
                                           "Christmas Day", "New Years Day", "Washingtons Birthday",
                                           "Memorial Day", "Independence Day", "State Fair", "Labor Day",
                                           "Martin Luther King Jr Day"],
                              help="Select 'nan' for non-holiday days")

        temp = st.number_input("Temperature (K)", min_value=0.0, max_value=350.0, value=288.0, step=0.1)
        rain_1h = st.number_input("Rain in last hour (mm)", min_value=0.0, max_value=100.0, value=0.0, step=0.1)
        snow_1h = st.number_input("Snow in last hour (mm)", min_value=0.0, max_value=100.0, value=0.0, step=0.1)
        clouds_all = st.slider("Cloud coverage (%)", min_value=0, max_value=100, value=40, step=1)
        weather_main = st.selectbox("Weather Condition", ["Clear", "Clouds", "Rain", "Snow", "Mist",
                                                           "Drizzle", "Fog", "Haze", "Thunderstorm", "Smoke", "Squall"])

        month = st.selectbox("Month", ["January", "February", "March", "April", "May", "June",
                                       "July", "August", "September", "October", "November", "December"])
        weekday = st.selectbox("Weekday", ["Monday", "Tuesday", "Wednesday", "Thursday",
                                           "Friday", "Saturday", "Sunday"])
        hour = st.slider("Hour of Day", min_value=0, max_value=23, value=12, step=1)

        if st.button("Predict Traffic Volume", type="primary"):
            user_input = pd.DataFrame({
                'holiday': [holiday],
                'temp': [temp],
                'rain_1h': [rain_1h],
                'snow_1h': [snow_1h],
                'clouds_all': [clouds_all],
                'weather_main': [weather_main],
                'month': [month],
                'weekday': [weekday],
                'hour': [hour]
            })

else:
    with st.sidebar.expander("CSV Upload", expanded=True):
        st.markdown("Your CSV should contain the following columns:")
        sample_df = get_sample_dataframe()
        st.dataframe(sample_df, use_container_width=True)

        uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])

        if uploaded_file is not None:
            try:
                user_input = pd.read_csv(uploaded_file)
                csv_uploaded = True
                st.success(f"File uploaded successfully ({len(user_input)} rows)")
            except Exception as e:
                st.error(f"Error reading CSV: {e}")


st.sidebar.markdown("### About")
st.sidebar.info("This app predicts traffic volume using XGBoost with one-hot encoded features and MAPIE prediction intervals.")

if feature_columns:
    st.sidebar.markdown(f"**Model Features:** {len(feature_columns)}")

# Main page
st.title("Traffic Volume Prediction")

st.markdown("### Prediction Interval Configuration")
alpha = st.slider(
    "Select Alpha (Significance Level)",
    min_value=0.1,
    max_value=0.5,
    value=0.2,
    step=0.05,
    help="Alpha determines the width of prediction intervals. Lower alpha = wider intervals, higher confidence."
)
confidence_level = (1 - alpha) * 100
st.info(f"Current confidence level: {confidence_level:.0f}% (Alpha = {alpha})")

traffic_img_path = 'images/traffic_image.gif'
if os.path.exists(traffic_img_path):
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.image(traffic_img_path, use_container_width=True)

if user_input is not None and mapie_model is not None and feature_columns is not None:
    user_input_processed = preprocess_input(user_input, feature_columns, categorical_cols)

    if user_input_processed is not None:
        try:
            predictions, intervals = mapie_model.predict(user_input_processed, alpha=alpha)

            st.markdown("## Prediction Results")

            if csv_uploaded:
                results_df = user_input.copy()
                results_df['Predicted Volume'] = predictions.round(0).astype(int)
                results_df['Lower Prediction Limit'] = intervals[:, 0, 0].round(0).astype(int)
                results_df['Upper Prediction Limit'] = intervals[:, 1, 0].round(0).astype(int)

                st.markdown(f"### Predictions for {len(results_df)} records")
                st.dataframe(results_df, use_container_width=True, height=400)

                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Average Predicted Volume", f"{predictions.mean():.0f}")
                with col2:
                    st.metric("Min Predicted Volume", f"{predictions.min():.0f}")
                with col3:
                    st.metric("Max Predicted Volume", f"{predictions.max():.0f}")
                with col4:
                    st.metric("Std Dev", f"{predictions.std():.0f}")
                csv = results_df.to_csv(index=False)
                st.download_button(
                    label="Download Predictions as CSV",
                    data=csv,
                    file_name="traffic_predictions.csv",
                    mime="text/csv"
                )

            else:
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Predicted Traffic Volume", f"{int(predictions[0]):,}")
                with col2:
                    st.metric("Lower Limit", f"{int(intervals[0, 0, 0]):,}")
                with col3:
                    st.metric("Upper Limit", f"{int(intervals[0, 1, 0]):,}")
                st.success(f"With {confidence_level:.0f}% confidence, the traffic volume is expected to be between {int(intervals[0, 0, 0]):,} and {int(intervals[0, 1, 0]):,} vehicles.")

        except Exception as e:
            st.error(f"Error making predictions: {e}")
            import traceback
            st.code(traceback.format_exc())


    st.markdown("## Model Insights")

    tab1, tab2, tab3, tab4 = st.tabs(["Feature Importance", "Residuals Analysis", "Predicted vs Actual", "Coverage Analysis"])

    with tab1:
        st.markdown("### Feature Importance")
        img_path = 'images/feature_importance.png'
        if os.path.exists(img_path):
            st.image(img_path, use_container_width=True)
        else:
            st.warning("Feature importance plot not found. Please run the traffic.ipynb notebook first.")

    with tab2:
        st.markdown("### Histogram of Residuals")
        img_path = 'images/residuals_histogram.png'
        if os.path.exists(img_path):
            st.image(img_path, use_container_width=True)
        else:
            st.warning("Residuals histogram not found. Please run the traffic.ipynb notebook first.")

    with tab3:
        st.markdown("### Predicted vs Actual Values")
        img_path = 'images/predicted_vs_actual.png'
        if os.path.exists(img_path):
            st.image(img_path, use_container_width=True)
        else:
            st.warning("Predicted vs Actual plot not found. Please run the traffic.ipynb notebook first.")

    with tab4:
        st.markdown("### Coverage Analysis")
        img_path = 'images/coverage_plot.png'
        if os.path.exists(img_path):
            st.image(img_path, use_container_width=True)
        else:
            st.warning("Coverage plot not found. Please run the traffic.ipynb notebook first.")

elif mapie_model is None:
    st.warning("Model not found. Please run the traffic.ipynb notebook first to train the model.")
    st.info("Instructions: Open and run all cells in traffic.ipynb to train the model and generate visualizations.")
else:
    st.info("Please select an input method from the sidebar to get started.")
