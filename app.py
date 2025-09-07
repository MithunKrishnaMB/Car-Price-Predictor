import pickle
import pandas as pd
from flask import Flask, render_template, request
import numpy as np

# Initialize the Flask application
app = Flask(__name__)

# Load the pre-trained model and the dataset
try:
    model = pickle.load(open('models/LinearRegressionModel.pkl', 'rb'))
    car_data = pd.read_csv('train/Cleaned Car.csv')
except FileNotFoundError:
    # Handle the case where files are not found
    model = None
    car_data = pd.DataFrame()

# Get unique values for dropdowns from the dataframe
if not car_data.empty:
    companies = sorted(car_data['company'].unique())
    years = sorted(car_data['year'].unique(), reverse=True)
    fuel_types = car_data['fuel_type'].unique()
else:
    # Default values if the CSV is not loaded
    companies, years, fuel_types = [], [], []


@app.route('/')
def index():
    """
    Renders the main page with the company dropdown populated.
    """
    return render_template('index.html',
                           companies=companies,
                           years=years,
                           fuel_types=fuel_types)


@app.route('/predict', methods=['POST'])
def predict():
    """
    Handles the prediction request from the form.
    """
    # Get form data
    company = request.form.get('company')
    car_model = request.form.get('car_model')
    year = int(request.form.get('year'))
    fuel_type = request.form.get('fuel_type')
    kms_driven = int(request.form.get('kilo_driven'))

    if model:
        # Create a pandas DataFrame from the form data for prediction
        input_data = pd.DataFrame(
            [[car_model, company, year, kms_driven, fuel_type]],
            columns=['name', 'company', 'year', 'kms_driven', 'fuel_type']
        )

        # Make a prediction
        prediction = model.predict(input_data)
        predicted_price = str(np.round(prediction[0], 2))
    else:
        predicted_price = "Error: Model not loaded."


    # Re-render the page with the prediction result
    return render_template('index.html',
                           prediction_text=predicted_price,
                           companies=companies,
                           years=years,
                           fuel_types=fuel_types)


# Run the app
if __name__ == '__main__':
    app.run(debug=True)

