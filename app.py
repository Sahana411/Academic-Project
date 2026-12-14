from flask import Flask, render_template, request, jsonify, flash, redirect, url_for, session
import pymysql
import pandas as pd
import numpy as np
import joblib
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score

app = Flask(__name__)
app.secret_key = "KG124789900900"

# MySQL Database Configuration
db_config = {
    "host": "localhost",
    "user": "root",
    "password": "",
    "database": "softwareriskdb"
}

# Establish database connection
def get_db_connection():
    return pymysql.connect(
        host=db_config['host'],
        user=db_config['user'],
        password=db_config['password'],
        database=db_config['database'],
        cursorclass=pymysql.cursors.DictCursor
    )

# Home page
@app.route("/")
def home():
    return render_template("home.html")

@app.route("/remote_user/register", methods=["GET", "POST"])
def remote_user_register():
    if request.method == "POST":
        name = request.form.get("name")
        email = request.form.get("email")
        gender = request.form.get("gender")
        country = request.form.get("country")
        state = request.form.get("state")
        city = request.form.get("city")
        address = request.form.get("address")
        mobile = request.form.get("mobile")
        password = request.form.get("password")

        # Basic validation
        if not (name and email and gender and country and state and city and address and mobile and password):
            flash("All fields are required.", "danger")
            return redirect(url_for("remote_user_register"))
        
        conn = get_db_connection()
        try:
            with conn.cursor() as cursor:
                # Check for existing user by name, email, or mobile
                query = """
                SELECT * FROM users WHERE name = %s OR email = %s OR mobile = %s
                """
                cursor.execute(query, (name, email, mobile))
                existing_user = cursor.fetchone()
                
                if existing_user:
                    flash("User already exists. Please use a different name, email, or mobile number.", "danger")
                    return redirect(url_for("remote_user_register"))
                
                # Insert new user
                query = """
                INSERT INTO users (name, email, gender, country, state, city, address, mobile, password, role)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, 'remote_user')
                """
                cursor.execute(query, (name, email, gender, country, state, city, address, mobile, password))
                conn.commit()
                flash("Registration successful! You can now login.", "success")
        except pymysql.MySQLError as e:
            flash(f"Error: {str(e)}", "danger")
        finally:
            conn.close()

    return render_template("remote_user_register.html")


@app.route("/remote_user/login", methods=["GET", "POST"])
def remote_user_login():
    if request.method == "POST":
        email = request.form.get("email")
        password = request.form.get("password")

        # Check user in the database
        conn = get_db_connection()
        try:
            with conn.cursor() as cursor:
                query = "SELECT * FROM users WHERE email = %s AND password = %s AND role = 'remote_user'"
                cursor.execute(query, (email, password))
                user = cursor.fetchone()

                # Debugging: Check the user result
                print(f"User fetched from DB: {user}")

                if user is None:
                    flash("Invalid email or password.", "danger")
                    return redirect(url_for("remote_user_login"))

                # If user exists, store user ID in session (use dictionary key)
                session["user_logged_in"] = True
                session["user_id"] = user['id']  # Access 'id' using the dictionary key
                flash("Login successful!", "success")
                return redirect(url_for("remote_user_dashboard"))
        finally:
            conn.close()

    return render_template("remote_user_login.html")





@app.route("/service_provider/login", methods=["GET", "POST"])
def service_provider_login():
    # If the admin is already logged in, redirect them to the dashboard
    if session.get("admin_logged_in"):
        return redirect(url_for("service_provider_dashboard"))

    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")

        # Hardcoded admin credentials
        if username == "admin" and password == "admin":
            session["admin_logged_in"] = True
            flash("Login successful!", "success")
            return redirect(url_for("service_provider_dashboard"))
        else:
            flash("Invalid username or password.", "danger")
            return redirect(url_for("service_provider_login"))

    # If it's a GET request and the user is not logged in, simply show the login form
    return render_template("service_provider_login.html")


@app.route("/service_provider/dashboard")
def service_provider_dashboard():
    if not session.get("admin_logged_in"):
        flash("Please login first.", "danger")
        return redirect(url_for("service_provider_login"))

    return render_template("service_provider_dashboard.html")

@app.route("/service_provider/view_users")
def view_all_remote_users():
    if not session.get("admin_logged_in"):
        flash("Please login first.", "danger")
        return redirect(url_for("service_provider_login"))

    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            query = "SELECT name, email, gender, address, mobile, country, state, city FROM users WHERE role='remote_user'"
            cursor.execute(query)
            users = cursor.fetchall()
    finally:
        conn.close()

    return render_template("view_all_remote_users.html", users=users)

@app.route("/logout")
def logout():
    session.clear()
    session.pop("admin_logged_in", None)
    return redirect(url_for("home"))

@app.route("/remote_user/logout")
def user_logout():
    session.clear() 
    return redirect(url_for("home"))

@app.route("/remote_user/dashboard")
def remote_user_dashboard():
    if not session.get("user_logged_in"):
        flash("Please login first.", "danger")
        return redirect(url_for("remote_user_login"))

    return render_template("remote_user_dashboard.html")

@app.route("/remote_user/view_profile")
def view_profile():
    if not session.get("user_logged_in"):
        flash("Please login first.", "danger")
        return redirect(url_for("remote_user_login"))

    user_id = session.get("user_id")
    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            query = "SELECT name, email, gender, address, mobile, country, state, city FROM users WHERE id = %s"
            cursor.execute(query, (user_id,))
            user = cursor.fetchone()
    finally:
        conn.close()

    return render_template("view_profile.html", user=user)


def ml_models_multiclass():
   # Load the dataset
    file_path = "software_risks_data.csv"  # Replace with your file path
    data = pd.read_csv(file_path)

    # Preprocess the data
    # Define features and target variable
    X = data.drop(columns=["Label", "LastUpdatedDate", "SoftwareName"])
    y = data["Label"]

    # Encode the target variable
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    joblib.dump(label_encoder, "label_encoder.pkl") 

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    # Define preprocessing for numeric and categorical features
    numeric_features = ["Rating", "Reviews"]
    categorical_features = [
        "Category", "Size", "Installs",
        "AType", "Price", "ContentRating", "Generes"
    ]

    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    # Define models to test
    models = {
        "RandomForest": RandomForestClassifier(random_state=42),
        "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric="mlogloss", random_state=42),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "SVM": SVC(probability=True, random_state=42),
        "GradientBoosting": GradientBoostingClassifier(random_state=42)
    }

    # Train and evaluate each model
    best_model = None
    best_accuracy = 0
    end_results = {}
    end_results['Model Type'] = []
    end_results['Accuracy'] = []
    end_results['Saved Model'] = []

    for model_name, model in models.items():
        # Create pipeline
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", model)])
        
        # Train model
        pipeline.fit(X_train, y_train)
        
        # Evaluate model
        y_pred = pipeline.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"{model_name} Accuracy: {accuracy * 100:.2f}%")
        print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))
        end_results['Model Type'].append(model_name)
        end_results['Accuracy'].append(accuracy)

        
        # Update best model
        if accuracy > best_accuracy:
            best_model = pipeline
            best_accuracy = accuracy

    # Display the best model
    best_model_name = [name for name, model in models.items() if best_model.named_steps["classifier"] == model][0]
    print(f"\nBest Model: {best_model_name} with Accuracy: {best_accuracy * 100:.2f}%")

    # Save the best model to a .pkl file
    model_file_path = "best_model.pkl"
    joblib.dump(best_model, model_file_path)
    print(f"\nBest model saved to {model_file_path}")
    for model_name, model in models.items():
        end_results['Saved Model'].append(model_file_path)
    return end_results


@app.route("/service_provider/browse_datasets")
def browse_datasets():
    if not session.get("admin_logged_in"):
        flash("Please login first.", "danger")
        return redirect(url_for("service_provider_login"))
    print("ml model training started")
    # gnn()

    ml_response = ml_models_multiclass()
    print(ml_response)
    with open("model_results.json", 'w') as f:
        json.dump(ml_response, f)
    return render_template("browse_datasets_accuracy_view.html")

@app.route("/service_provider/view_train_test_accuracy_bar_chart")
def view_train_test_accuracy_bar_chart():
    if not session.get("admin_logged_in"):
        flash("Please login first.", "danger")
        return redirect(url_for("service_provider_login"))
    # Load model results from the JSON file
    with open('model_results.json', 'r') as f:
        model_results = json.load(f)
    # Extract model types and accuracies
    model_types = model_results['Model Type']
    accuracies = model_results['Accuracy']

    
    # Pass the data to the template
    return render_template('view_train_test_accuracy_bar_chart.html', model_types=model_types, accuracies=accuracies)

@app.route("/service_provider/view_train_test_accuracy_results")
def view_train_test_accuracy_results():
    if not session.get("admin_logged_in"):
        flash("Please login first.", "danger")
        return redirect(url_for("service_provider_login"))
    # Load model results from the JSON file
    with open('model_results.json', 'r') as f:
        model_results = json.load(f)
    # Extract model types and accuracies
    model_types = model_results['Model Type']
    accuracies = model_results['Accuracy']

    
    # Pass the data to the template
    return render_template('view_train_test_accuracy_results.html', model_types=model_types, accuracies=accuracies)

@app.route("/remote_user/find_software_risk", methods=["GET", "POST"])
def find_software_risk():
    if not session.get("user_logged_in"):
        flash("Please login first.", "danger")
        return redirect(url_for("remote_user_login"))

    if request.method == "POST":

        SoftwareName = request.form.get("SoftwareName")
        Category = request.form.get("Category")
        Rating = request.form.get("Rating")
        Reviews = request.form.get("Reviews")
        Size = request.form.get("Size")
        Installs = request.form.get("Installs")
        AType = request.form.get("AType")
        Price = request.form.get("Price")
        ContentRating = request.form.get("ContentRating")
        Generes = request.form.get("Generes")

        # Load model results from the JSON file
        with open('model_results.json', 'r') as f:
            model_results = json.load(f)

        saved_model = model_results['Saved Model'][0]
        df = pd.DataFrame({"Category": [Category], "Rating": [Rating],
                           "Reviews": [Reviews], "Size": [Size],
                           "Installs": [Installs], "AType": [AType], "Price": [Price], 
                           "ContentRating": [ContentRating], "Generes": [Generes]})
        
        model = joblib.load(saved_model)
        # Predict the risk category
        prediction_encoded = model.predict(df)
        label_encoder = joblib.load("label_encoder.pkl")
        prediction_decoded = label_encoder.inverse_transform(prediction_encoded)

        print("\nPrediction Results:")
        print(f"Input Data: {df.to_dict(orient='records')}")
        print(f"Predicted Risk: {prediction_decoded[0]}")
        conn = get_db_connection()
        try:
            with conn.cursor() as cursor:
                # Check for existing user by name, email, or mobile
                # Insert new user
                # Insert data into the table
                query = """
                INSERT INTO softwarerisk (
                 SoftwareName, Category, Rating,
                 Reviews, Size, Installs, AType,
                 Price, ContentRating, Generes, Label
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """
                values = (SoftwareName, Category, Rating,
                          Reviews, Size, Installs, AType,
                          Price, ContentRating, Generes,
                           prediction_decoded[0])
                query1 = f"""
                INSERT INTO softwarerisk (
                 SoftwareName, Category, Rating,
                 Reviews, Size, Installs, AType,
                 Price, ContentRating, Generes, Label,
                ) VALUES ('{SoftwareName}', '{Category}', '{Rating}', '{Reviews}', '{Size}', '{Installs}',
                '{AType}', '{Price}', '{ContentRating}', '{Generes}', '{prediction_decoded[0]}')
                """
                print("Query: ", query1)
                cursor.execute(query, values)
                conn.commit()
                # Close connection
                cursor.close()
                conn.close()
            flash(f"Prediction: The transaction type is {prediction_decoded[0]}.", "success")
            return render_template("find_software_risk.html", predicted_type=prediction_decoded[0])
        except Exception as ex:
            flash(f"Prediction: DB Issue.", "Failed")
            print(ex)
            return render_template("find_software_risk.html", predicted_type="DB Issue")
       

    return render_template("find_software_risk.html")

@app.route("/service_provider/view_user_software_risk_detection")
def view_user_software_risk_detection():
    if not session.get("admin_logged_in"):
        flash("Please login first.", "danger")
        return redirect(url_for("service_provider_login"))
    conn = get_db_connection()
    try:
        with conn.cursor() as cursor:
            query = "SELECT * FROM softwarerisk"
            cursor.execute(query)
            software_risk_detection = cursor.fetchall()
    finally:
        conn.close()

   
    return render_template('view_user_software_risk_detection.html', software_risk_detection=software_risk_detection)


# API route to serve JSON data
@app.route('/api/models')
def get_models():
    # Load model results from the JSON file
    with open('model_results.json', 'r') as f:
        model_results = json.load(f)
    return jsonify(model_results)

if __name__ == "__main__":
    app.run(debug=True)
