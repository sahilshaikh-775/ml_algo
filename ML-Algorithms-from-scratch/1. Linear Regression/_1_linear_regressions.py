import numpy as np

class LinearRegression:
    """
    Simple Linear Regression Implementation from Scratch
    
    Linear regression is used when we want to predict a target variable
    using a single feature (independent variable).
    
    Formula: y = b0 + b1*x
    where:
        y = target variable (dependent variable)
        x = independent variable (feature)
        b0 = intercept (bias term)
        b1 = slope (coefficient)
    """
    
    def __init__(self):
        """Initialize the Linear Regression model"""
        self.coefficients = None
        self.intercept = None
    
    def fit(self, X, y):
        """
        Train the linear regression model using the Normal Equation
        
        Parameters:
        -----------
        X : numpy array of shape (n_samples, 1) or (n_samples,)
            Training data with single feature
        y : numpy array of shape (n_samples,)
            Target values
            
        The Normal Equation: θ = (X^T * X)^(-1) * X^T * y
        """
        # Add bias term (column of ones) for the intercept
        X_with_bias = np.hstack((np.ones((X.shape[0], 1)), X))
        
        # Calculate coefficients using the Normal Equation
        # θ = (X^T * X)^(-1) * X^T * y
        self.coefficients = np.linalg.inv(X_with_bias.T @ X_with_bias) @ X_with_bias.T @ y
        
        # Separate intercept from feature coefficient for clarity
        self.intercept = self.coefficients[0]
        self.feature_coefficients = self.coefficients[1:]
    
    def predict(self, X):
        """
        Make predictions using the trained model
        
        Parameters:
        -----------
        X : numpy array of shape (n_samples, 1) or (n_samples,)
            Data to make predictions on
            
        Returns:
        --------
        predictions : numpy array of shape (n_samples,)
            Predicted values
        """
        # Add bias term for prediction
        X_with_bias = np.hstack((np.ones((X.shape[0], 1)), X))
        
        # Calculate predictions: y = X * θ
        return X_with_bias @ self.coefficients
    
    def get_coefficients(self):
        """
        Get the model coefficients
        
        Returns:
        --------
        dict : Dictionary containing intercept and slope
        """
        return {
            'intercept': self.intercept,
            'slope': self.feature_coefficients[0] if len(self.feature_coefficients) > 0 else None
        }
    
    def score(self, X, y):
        """
        Calculate R² (coefficient of determination) score
        
        Parameters:
        -----------
        X : numpy array of shape (n_samples, 1) or (n_samples,)
            Test data
        y : numpy array of shape (n_samples,)
            True values
            
        Returns:
        --------
        r2_score : float
            R² score (1.0 is perfect prediction)
        """
        y_pred = self.predict(X)
        
        # Calculate R² = 1 - (SS_res / SS_tot)
        ss_res = np.sum((y - y_pred) ** 2)  # Residual sum of squares
        ss_tot = np.sum((y - np.mean(y)) ** 2)  # Total sum of squares
        
        r2_score = 1 - (ss_res / ss_tot)
        return r2_score


"""
USAGE EXAMPLE 1: Simple Linear Regression with Single Feature

import numpy as np

# Sample data: Predicting salary based on years of experience
X_train = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]).reshape(-1, 1)  # Years of experience
y_train = np.array([30000, 35000, 40000, 45000, 50000, 55000, 60000, 65000, 70000, 75000])  # Salary

# Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
X_test = np.array([11, 12, 15]).reshape(-1, 1)  # 11, 12, and 15 years of experience
predictions = model.predict(X_test)
print("Predicted salaries:", predictions)

# Get coefficients
coeffs = model.get_coefficients()
print(f"Intercept: ${coeffs['intercept']:.2f}")
print(f"Slope: ${coeffs['slope']:.2f} per year")
"""

"""
USAGE EXAMPLE 2: Using Real Dataset (Diabetes Dataset - Single Feature)

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

# Load the diabetes dataset
data = load_diabetes()
# Use only the first feature (BMI) for simple linear regression
X, y = data.data[:, 2:3], data.target  # Taking only BMI column

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train the linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Calculate R² score
r2 = model.score(X_test, y_test)
print(f"R² Score: {r2:.4f}")

# Display coefficients
coeffs = model.get_coefficients()
print(f"\nIntercept: {coeffs['intercept']:.2f}")
print(f"Slope: {coeffs['slope']:.2f}")
"""
