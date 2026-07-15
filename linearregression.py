import random

class SimpleLinearRegression:
    def __init__(self, learning_rate=0.01, epochs=1000):
        """
        Initialize the simple linear regression model.
        y = w * x + b
        """
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.w = 0.0  # Weight (slope)
        self.b = 0.0  # Bias (y-intercept)

    def fit(self, X, y):
        """
        Train the model using Gradient Descent.
        """
        n = len(X)
        print("Starting training...")
        print(f"Initial parameters: weight (w) = {self.w:.4f}, bias (b) = {self.b:.4f}")
        print("-" * 50)
        
        for epoch in range(1, self.epochs + 1):
            dw = 0.0  # Gradient w.r.t weight
            db = 0.0  # Gradient w.r.t bias
            total_loss = 0.0
            
            for i in range(n):
                xi = X[i]
                yi = y[i]
                
                # Predict and calculate error
                y_pred = self.w * xi + self.b
                error = yi - y_pred
                total_loss += error ** 2
                
                # Accumulate gradients
                dw += -2 * xi * error
                db += -2 * error
            
            # Average gradients and compute MSE loss
            dw /= n
            db /= n
            mse = total_loss / n
            
            # Update parameters
            self.w -= self.learning_rate * dw
            self.b -= self.learning_rate * db
            
            # Print progress every 100 epochs
            if epoch == 1 or epoch % 100 == 0 or epoch == self.epochs:
                print(f"Epoch {epoch:4d}/{self.epochs} | Loss (MSE): {mse:8.4f} | w: {self.w:8.4f} | b: {self.b:8.4f}")
                
        print("-" * 50)
        print("Training complete!")
        print(f"Final learned equation: y = {self.w:.4f} * x + {self.b:.4f}")

    def predict(self, X):
        """
        Predict target values for a list of inputs.
        """
        return [self.w * xi + self.b for xi in X]

# Example usage
if __name__ == "__main__":
    # Generate synthetic data with noise: y = 2.5 * x + 1.5
    random.seed(42)
    true_w = 2.5
    true_b = 1.5
    
    X_train = [random.uniform(0, 10) for _ in range(50)]
    y_train = [true_w * x + true_b + random.uniform(-1, 1) for x in X_train]
    
    print("Generated synthetic dataset:")
    print(f"Target underlying relation: y = {true_w} * x + {true_b} + noise")
    print("-" * 50)
    
    # Train the model
    model = SimpleLinearRegression(learning_rate=0.01, epochs=1000)
    model.fit(X_train, y_train)
    
    # Test predictions
    print("\nTesting Predictions:")
    X_test = [2.0, 5.0, 8.0]
    predictions = model.predict(X_test)
    for x, y_pred in zip(X_test, predictions):
        y_actual_clean = true_w * x + true_b
        print(f"For X = {x:.1f} | Predicted: {y_pred:8.4f} | Actual (Clean): {y_actual_clean:8.4f}")
