# =====================================================================
# A VERY BASIC MACHINE LEARNING ALGORITHM: LINEAR REGRESSION FROM SCRATCH
# =====================================================================
#
# WHAT IS THIS?
# This code teaches a computer to find a mathematical rule that connects
# an input (X) to an output (Y).
#
# THE DATASET:
# We will use a tiny, simple dataset where the true relationship is:
# Y = 2 * X (Y is always exactly double X).

X = [1.0, 2.0, 3.0, 4.0]  # input data
y = [2.0, 4.0, 6.0, 8.0]  # output labels

# STEP 1: INITIAL GUESSES (PARAMETERS)
# Rule equation: Y = (Weight * X) + Bias
weight = 0.0
bias = 0.0

# STEP 2: TRAINING SETTINGS (HYPERPARAMETERS)
learning_rate = 0.05
epochs = 100

print("Starting training...")
print(f"Initial rule guess: Y = {weight:.2f} * X + {bias:.2f}")
print("-" * 70)

# STEP 3: THE TRAINING LOOP
for epoch in range(1, epochs + 1):
    gradient_w = 0.0
    gradient_b = 0.0
    total_squared_error = 0.0
    n = len(X)

    for i in range(n):
        xi = X[i]
        yi = y[i]
        
        # A. Make prediction
        prediction = (weight * xi) + bias
        
        # B. Calculate error
        error = yi - prediction
        
        # C. Track error metric (Mean Squared Error)
        total_squared_error += error ** 2
        
        # D. Calculate gradients (direction and magnitude of adjustment)
        gradient_w += -2.0 * xi * error
        gradient_b += -2.0 * error
        
    avg_gradient_w = gradient_w / n
    avg_gradient_b = gradient_b / n
    mse = total_squared_error / n
    
    # E. Update parameters using Gradient Descent
    weight = weight - (learning_rate * avg_gradient_w)
    bias = bias - (learning_rate * avg_gradient_b)
    
    # Print progress every 10 epochs
    if epoch == 1 or epoch % 10 == 0:
        print(f"Epoch {epoch:3d} | Average Error (MSE): {mse:8.4f} | Learned Weight: {weight:6.4f} | Learned Bias: {bias:6.4f}")

print("-" * 70)
print("Training Complete!")
print(f"Final learned rule: Y = {weight:.4f} * X + {bias:.4f}")

# STEP 4: PREDICTING UNSEEN DATA
test_x = 5.0
predicted_y = (weight * test_x) + bias

print("\nTesting Prediction:")
print(f"If input (X) is: {test_x}")
print(f"Predicted output (Y) is: {predicted_y:.4f} (Expected answer: 10.0000)")
