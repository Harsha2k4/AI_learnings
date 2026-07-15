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
#
# Our goal is to start with a guess of 0.0 for the relationship, and
# let the computer learn the correct relationship (Weight = 2, Bias = 0)
# on its own by looking at the data repeatedly.

# X is our input data (e.g., hours studied)
X = [1.0, 2.0, 3.0, 4.0]

# Y is the correct answer we want to predict (e.g., test scores)
y = [2.0, 4.0, 6.0, 8.0]


# =====================================================================
# STEP 1: INITIAL GUESSES (PARAMETERS)
# =====================================================================
# The computer represents its rule using the equation: Y = (Weight * X) + Bias
#
# Weight: Controls the slope/multiplier (e.g., "multiply study hours by 2")
# Bias: Controls the starting offset (e.g., "add 0 points to start")
#
# We start both at 0.0 because the computer doesn't know the rule yet.
weight = 0.0
bias = 0.0


# =====================================================================
# STEP 2: TRAINING SETTINGS (HYPERPARAMETERS)
# =====================================================================
# learning_rate: Controls how big of a correction step the computer takes 
# when it makes a mistake. If it's too high, the updates might overshoot. 
# If it's too low, training will take forever.
learning_rate = 0.05

# epochs: The number of times the computer will read through our entire 
# list of X and Y data points to adjust its guesses.
epochs = 100


print("Starting training...")
print(f"Initial rule guess: Y = {weight:.2f} * X + {bias:.2f}")
print("-" * 70)


# =====================================================================
# STEP 3: THE TRAINING LOOP
# =====================================================================
# The computer looks at the data 'epochs' times, measuring its mistakes
# and correcting its Weight and Bias after each pass.
for epoch in range(1, epochs + 1):
    
    # We create variables to store:
    # 1. How much we should change the weight (gradient_w)
    # 2. How much we should change the bias (gradient_b)
    # 3. The total error of this run to see if we are improving (total_error)
    gradient_w = 0.0
    gradient_b = 0.0
    total_squared_error = 0.0
    
    n = len(X)  # The number of data points (4 in our case)

    # Look at each individual pair of (X, Y) points
    for i in range(n):
        xi = X[i]
        yi = y[i]
        
        # A. Make a prediction using the current weight and bias guess
        prediction = (weight * xi) + bias
        
        # B. Calculate the prediction error (mistake)
        # Error = Correct Answer - Computer's Prediction
        # - If error is positive: The prediction was too low.
        # - If error is negative: The prediction was too high.
        error = yi - prediction
        
        # C. Track the squared error
        # We square the error (error * error) to make it positive. This prevents
        # positive and negative errors from canceling each other out.
        total_squared_error += error ** 2
        
        # D. Calculate how to adjust the weight and bias (Gradients)
        # Gradients tell us the direction and size of the error.
        # - For weight: The error is scaled by the input (xi) because changing the 
        #   weight has a bigger effect when xi is larger.
        # - For bias: The error is not scaled by xi because bias is added directly.
        # The '-2' comes from the mathematical derivative of the squared error.
        gradient_w += -2.0 * xi * error
        gradient_b += -2.0 * error
        
    # Average the gradients and the error over all 4 samples
    avg_gradient_w = gradient_w / n
    avg_gradient_b = gradient_b / n
    mse = total_squared_error / n
    
    # E. Update the Weight and Bias (Gradient Descent)
    # We subtract the gradient because we want to move opposite to the error direction
    # (downwards toward zero error). We scale it by the learning rate.
    weight = weight - (learning_rate * avg_gradient_w)
    bias = bias - (learning_rate * avg_gradient_b)
    
    # Print the computer's current learning progress every 10 epochs
    if epoch == 1 or epoch % 10 == 0:
        print(f"Epoch {epoch:3d} | Average Error (MSE): {mse:8.4f} | Learned Weight: {weight:6.4f} | Learned Bias: {bias:6.4f}")

print("-" * 70)
print("Training Complete!")
print(f"Final learned rule: Y = {weight:.4f} * X + {bias:.4f}")
print("True underlying rule: Y = 2.0000 * X + 0.0000")


# =====================================================================
# STEP 4: PREDICTING UNSEEN DATA
# =====================================================================
# Now we test if the computer can use its learned rule to predict the output
# for an input it has never seen during training (like X = 5.0).
test_x = 5.0
predicted_y = (weight * test_x) + bias

print("\nTesting Prediction:")
print(f"If input (X) is: {test_x}")
print(f"Predicted output (Y) is: {predicted_y:.4f} (Expected answer: 10.0000)")
