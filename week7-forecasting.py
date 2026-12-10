"Philip Berg"

import numpy as np
import matplotlib.pyplot as plt
 
rng = np.random.default_rng(42)     # fixed seed so your numbers match mine
DAYS = 365
 
day    = np.arange(DAYS)
trend  = 100 + 0.15 * day                    # slow steady growth over the year
weekly = 20 * np.sin(2 * np.pi * day / 7)    # busy midweek, quiet at weekends
noise  = rng.normal(0, 8, DAYS)              # randomness nothing can predict
 
volume = trend + weekly + noise
 
# Train on the first 300 days, hold back the last 65 to test on.
# The model never sees the test days while it is learning.
split = 300
train, test = volume[:split], volume[split:]
mean_predictions = np.full(test.shape, np.mean(train))
yesterday_predictions = volume[split - 1:-1]
last_week_predictions = volume[split - 7:-7]

# Plot the full year.
plt.figure(figsize=(10, 5))
plt.plot(day, volume)
plt.plot(day[split:], mean_predictions, label="Training mean")
plt.plot(day[split:], yesterday_predictions, label="Tomorrow = today")
plt.plot(day[split:], last_week_predictions, label="Same weekday last week")
plt.xlabel("Day")
plt.ylabel("Volume")
plt.title("Full Year Volume Forecast Data")
plt.legend()
plt.tight_layout()

# Plot the first 30 days in a separate figure.
plt.figure(figsize=(10, 5))
plt.plot(day[:30], volume[:30])
plt.xlabel("Day")
plt.ylabel("Volume")
plt.title("First 30 Days of Volume Data")
plt.tight_layout()

plt.show()

def mae(actual, predicted):
    """Mean absolute error - on average, how many orders were we off by?"""
    return np.mean(np.abs(np.asarray(actual) - np.asarray(predicted)))

print(f"{'Forecast method':<25} {'Test MAE':>10}")
print("-" * 36)
print(f"{'Training mean':<25} {mae(test, mean_predictions):>10.2f}")
print(f"{'Tomorrow = today':<25} {mae(test, yesterday_predictions):>10.2f}")
print(f"{'Same weekday last week':<25} {mae(test, last_week_predictions):>10.2f}")

# Fit a straight line through the training data: volume = m * day + c
coef   = np.polyfit(day[:split], train, 1)
linreg = np.polyval(coef, day[split:])
print(f"{'Linear regression':<25} {mae(test, linreg):>10.2f}")


X_train_poor = (day[:split] / 365.0).reshape(-1, 1)
X_test_poor  = (day[split:] / 365.0).reshape(-1, 1)



"----------------------------Part 2: Neural Network-------------------------------"
from tensorflow import keras
from tensorflow.keras import layers
 
# Scale the day number down so it sits in a similar range to the 0/1 weekday
# flags. Networks train badly when one input is 300x larger than the others.
def features(d):
    return np.column_stack([d / 365.0] + [(d % 7 == k).astype(float) for k in range(7)])
 
X_train, X_test = features(day[:split]), features(day[split:])
 
model = keras.Sequential([
    layers.Input(shape=(8,)),                   # 1 time value + 7 weekday flags
    layers.Dense(128, activation='relu'),
    layers.Dense(64, activation='relu'),
    layers.Dense(1)                             # one number out - no softmax,
                                                # we are predicting a quantity
])
 
# 'mae' is the same score you used in Part 1, so the numbers are comparable
model.compile(optimizer='adam', loss='mse', metrics=['mae'])
model.fit(X_train, train, epochs=300, verbose=0)
nn_predictions = model.predict(X_test, verbose=0).flatten()
print(f"{'Neural network':<25} {mae(test, nn_predictions):>10.2f}")
