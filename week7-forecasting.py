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

# As well as the date, tell the model which weekday each point falls on.
# Seven extra columns, one per weekday, holding 1 on that day and 0 otherwise.
X = np.column_stack([day[:split]] + [(day[:split] % 7 == k).astype(float) for k in range(7)])
beta, *_ = np.linalg.lstsq(X, train, rcond=None)
 
Xt   = np.column_stack([day[split:]] + [(day[split:] % 7 == k).astype(float) for k in range(7)])
better = Xt @ beta

# Report the MAE for the trend + weekday model.
print(f"{'Trend + weekday':<25} {mae(test, better):>10.2f}")
