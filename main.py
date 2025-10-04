import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from google.colab import drive
import matplotlib.pyplot as plt
import seaborn as sns

drive.mount('/content/drive')

df = pd.read_csv('/content/drive/MyDrive/ig_data.csv')
df2 = pd.read_csv('/content/drive/MyDrive/subigdata.csv')
print(df)

x1 = np.log(df2['views'].values.reshape(-1, 1)) # Reshape x1 to be 2D
y1 = np.log(df2['followers'].values)

week_days = { 'sun' : 1, 'mon' : 2, 'tue' : 3, 'wed' : 4, 'thurs' : 5, 'fri' : 6, 'sat' : 7 }
post_types = { 'reel' : 1, 'post' : 2 }
df['post_type'] = df['post_type'].str.strip()

df.replace({'day_posted' : week_days }, inplace = True)
df.replace({'post_type' : post_types }, inplace = True)

df.dropna(inplace = True)
df.drop('post_id', axis=1, inplace=True)



y = df['views']
model = LinearRegression() # Initialize the model here
model.fit(x1,y1) # Fit the model here
df['followers'] = (np.clip(np.exp(model.predict(np.log(y.values.reshape(-1, 1)))), 0, 50000)) # This line predicts on the training data, you might want to predict on test data later
x = df[['day_posted', 'post_type', 'mentions', 'followers']]

x_train, x_test, y_train, y_test = train_test_split( x, y, test_size = 0.2, random_state = 42, shuffle = True)

test = np.array([[7, 1, 0,40]])
deg = [1, 2, 3, 4, 5, 6, 7]
mse = []
test_predictions = {}

for d in deg :
    poly = PolynomialFeatures( degree = d, include_bias = True)
    X = poly.fit_transform(x_train)
    ig_model = LinearRegression()
    ig_model.fit(X, y_train)
    y_pred_test = ig_model.predict(poly.transform(x_test))
    mse.append((d, r2_score(y_test, y_pred_test), mean_squared_error(y_test, y_pred_test)))
    test_predictions[d] = ig_model.predict(poly.transform(test))


for err in mse :
    print(f"Degree: {err[0]}, R2 Score: {err[1]}, MSE: {err[2]}")

for d, pred in test_predictions.items():
    print(f"Prediction for test data with degree {d}: {pred}")


corr = df.corr(numeric_only=True)
plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.show()


for col in x.columns:
    plt.scatter(x[col], y, c = np.random.rand(len(x)), cmap = 'coolwarm') # Corrected size of c
    plt.xlabel(col)
    plt.ylabel('views')
    plt.title(f'Scatter plot of {col} vs views')
    plt.colorbar(label = 'value' )
    plt.show()
