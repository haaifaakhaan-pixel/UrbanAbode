import pandas as pd
from sklearn.linear_model import LinearRegression

data = {
    'Size': [1500, 1800, 2400, 3000, 3500, 4000, 4500, 5000],
    'Rooms': [2, 3, 3, 4, 4, 5, 5, 6],
    'Price': [300000, 400000, 450000, 600000, 650000, 800000, 850000, 950000]
}

df = pd.DataFrame(data)

X = df[['Size', 'Rooms']]
y = df['Price']

model = LinearRegression()
model.fit(X, y)

print(model.predict([[3200, 4]]))