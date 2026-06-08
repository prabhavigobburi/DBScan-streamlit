import pandas as pd
import pickle
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('Mall_Customers.csv')

X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = DBSCAN(eps=0.5, min_samples=5)
model.fit(X_scaled)

with open('dbscan_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print('dbscan_model.pkl created successfully')
