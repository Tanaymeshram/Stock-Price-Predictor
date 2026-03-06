import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

print("Downloading stock data...")

# download stock data
data = yf.download("AAPL", start="2020-01-01", end="2024-01-01")

data = data[['Close']]

# create prediction column
data['Prediction'] = data['Close'].shift(-5)

X = np.array(data.drop(['Prediction'], axis=1))[:-5]
y = np.array(data['Prediction'])[:-5]

# train model
model = LinearRegression()
model.fit(X, y)

print("Model trained successfully!")

# predict next 5 days
last_prices = np.array(data[['Close']].tail(5))
predictions = model.predict(last_prices)

print("\nPredicted Prices:")
for i, p in enumerate(predictions):
    print(f"Day {i+1}: {p:.2f}")

# create HTML report
html_content = f"""
<html>
<head>
<title>Stock Price Prediction</title>
<style>
body {{
font-family: Arial;
background-color: #f4f4f4;
text-align: center;
}}
table {{
margin: auto;
border-collapse: collapse;
}}
th, td {{
padding: 10px;
border: 1px solid black;
}}
h1 {{
color: darkblue;
}}
</style>
</head>

<body>

<h1>Stock Price Prediction Report</h1>

<h2>Predicted Prices for Next 5 Days</h2>

<table>
<tr>
<th>Day</th>
<th>Predicted Price</th>
</tr>
"""

for i, p in enumerate(predictions):
    html_content += f"<tr><td>Day {i+1}</td><td>{p:.2f}</td></tr>"

html_content += """
</table>

</body>
</html>
"""

# save HTML file
with open("report.html", "w") as file:
    file.write(html_content)

print("\nHTML report generated: report.html")
print("Open this file in your browser.")