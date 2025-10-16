import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load Data 
df = pd.read_csv('framingham.csv')

# Preprocessing: Handle Missing Values 
# Fill missing numeric columns with median 
cols_to_fill = ['glucose', 'education', 'cigsPerDay', 'BPMeds', 'totChol', 'BMI', 'heartRate']
for col in cols_to_fill:
    if col in df.columns:
        df[col].fillna(df[col].median(), inplace=True)

# Drop 'education' column 
if 'education' in df.columns:
    df.drop('education', axis=1, inplace=True)

#  Feature/Target Split 
if 'TenYearCHD' not in df.columns:
    raise KeyError("Target column 'TenYearCHD' not found in dataset.")

X = df.drop('TenYearCHD', axis=1)
y = df['TenYearCHD']

#  Save the Feature Order 
FEATURE_ORDER = list(X.columns)
print("Training features used:", FEATURE_ORDER)

# Train/Test Split 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Model Training: Random Forest 
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_leaf=5,
    random_state=42,
    class_weight='balanced'
)
model.fit(X_train, y_train)

#  Save Model and Feature Order 
with open('model.pkl', 'wb') as file:
    pickle.dump(model, file)

with open('feature_order.pkl', 'wb') as f:
    pickle.dump(FEATURE_ORDER, f)

print("✅ Model trained successfully and saved as model.pkl & feature_order.pkl.")
