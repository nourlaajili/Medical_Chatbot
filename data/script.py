# minimal_mimic.py
import pandas as pd
import requests
import os

# Download just the essential files
files = {
    "PATIENTS.csv": "https://physionet.org/files/mimiciii-demo/1.4/PATIENTS.csv",
    "LABEVENTS.csv": "https://physionet.org/files/mimiciii-demo/1.4/LABEVENTS.csv",
    "DIAGNOSES_ICD.csv": "https://physionet.org/files/mimiciii-demo/1.4/DIAGNOSES_ICD.csv",
    "PRESCRIPTIONS.csv": "https://physionet.org/files/mimiciii-demo/1.4/PRESCRIPTIONS.csv",
    "Chartevents.csv": "https://physionet.org/files/mimiciii-demo/1.4/CHARTEVENTS.csv"
}

print("Downloading essential MIMIC-III files...")
for name, url in files.items():
    if not os.path.exists(name):
        print(f"Downloading {name}...")
        response = requests.get(url)
        with open(name, 'wb') as f:
            f.write(response.content)
        print(f"✅ {name} downloaded")

# Load the data
patients = pd.read_csv('PATIENTS.csv')
labs = pd.read_csv('LABEVENTS.csv')
diagnoses = pd.read_csv('DIAGNOSES_ICD.csv')

print(f"\n✅ Data loaded:")
print(f"Patients: {len(patients)}")
print(f"Lab results: {len(labs)} (numerical data!)")
print(f"Diagnoses: {len(diagnoses)}")

# Show sample
print("\n📊 Sample lab data:")
print(labs[['subject_id', 'itemid', 'valuenum', 'valueuom']].head())

# Basic Graph RAG setup
print("\n🧠 Building simple graph...")

# Create patient nodes with their lab values
graph_data = []
for _, patient in patients.head(10).iterrows():
    pid = patient['subject_id']
    
    # Get patient's labs
    patient_labs = labs[labs['subject_id'] == pid].head(3)
    for _, lab in patient_labs.iterrows():
        if pd.notna(lab['valuenum']):
            graph_data.append({
                'patient': pid,
                'lab_test': lab['itemid'],
                'value': lab['valuenum'],
                'unit': lab.get('valueuom', '')
            })

print(f"Created {len(graph_data)} graph edges")

# Query example
print("\n🔍 Example query: Find patients with creatinine > 1.2")
creatinine_patients = labs[
    (labs['itemid'] == 50912) &  # Creatinine item ID
    (labs['valuenum'] > 1.2)
]['subject_id'].unique()
print(f"Patients: {creatinine_patients[:5]}")

print("\n✅ Ready for Graph RAG!")