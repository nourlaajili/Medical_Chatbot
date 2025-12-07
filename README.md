# 🏥 Chatbot Médical - Santé Numérique

## 📋 Description
Chatbot médical intelligent utilisant Graph RAG (Neo4j + LangChain) pour l'analyse de données médicales.

## 🎯 Fonctionnalités
- 💬 Chat médical intelligent avec RAG
- 🧠 Génération de réponses avec Groq LLM
- 📊 Visualisations interactives
- 🏥 Analyse de données MIMIC-III
- 🔗 Graph RAG avec Neo4j

## 🚀 Installation

### 1. Prérequis
- Python 3.10+
- Neo4j Desktop
- Compte Groq (gratuit)

### 2. Cloner le projet
```bash
git clone https://github.com/votre-username/projet-ia-sante.git
cd projet-ia-sante


3. Créer l'environnement virtuel
bash
python -m venv venv
# Windows
venv\Scripts\activate
# Mac/Linux
source venv/bin/activate


4. Installer les dépendances
bash
pip install -r requirements.txt


5. Configuration
Copier .env.example en .env

Configurer Neo4j et Groq dans .env

Importer les données CSV dans Neo4j


6. Lancer l'application
bash
streamlit run chatbot_medical_complete.py



📁 Structure du projet
text
projet-ia-sante/
├── chatbot_medical_complete.py  # Application principale
├── database.py                  # Import des données Neo4j
├── config.py                    # Configuration
├── requirements.txt             # Dépendances
├── .env.example                 # Template variables d'environnement
├── data/                        # Données CSV
└── README.md                    # Documentation




🔧 Technologies utilisées
LangChain : Framework LLM

Neo4j : Base de données graphe

Groq : LLM (llama-3.3-70b-versatile)

Streamlit : Interface web

Plotly : Visualisations

Base de données
Données MIMIC-III (version démo) :

100 patients

581 diagnostics

1000+ événements de laboratoire