# chatbot_medical_complete.py
import streamlit as st
import pandas as pd
import plotly.express as px
import os
import re
from dotenv import load_dotenv
from neo4j import GraphDatabase
from langchain_core.runnables import Runnable

# ==================== CONFIGURATION ====================
load_dotenv()

# Configuration
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "medical123")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")

# ==================== SYSTÈME RAG ====================

class GroqLLM(Runnable):
    """Wrapper Groq compatible LangChain"""
    def __init__(self, api_key, model=LLM_MODEL):
        from groq import Groq
        self.client = Groq(api_key=api_key)
        self.model = model
    
    def invoke(self, input, config=None):
        """Méthode requise par Runnable"""
        if isinstance(input, dict):
            prompt = input.get("prompt", str(input))
        else:
            prompt = str(input)
        
        try:
            response = self.client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=self.model,
                temperature=0.2,
                max_tokens=500
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Erreur: {e}"

class MedicalRAGChatbot:
    """Système RAG médical complet"""
    def __init__(self):
        print("🚀 Initialisation du Chatbot Médical RAG...")
        
        if not GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY manquante dans .env")
        
        # LLM pour génération
        self.llm = GroqLLM(api_key=GROQ_API_KEY, model=LLM_MODEL)
        
        # LLM pour génération Cypher
        self.cypher_llm = GroqLLM(api_key=GROQ_API_KEY, model=LLM_MODEL)
        
        # Connexion Neo4j
        self.driver = GraphDatabase.driver(
            NEO4J_URI,
            auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
        )
        
        print(f"✅ Système RAG initialisé (Modèle: {LLM_MODEL})")
    
    def generate_cypher(self, question):
        """Générer une requête Cypher"""
        prompt = f"""
        Tu es un expert Neo4j médical. Génère une requête Cypher.
        
        SCHÉMA:
        - Patient: patient_id, gender, dob
        - Diagnosis: icd9_code, short_title, long_title
        - LabItem: itemid, label, fluid, category
        - LabEvent: value, valuenum, charttime
        - Relations: 
          * (Patient)-[:HAS_DIAGNOSIS]->(Diagnosis)
          * (Patient)-[:HAS_LAB_EVENT]->(LabEvent)
          * (LabEvent)-[:MEASURES]->(LabItem)
        
        QUESTION: {question}
        
        EXEMPLES:
        "Patients avec diabète" → MATCH (p:Patient)-[:HAS_DIAGNOSIS]->(d:Diagnosis) WHERE d.short_title CONTAINS 'diabetes' RETURN p.patient_id, d.icd9_code, d.short_title LIMIT 10
        "Statistiques patients" → MATCH (p:Patient) RETURN p.gender, count(p) as count ORDER BY count DESC
        "Analyse sanguine patient 10001" → MATCH (p:Patient {{patient_id: 10001}})-[:HAS_LAB_EVENT]->(e:LabEvent)-[:MEASURES]->(l:LabItem) RETURN l.label, e.value, e.valuenum, e.charttime LIMIT 20
        
        Retourne UNIQUEMENT la requête Cypher:
        """
        
        response = self.cypher_llm.invoke(prompt)
        
        # Nettoyer
        response = response.strip()
        if "```" in response:
            match = re.search(r'```(?:cypher)?\s*(.*?)\s*```', response, re.DOTALL)
            if match:
                response = match.group(1).strip()
        
        return response
    
    def execute_query(self, cypher_query):
        """Exécuter une requête Cypher"""
        try:
            with self.driver.session() as session:
                result = session.run(cypher_query)
                records = []
                for record in result:
                    records.append(dict(record))
                return records
        except Exception as e:
            print(f"⚠️ Erreur Cypher: {e}")
            return None
    
    def format_context_for_llm(self, results):
        """Formater les résultats pour le prompt LLM"""
        if not results:
            return "Aucune donnée trouvée dans la base."
        
        output = "📊 DONNÉES TROUVÉES:\n"
        for i, row in enumerate(results[:10], 1):
            output += f"\nEnregistrement {i}:\n"
            for key, value in row.items():
                output += f"  • {key}: {value}\n"
        
        if len(results) > 10:
            output += f"\n... et {len(results) - 10} autres enregistrements\n"
        
        return output
    
    def generate_medical_response(self, question, context):
        """Générer une réponse médicale avec LLM"""
        prompt = f"""
        RÔLE: Assistant médical expert
        TÂCHE: Analyser des données médicales et répondre à une question
        
        CONTEXTE DE LA BASE DE DONNÉES:
        {context}
        
        QUESTION DU PATIENT/UTILISATEUR:
        {question}
        
        INSTRUCTIONS:
        1. Analyse les données ci-dessus
        2. Donne une réponse professionnelle et utile
        3. Sois précis avec les données disponibles
        4. Si les données sont insuffisantes, propose des analyses supplémentaires
        5. Réponds en français
        
        FORMAT DE RÉPONSE:
        - Analyse des données
        - Interprétation médicale
        - Recommandations si applicable
        
        RÉPONSE MÉDICALE:
        """
        
        return self.llm.invoke(prompt)
    
    def ask(self, question):
        """Pipeline RAG complet"""
        print(f"\n👤 QUESTION: {question}")
        
        # Étape 1: Génération Cypher
        cypher = self.generate_cypher(question)
        print(f"📝 Requête Cypher: {cypher[:100]}...")
        
        # Étape 2: Récupération
        results = self.execute_query(cypher)
        
        if results is None:
            return "❌ Erreur lors de la récupération des données."
        
        # Étape 3: Génération
        context = self.format_context_for_llm(results)
        
        if not results:
            # Si pas de résultats, le LLM peut quand même répondre
            response = self.llm.invoke(
                f"Question médicale: {question}\n"
                "Je n'ai pas trouvé de données spécifiques dans ma base médicale. "
                "Donne une réponse générale et professionnelle en tant que médecin."
            )
        else:
            # Générer une réponse basée sur les données
            response = self.generate_medical_response(question, context)
        
        # Ajouter les métadonnées
        response += f"\n\n📊 Source: {len(results)} enregistrements trouvés"
        
        return response
    
    def get_statistics(self):
        """Obtenir des statistiques de la base"""
        stats = {}
        try:
            with self.driver.session() as session:
                # Patients
                result = session.run("MATCH (p:Patient) RETURN count(p) as count")
                stats["patients_total"] = result.single()["count"]
                
                # Patients féminins
                result = session.run("MATCH (p:Patient {gender: 'F'}) RETURN count(p) as count")
                stats["patients_female"] = result.single()["count"]
                
                # Diagnostics
                result = session.run("MATCH (d:Diagnosis) RETURN count(d) as count")
                stats["diagnoses_total"] = result.single()["count"]
                
                # Événements lab
                result = session.run("MATCH (e:LabEvent) RETURN count(e) as count")
                stats["labevents_total"] = result.single()["count"]
                
        except Exception as e:
            print(f"Erreur stats: {e}")
        
        return stats
    
    def close(self):
        """Fermer les connexions"""
        self.driver.close()

# ==================== INTERFACE STREAMLIT ====================

class MedicalChatbotApp:
    """Interface Streamlit pour le chatbot médical"""
    def __init__(self):
        st.set_page_config(
            page_title="Chatbot Médical - Santé Numérique",
            page_icon="🏥",
            layout="wide"
        )
        
        # Initialiser le système RAG
        try:
            self.rag_system = MedicalRAGChatbot()
            st.success("✅ Système RAG connecté avec succès")
        except Exception as e:
            st.error(f"❌ Erreur d'initialisation: {e}")
            self.rag_system = None
        
        # Initialiser l'état de session
        if "messages" not in st.session_state:
            st.session_state.messages = []
        
        if "example_question" not in st.session_state:
            st.session_state.example_question = None
    
    def display_sidebar(self):
        """Afficher la sidebar"""
        with st.sidebar:
            st.title("🏥 Configuration")
            
            # Informations système
            st.subheader("ℹ️ Informations système")
            st.write(f"**Modèle LLM:** {LLM_MODEL}")
            st.write(f"**Base de données:** Neo4j")
            st.write(f"**Architecture:** Graph RAG")
            
            # Afficher les statistiques
            if self.rag_system:
                try:
                    stats = self.rag_system.get_statistics()
                    st.write(f"**Patients:** {stats.get('patients_total', 'N/A')}")
                    st.write(f"**Patients féminins:** {stats.get('patients_female', 'N/A')}")
                    st.write(f"**Diagnostics:** {stats.get('diagnoses_total', 'N/A')}")
                    st.write(f"**Tests lab:** {stats.get('labevents_total', 'N/A')}")
                except:
                    pass
            
            st.divider()
            
            # Exemples de questions
            st.subheader("💡 Exemples de questions")
            
            examples = [
                "Combien de patients dans la base?",
                "Patients féminins vs masculins?",
                "Top 5 diagnostics les plus fréquents",
                "Donne les diagnostics du patient 10001",
                "Analyse des patients par âge",
                "Y a-t-il des patients avec hypertension?",
                "Statistiques des tests de laboratoire",
                "Quels patients ont des problèmes cardiaques?",
                "Distribution des diagnostics par genre",
                "Donne-moi un résumé de la base de données"
            ]
            
            for example in examples:
                if st.button(f"» {example}", key=f"ex_{example[:10]}", use_container_width=True):
                    st.session_state.example_question = example
                    st.rerun()
            
            st.divider()
            
            # Actions rapides
            st.subheader("⚡ Actions rapides")
            
            col1, col2 = st.columns(2)
            with col1:
                if st.button("🗑️ Effacer", help="Effacer l'historique", use_container_width=True):
                    st.session_state.messages = []
                    st.rerun()
            
            with col2:
                if st.button("🔄 Rafraîchir", help="Rafraîchir la page", use_container_width=True):
                    st.rerun()
            
            # Statistiques rapides
            if st.button("📊 Générer rapport", use_container_width=True):
                st.session_state.example_question = "Donne-moi un rapport complet des statistiques médicales"
                st.rerun()
            
            st.divider()
            
            # À propos
            st.subheader("📌 À propos")
            st.caption("""
            **Projet IA Santé Numérique**
            - Graph RAG avec Neo4j
            - LLM Groq pour la génération
            - Base de données MIMIC-III (démo)
            - Interface Streamlit
            
            **Fonctionnalités:**
            • Chat médical intelligent
            • Analyse de données en temps réel
            • Visualisations interactives
            • Génération de rapports
            """)
    
    def display_chat_interface(self):
        """Afficher l'interface de chat"""
        st.title("🤖 Chatbot Médical - Santé Numérique")
        st.caption("Powered by Groq LLM + Neo4j Graph RAG | Santé Numérique")
        
        # Vérifier si le système est prêt
        if not self.rag_system:
            st.error("❌ Système RAG non initialisé. Vérifiez votre configuration.")
            return
        
        # Gérer les exemples de questions
        if st.session_state.example_question:
            prompt = st.session_state.example_question
            st.session_state.example_question = None
        else:
            prompt = None
        
        # Afficher l'historique des messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        
        # Zone de saisie
        if prompt or (user_input := st.chat_input("Posez votre question médicale...")):
            if not prompt:
                prompt = user_input
            
            # Ajouter le message utilisateur
            st.session_state.messages.append({"role": "user", "content": prompt})
            
            # Afficher le message utilisateur
            with st.chat_message("user"):
                st.markdown(prompt)
            
            # Obtenir et afficher la réponse
            with st.chat_message("assistant"):
                with st.spinner("🔍 Recherche dans la base médicale..."):
                    try:
                        answer = self.rag_system.ask(prompt)
                    except Exception as e:
                        answer = f"❌ Erreur: {str(e)}"
                
                # Afficher la réponse
                st.markdown(answer)
                
                # Bouton pour copier
                if st.button("📋 Copier la réponse", key=f"copy_{len(st.session_state.messages)}"):
                    st.write("Réponse copiée dans le presse-papier!")
            
            # Ajouter la réponse à l'historique
            st.session_state.messages.append({"role": "assistant", "content": answer})
            
            # Forcer le rafraîchissement pour afficher le nouveau message
            st.rerun()
    
    def display_analytics_dashboard(self):
        """Afficher le tableau de bord analytique"""
        st.header("📈 Tableau de bord médical")
        
        if not self.rag_system:
            st.warning("⚠️ Système non disponible pour les analyses")
            return
        
        # Métriques principales
        st.subheader("📊 Métriques clés")
        
        try:
            stats = self.rag_system.get_statistics()
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("👥 Patients totaux", stats.get("patients_total", "N/A"))
            
            with col2:
                st.metric("👩 Patients féminins", stats.get("patients_female", "N/A"))
            
            with col3:
                st.metric("🏥 Diagnostics", stats.get("diagnoses_total", "N/A"))
            
            with col4:
                st.metric("🔬 Tests lab", stats.get("labevents_total", "N/A"))
        
        except Exception as e:
            st.error(f"Erreur lors du chargement des métriques: {e}")
        
        st.divider()
        
        # Visualisations
        st.subheader("📈 Visualisations")
        
        col_viz1, col_viz2 = st.columns(2)
        
        with col_viz1:
            if st.button("📊 Distribution par genre", use_container_width=True):
                try:
                    with self.rag_system.driver.session() as session:
                        result = session.run("MATCH (p:Patient) RETURN p.gender, count(*) as count")
                        data = [dict(record) for record in result]
                        if data:
                            df = pd.DataFrame(data)
                            fig = px.pie(df, values='count', names='gender',
                                        title="Distribution des patients par genre",
                                        color_discrete_sequence=px.colors.qualitative.Set2)
                            st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.error(f"Erreur: {e}")
        
        with col_viz2:
            if st.button("🏥 Top diagnostics", use_container_width=True):
                try:
                    query = """
                    MATCH (d:Diagnosis)<-[:HAS_DIAGNOSIS]-(p:Patient)
                    RETURN d.short_title, count(p) as patients
                    ORDER BY patients DESC
                    LIMIT 10
                    """
                    with self.rag_system.driver.session() as session:
                        result = session.run(query)
                        data = [dict(record) for record in result]
                        if data:
                            df = pd.DataFrame(data)
                            fig = px.bar(df, x='patients', y='short_title',
                                        title="Top 10 Diagnostics",
                                        orientation='h',
                                        color='patients',
                                        color_continuous_scale='viridis')
                            st.plotly_chart(fig, use_container_width=True)
                except Exception as e:
                    st.error(f"Erreur: {e}")
        
        # Données brutes
        st.divider()
        st.subheader("📄 Exploration des données")
        
        tab1, tab2, tab3 = st.tabs(["Patients", "Diagnostics", "Laboratoire"])
        
        with tab1:
            if st.button("Afficher 10 patients"):
                try:
                    with self.rag_system.driver.session() as session:
                        result = session.run("""
                        MATCH (p:Patient)
                        OPTIONAL MATCH (p)-[:HAS_DIAGNOSIS]->(d:Diagnosis)
                        RETURN p.patient_id, p.gender, p.dob, 
                               count(d) as nb_diagnostics
                        LIMIT 10
                        """)
                        data = [dict(record) for record in result]
                        if data:
                            df = pd.DataFrame(data)
                            st.dataframe(df, use_container_width=True)
                except Exception as e:
                    st.error(f"Erreur: {e}")
        
        with tab2:
            if st.button("Afficher 10 diagnostics"):
                try:
                    with self.rag_system.driver.session() as session:
                        result = session.run("""
                        MATCH (d:Diagnosis)<-[:HAS_DIAGNOSIS]-(p:Patient)
                        RETURN d.icd9_code, d.short_title, count(p) as patient_count
                        ORDER BY patient_count DESC
                        LIMIT 10
                        """)
                        data = [dict(record) for record in result]
                        if data:
                            df = pd.DataFrame(data)
                            st.dataframe(df, use_container_width=True)
                except Exception as e:
                    st.error(f"Erreur: {e}")
        
        with tab3:
            if st.button("Afficher 10 tests lab"):
                try:
                    with self.rag_system.driver.session() as session:
                        result = session.run("""
                        MATCH (e:LabEvent)-[:MEASURES]->(l:LabItem)
                        RETURN l.label, e.value, e.valuenum, e.charttime
                        LIMIT 10
                        """)
                        data = [dict(record) for record in result]
                        if data:
                            df = pd.DataFrame(data)
                            st.dataframe(df, use_container_width=True)
                except Exception as e:
                    st.error(f"Erreur: {e}")
        
        # Rapports générés
        st.divider()
        st.subheader("📋 Rapports générés")
        
        if st.button("🔄 Générer un rapport complet"):
            with st.spinner("Génération du rapport..."):
                try:
                    report_prompt = """
                    Donne-moi un rapport complet de la base de données médicale incluant:
                    1. Statistiques générales
                    2. Distribution par genre
                    3. Diagnostics les plus fréquents
                    4. Insights cliniques
                    5. Recommandations
                    """
                    report = self.rag_system.ask(report_prompt)
                    st.markdown(report)
                except Exception as e:
                    st.error(f"Erreur: {e}")
    
    def run(self):
        """Exécuter l'application"""
        self.display_sidebar()
        
        # Onglets principaux
        tab_chat, tab_analytics, tab_about = st.tabs(["💬 Chat médical", "📊 Analytics", "ℹ️ À propos"])
        
        with tab_chat:
            self.display_chat_interface()
        
        with tab_analytics:
            self.display_analytics_dashboard()
        
        with tab_about:
            st.header("À propos du projet")
            st.markdown("""
            ## 🏥 Chatbot Médical - Santé Numérique
            
            **Description:**
            Ce projet combine l'intelligence artificielle et les graphes de connaissances pour créer 
            un assistant médical intelligent capable d'analyser des données médicales complexes.
            
            **Architecture:**
            - **Graph RAG**: Combinaison de Neo4j (graphes) et de LLMs
            - **LLM**: Groq (llama-3.3-70b-versatile) pour la génération
            - **Base de données**: Neo4j avec données MIMIC-III
            - **Interface**: Streamlit pour l'interaction utilisateur
            
            **Fonctionnalités:**
            1. 💬 **Chat intelligent**: Questions-réponses médicales
            2. 🔍 **Recherche contextuelle**: Basée sur les données réelles
            3. 📊 **Analytique**: Visualisations et statistiques
            4. 🏥 **Expertise médicale**: Réponses professionnelles
            
            **Technologies utilisées:**
            - Python
            - LangChain
            - Neo4j
            - Streamlit
            - Plotly
            - Groq API
            
            **Base de données:**
            Données MIMIC-III (version démo) incluant:
            - 100 patients
            - 581 diagnostics
            - 1000+ événements de laboratoire
            
            **Auteurs:**
            Projet réalisé dans le cadre du cours d'IA en santé numérique.
            """)
            
            # Information de configuration
            with st.expander("🔧 Configuration technique"):
                st.code(f"""
                NEO4J_URI: {NEO4J_URI}
                NEO4J_USERNAME: {NEO4J_USERNAME}
                LLM_MODEL: {LLM_MODEL}
                GROQ_API_KEY: {'✓ Configuré' if GROQ_API_KEY else '✗ Manquant'}
                """)
            
            # Instructions d'utilisation
            with st.expander("📖 Guide d'utilisation"):
                st.markdown("""
                ### Comment utiliser le chatbot:
                1. **Posez une question** dans l'onglet Chat
                2. **Utilisez les exemples** dans la sidebar
                3. **Explorez les données** dans l'onglet Analytics
                4. **Générez des rapports** automatiquement
                
                ### Exemples de questions:
                - "Combien de patients féminins?"
                - "Quels sont les diagnostics les plus fréquents?"
                - "Donne les informations du patient 10001"
                - "Analyse des tests de laboratoire"
                - "Y a-t-il des patients avec hypertension?"
                
                ### Fonctionnalités avancées:
                - **Graph RAG**: Le système comprend les relations entre patients, diagnostics et tests
                - **Génération contextuelle**: Réponses basées sur les données réelles
                - **Visualisations**: Graphiques interactifs pour l'analyse
                """)

# ==================== LANCEMENT DE L'APPLICATION ====================

if __name__ == "__main__":
    # Vérifier les dépendances
    try:
        import streamlit
        import plotly
        import pandas
        from groq import Groq
        
        # Tester la connexion Groq
        if GROQ_API_KEY:
            client = Groq(api_key=GROQ_API_KEY)
            test = client.chat.completions.create(
                messages=[{"role": "user", "content": "Test"}],
                model=LLM_MODEL,
                max_tokens=5
            )
        
        # Lancer l'application
        app = MedicalChatbotApp()
        app.run()
        
    except ImportError as e:
        print(f"❌ Dépendances manquantes: {e}")
        print("\nInstallez avec:")
        print("pip install streamlit plotly pandas groq neo4j python-dotenv langchain-core")
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        print("\nVérifiez votre configuration dans le fichier .env")