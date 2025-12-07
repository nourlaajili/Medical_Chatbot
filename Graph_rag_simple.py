# medical_rag_generation.py - VRAI RAG avec génération
import os
import re
from dotenv import load_dotenv
from neo4j import GraphDatabase
from langchain_core.runnables import Runnable

# Charger la configuration
load_dotenv()

# Configuration
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "nour1234")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")

print("🚀 Initialisation du Chatbot Médical RAG...")
print(f"📋 Modèle: {LLM_MODEL}")

if not GROQ_API_KEY:
    print("❌ ERREUR: GROQ_API_KEY manquante dans .env")
    exit()

# Classe GroqLLM
class GroqLLM(Runnable):
    def __init__(self, api_key, model=LLM_MODEL):
        from groq import Groq
        self.client = Groq(api_key=api_key)
        self.model = model
    
    def invoke(self, input, config=None):
        """Appeler Groq"""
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
    def __init__(self):
        # LLM pour génération
        self.llm = GroqLLM(api_key=GROQ_API_KEY, model=LLM_MODEL)
        
        # LLM pour génération Cypher (peut être le même)
        self.cypher_llm = GroqLLM(api_key=GROQ_API_KEY, model=LLM_MODEL)
        
        # Neo4j
        self.driver = GraphDatabase.driver(
            NEO4J_URI,
            auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
        )
        
        print("✅ Système RAG initialisé")
    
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
        for i, row in enumerate(results[:10], 1):  # Limiter à 10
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
        print("🔍 [1/3] Génération de la requête Cypher...")
        cypher = self.generate_cypher(question)
        print(f"   📝 Requête: {cypher[:100]}...")
        
        # Étape 2: Récupération
        print("💾 [2/3] Récupération des données...")
        results = self.execute_query(cypher)
        
        if results is None:
            return "❌ Erreur lors de la récupération des données."
        
        # Étape 3: Génération
        print("🧠 [3/3] Génération de la réponse...")
        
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
    
    def close(self):
        """Fermer les connexions"""
        self.driver.close()
        print("✅ Connexions fermées")

# Programme principal
if __name__ == "__main__":
    print("=" * 70)
    print("🤖 CHATBOT MÉDICAL RAG - Graph RAG avec LangChain")
    print("=" * 70)
    
    # Tester Groq
    try:
        from groq import Groq
        client = Groq(api_key=GROQ_API_KEY)
        test = client.chat.completions.create(
            messages=[{"role": "user", "content": "Bonjour"}],
            model=LLM_MODEL,
            max_tokens=10
        )
        print("✅ Groq: OK")
    except Exception as e:
        print(f"❌ Groq: {e}")
        exit()
    
    # Créer le chatbot
    bot = MedicalRAGChatbot()
    
    # Questions de test pour démontrer le RAG
    test_questions = [
        "Quels sont les diagnostics les plus fréquents chez les patients?",
        "Donne-moi une analyse des patients par genre",
        "Y a-t-il des patients avec des problèmes cardiaques?",
        "Quels sont les résultats de laboratoire pour le patient 10001?",
        "Quelle est la répartition des âges des patients?"
    ]
    
    print("\n🧪 DÉMONSTRATION DU RAG:")
    print("-" * 70)
    
    for i, q in enumerate(test_questions[:3], 1):  # Tester seulement 3
        print(f"\n📋 TEST {i}:")
        answer = bot.ask(q)
        print(f"\n🤖 RÉPONSE RAG:")
        print(answer)
        print("-" * 70)
    
    # Mode interactif
    print("\n💬 MODE INTERACTIF RAG (tapez 'quit' pour sortir)")
    print("=" * 70)
    
    while True:
        try:
            user_input = input("\n👤 Vous: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ['quit', 'exit', 'q', 'bye']:
                break
            
            answer = bot.ask(user_input)
            print(f"\n🤖 Assistant RAG:")
            print(answer)
            print("-" * 70)
            
        except KeyboardInterrupt:
            print("\n\nInterrompu")
            break
        except Exception as e:
            print(f"❌ Erreur: {e}")
    
    bot.close()
    print("\n👋 Au revoir!")