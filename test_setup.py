from neo4j import GraphDatabase

def test_connection():
    URI = "bolt://localhost:7687"
    USERNAME = "neo4j"
    PASSWORD = "nour1234"  # ← Votre mot de passe
    
    print("🔍 Test de connexion à Neo4j...")
    print(f"URI: {URI}")
    print(f"Username: {USERNAME}")
    
    try:
        driver = GraphDatabase.driver(URI, auth=(USERNAME, PASSWORD))
        with driver.session() as session:
            result = session.run("RETURN '✅ Connexion réussie à Neo4j!' AS message")
            print(result.single()["message"])
            
            # Tester une requête simple
            result = session.run("MATCH (n) RETURN count(n) AS count")
            count = result.single()["count"]
            print(f"Nombre de nœuds dans la base: {count}")
        
        driver.close()
        return True
    except Exception as e:
        print(f"❌ Erreur: {e}")
        print("\nVérifiez que:")
        print("1. Neo4j Desktop est ouvert")
        print("2. Votre instance 'medical-db' est démarrée (bouton vert)")
        print("3. Le mot de passe est correct")
        print("4. L'URI est bolt://localhost:7687")
        return False

if __name__ == "__main__":
    test_connection()