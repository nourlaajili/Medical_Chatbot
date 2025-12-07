import pandas as pd
from neo4j import GraphDatabase
from config import NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, DATA_DIR
import os

class Neo4jDatabase:
    def __init__(self):
        self.driver = GraphDatabase.driver(
            NEO4J_URI, 
            auth=(NEO4J_USERNAME, NEO4J_PASSWORD),
            max_connection_lifetime=7200
        )
    
    def close(self):
        self.driver.close()
    
    def test_connection(self):
        with self.driver.session() as session:
            result = session.run("RETURN 'Connected to Neo4j' AS message")
            return result.single()["message"]
    
    def create_constraints(self):
        """Créer les contraintes d'unicité"""
        constraints = [
            "CREATE CONSTRAINT patient_id IF NOT EXISTS FOR (p:Patient) REQUIRE p.patient_id IS UNIQUE",
            "CREATE CONSTRAINT admission_id IF NOT EXISTS FOR (a:Admission) REQUIRE a.admission_id IS UNIQUE",
            "CREATE CONSTRAINT diagnosis_code IF NOT EXISTS FOR (d:Diagnosis) REQUIRE d.icd9_code IS UNIQUE",
            "CREATE CONSTRAINT lab_item_id IF NOT EXISTS FOR (l:LabItem) REQUIRE l.itemid IS UNIQUE"
        ]
        
        with self.driver.session() as session:
            for constraint in constraints:
                try:
                    session.run(constraint)
                except Exception as e:
                    print(f"Note: {e}")
    
    def import_patients(self):
        """Importer les patients"""
        file_path = os.path.join(DATA_DIR, "PATIENTS.csv")
        print(f"Lecture du fichier: {file_path}")
        
        df = pd.read_csv(file_path)
        
        # Afficher les colonnes pour debug
        print("Colonnes disponibles:", df.columns.tolist())
        
        # Normaliser les noms de colonnes en minuscules
        df.columns = df.columns.str.lower().str.strip()
        print("Colonnes normalisées:", df.columns.tolist())
        
        # Identifier la colonne ID
        id_column = 'subject_id' if 'subject_id' in df.columns else 'subjectid'
        
        if id_column not in df.columns:
            print(f"ERREUR: Colonne {id_column} non trouvée")
            print("Colonnes disponibles après normalisation:", df.columns.tolist())
            return
        
        # NETTOYAGE DES DONNÉES
        # 1. Supprimer les lignes où subject_id est null
        initial_count = len(df)
        df = df[df[id_column].notna()]
        print(f"  Suppression des lignes avec {id_column} null: {initial_count} -> {len(df)}")
        
        # 2. Convertir subject_id en entier
        df[id_column] = pd.to_numeric(df[id_column], errors='coerce').dropna().astype(int)
        
        # 3. Nettoyer les dates
        date_columns = ['dob', 'dod', 'dod_hosp', 'dod_ssn']
        for col in date_columns:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors='coerce')
        
        # 4. Convertir expire_flag en entier si existe
        if 'expire_flag' in df.columns:
            df['expire_flag'] = pd.to_numeric(df['expire_flag'], errors='coerce').fillna(0).astype(int)
        
        print(f"  Import de {len(df)} patients après nettoyage...")
        
        query = f"""
        UNWIND $rows AS row
        MERGE (p:Patient {{patient_id: row.{id_column}}})
        SET p.gender = COALESCE(row.gender, 'Unknown'),
            p.dob = CASE WHEN row.dob IS NOT NULL THEN datetime(row.dob) ELSE null END,
            p.dod = CASE WHEN row.dod IS NOT NULL THEN datetime(row.dod) ELSE null END,
            p.dod_hosp = CASE WHEN row.dod_hosp IS NOT NULL THEN datetime(row.dod_hosp) ELSE null END,
            p.dod_ssn = CASE WHEN row.dod_ssn IS NOT NULL THEN datetime(row.dod_ssn) ELSE null END,
            p.expire_flag = COALESCE(row.expire_flag, 0)
        """
        
        with self.driver.session() as session:
            session.run(query, rows=df.to_dict('records'))
            print(f"  ✅ Patients importés avec succès")
    
    def import_diagnoses(self):
        """Importer les diagnostics"""
        file_path = os.path.join(DATA_DIR, "DIAGNOSES_ICD.csv")
        print(f"Lecture du fichier: {file_path}")
        
        df = pd.read_csv(file_path)
        
        # Normaliser les noms de colonnes
        df.columns = df.columns.str.lower().str.strip()
        print("Colonnes diagnostics:", df.columns.tolist())
        
        # Identifier les colonnes
        subject_col = 'subject_id' if 'subject_id' in df.columns else 'subjectid'
        icd_col = 'icd9_code' if 'icd9_code' in df.columns else 'icd9code'
        seq_col = 'seq_num' if 'seq_num' in df.columns else 'seqnum'
        
        # NETTOYAGE DES DONNÉES
        # 1. Supprimer les lignes avec des valeurs null
        initial_count = len(df)
        df = df[df[subject_col].notna() & df[icd_col].notna()]
        print(f"  Suppression des lignes avec valeurs null: {initial_count} -> {len(df)}")
        
        # 2. Convertir en types appropriés
        df[subject_col] = pd.to_numeric(df[subject_col], errors='coerce').dropna().astype(int)
        df[seq_col] = pd.to_numeric(df[seq_col], errors='coerce').fillna(0).astype(int)
        
        # 3. Nettoyer les textes
        text_cols = ['short_title', 'long_title']
        for col in text_cols:
            if col in df.columns:
                df[col] = df[col].fillna('Unknown').str.slice(0, 200)  # Limiter la longueur
        
        print(f"  Import de {len(df)} diagnostics après nettoyage...")
        
        # Créer les diagnostics
        diag_query = f"""
        UNWIND $rows AS row
        MERGE (d:Diagnosis {{icd9_code: row.{icd_col}}})
        SET d.short_title = COALESCE(row.short_title, 'Unknown'),
            d.long_title = COALESCE(row.long_title, 'Unknown')
        """
        
        # Lier aux patients
        relation_query = f"""
        UNWIND $rows AS row
        MATCH (p:Patient {{patient_id: row.{subject_col}}})
        MATCH (d:Diagnosis {{icd9_code: row.{icd_col}}})
        MERGE (p)-[:HAS_DIAGNOSIS {{seq_num: row.{seq_col}}}]->(d)
        """
        
        with self.driver.session() as session:
            print("  Création des diagnostics...")
            # Prendre les diagnostics uniques
            diag_cols = [icd_col]
            if 'short_title' in df.columns:
                diag_cols.append('short_title')
            if 'long_title' in df.columns:
                diag_cols.append('long_title')
            
            unique_diag = df[diag_cols].drop_duplicates()
            session.run(diag_query, rows=unique_diag.to_dict('records'))
            
            print("  Création des relations patient-diagnostic...")
            # Prendre seulement les premières 5000 relations pour le test
            sample_df = df.head(5000)
            session.run(relation_query, rows=sample_df.to_dict('records'))
            
            print(f"  ✅ {len(sample_df)} relations créées")
    
    def import_lab_events(self):
        """Importer les résultats de laboratoire"""
        file_path = os.path.join(DATA_DIR, "LABEVENTS.csv")
        print(f"Lecture du fichier: {file_path}")
        
        # Lire seulement les 10000 premières lignes pour le test
        df = pd.read_csv(file_path, nrows=10000)
        
        # Normaliser les noms de colonnes
        df.columns = df.columns.str.lower().str.strip()
        print("Colonnes lab events:", df.columns.tolist())
        
        # Identifier les colonnes
        subject_col = 'subject_id' if 'subject_id' in df.columns else 'subjectid'
        item_col = 'itemid' if 'itemid' in df.columns else 'item_id'
        
        # NETTOYAGE DES DONNÉES
        # 1. Supprimer les lignes avec des valeurs null essentielles
        initial_count = len(df)
        df = df[df[subject_col].notna() & df[item_col].notna()]
        print(f"  Suppression des lignes avec valeurs null: {initial_count} -> {len(df)}")
        
        # 2. Convertir en types appropriés
        df[subject_col] = pd.to_numeric(df[subject_col], errors='coerce').dropna().astype(int)
        df[item_col] = pd.to_numeric(df[item_col], errors='coerce').dropna().astype(int)
        df['valuenum'] = pd.to_numeric(df['valuenum'], errors='coerce')
        
        # 3. Nettoyer les dates
        if 'charttime' in df.columns:
            df['charttime'] = pd.to_datetime(df['charttime'], errors='coerce')
        
        # 4. Nettoyer les textes
        text_cols = ['label', 'fluid', 'category', 'valueuom', 'flag', 'value']
        for col in text_cols:
            if col in df.columns:
                df[col] = df[col].fillna('').str.slice(0, 100)
        
        print(f"  Import de {len(df)} événements lab après nettoyage...")
        
        # Créer les items de labo
        item_query = f"""
        UNWIND $rows AS row
        MERGE (l:LabItem {{itemid: row.{item_col}}})
        SET l.label = COALESCE(row.label, 'Unknown'),
            l.fluid = COALESCE(row.fluid, 'Unknown'),
            l.category = COALESCE(row.category, 'Unknown')
        """
        
        # Créer les événements de labo
        event_query = f"""
        UNWIND $rows AS row
        MATCH (p:Patient {{patient_id: row.{subject_col}}})
        MATCH (l:LabItem {{itemid: row.{item_col}}})
        CREATE (e:LabEvent)
        SET e.value = row.value,
            e.valuenum = row.valuenum,
            e.valueuom = row.valueuom,
            e.flag = row.flag,
            e.charttime = CASE WHEN row.charttime IS NOT NULL THEN datetime(row.charttime) ELSE null END
        CREATE (p)-[:HAS_LAB_EVENT]->(e)
        CREATE (e)-[:MEASURES]->(l)
        """
        
        with self.driver.session() as session:
            # D'abord créer les items uniques
            print("  Création des items de laboratoire...")
            item_cols = [item_col, 'label', 'fluid', 'category']
            item_cols = [col for col in item_cols if col in df.columns]
            unique_items = df[item_cols].drop_duplicates()
            session.run(item_query, rows=unique_items.to_dict('records'))
            
            # Puis créer les événements (limité pour le test)
            print("  Création des événements de laboratoire...")
            sample_df = df.head(1000)  # 1000 premiers seulement
            session.run(event_query, rows=sample_df.to_dict('records'))
            
            print(f"  ✅ {len(sample_df)} événements lab créés")
    
    def import_all_data(self):
        """Importer toutes les données"""
        print("Création des contraintes...")
        self.create_constraints()
        
        print("\n" + "="*50)
        print("Importation des patients...")
        self.import_patients()
        
        print("\n" + "="*50)
        print("Importation des diagnostics...")
        self.import_diagnoses()
        
        print("\n" + "="*50)
        print("Importation des événements de labo...")
        self.import_lab_events()
        
        print("\n" + "="*50)
        print("Importation terminée!")
        
        # Vérifier le compte
        print("\nVérification des données importées:")
        with self.driver.session() as session:
            result = session.run("MATCH (p:Patient) RETURN count(p) as patient_count")
            patient_count = result.single()['patient_count']
            print(f"✅ Patients: {patient_count}")
            
            result = session.run("MATCH (d:Diagnosis) RETURN count(d) as diagnosis_count")
            diagnosis_count = result.single()['diagnosis_count']
            print(f"✅ Diagnostics: {diagnosis_count}")
            
            result = session.run("MATCH (e:LabEvent) RETURN count(e) as labevent_count")
            labevent_count = result.single()['labevent_count']
            print(f"✅ Événements lab: {labevent_count}")
            
            result = session.run("MATCH (p:Patient)-[:HAS_DIAGNOSIS]->(d:Diagnosis) RETURN count(*) as relation_count")
            relation_count = result.single()['relation_count']
            print(f"✅ Relations patient-diagnostic: {relation_count}")

if __name__ == "__main__":
    try:
        db = Neo4jDatabase()
        print("Test de connexion:", db.test_connection())
        db.import_all_data()
        db.close()
    except Exception as e:
        print(f"ERREUR: {e}")
        import traceback
        traceback.print_exc()