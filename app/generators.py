import csv
import psycopg2
import os
from dotenv import load_dotenv
import google.generativeai as genai
import time

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")
genai.configure(api_key=GEMINI_API_KEY)

DB_CONFIG = {
    "dbname": os.getenv("DB_NAME"),
    "user": os.getenv("DB_USER"),
    "password": os.getenv("DB_PASSWORD"),
    "host": os.getenv("DB_HOST"),
}

try:
    # Connect to Postgres
    conn = psycopg2.connect(**DB_CONFIG)
    cur = conn.cursor()
    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    cur.execute("DROP TABLE IF EXISTS faq;")
    cur.execute("""
        CREATE TABLE faq (
            question_id SERIAL PRIMARY KEY,
            question TEXT,
            answer TEXT,
            question_embedding VECTOR(768)
        );
    """)
    conn.commit()

    print("Table 'faq' created successfully with vector size 768.")

    # Read data from your faqs.csv file
    with open("faqs.csv", newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile, delimiter='_')
        for row in reader:
            question = row.get("Question", "").strip()
            answer = row.get("Answer", "").strip()

            if not question or not answer:
                continue

            # Generate embedding for the question using Gemini
            print(f"Generating embedding for: '{question[:30]}...'")
            embedding_result = genai.embed_content(
                model="models/embedding-001",
                content=question,
                task_type="RETRIEVAL_DOCUMENT"
            )
            question_embedding = embedding_result['embedding']

            # Insert into Postgres
            cur.execute(
                "INSERT INTO faq (question, answer, question_embedding) VALUES (%s, %s, %s)",
                (question, answer, question_embedding)
            )
            time.sleep(4)

    conn.commit()
    print("\nCSV data and Gemini embeddings have been successfully stored in PostgreSQL!")

except psycopg2.Error as e:
    print(f"Database error: {e}")
finally:
    if 'cur' in locals() and cur:
        cur.close()
    if 'conn' in locals() and conn:
        conn.close()