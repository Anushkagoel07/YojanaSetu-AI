
from scripts.retrieve import SchemeRetriever

retriever = SchemeRetriever(device="cpu", offline=True)

queries = [
    "What benefits does PM-KISAN provide?",
    "What documents are required for PM-KISAN?",
    "Who is eligible for Ayushman Bharat PM-JAY?",
    "What are the benefits of Sukanya Samriddhi Yojana?",
    "How can I apply for PM Matru Vandana Yojana?",
    "What documents are required for PMAY-G?",
    "What is the eligibility for Atal Pension Yojana?",
    "Which scholarships are available for students?",
    "What is PM Vishwakarma Yojana?",
    "What benefits does Odisha KALIA scheme provide?",
    "What documents are required for EWS certificate?",
    "Tell me the weather today.",
]

for i, query in enumerate(queries, 1):
    print("\n" + "=" * 70)
    print(f"TEST {i}: {query}")

    hits = retriever.search(query, top_k=3)

    for scheme, score in hits:
        print(f"{score:.4f} | {scheme['name']} | {scheme['id']}")
