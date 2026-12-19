import ollama
from rag import search

MODEL = "llama3.2:3b"


def ask(question):
    hits = search(question, k=2)
    hits = [h for h in hits if h[1] >= 0.5 * hits[0][1]]
    context = "\n\n".join(f"[{source}]\n{text}" for source, _, text in hits)
    prompt = f"""You are a maintenance assistant. Answer ONLY from the SOP text below.
If the answer is not in the SOPs, say you don't know. Mention the source file name in brackets.
Keep it short.

SOPs:
{context}

Question: {question}"""
    reply = ollama.chat(model=MODEL, messages=[{"role": "user", "content": prompt}])
    return reply["message"]["content"], [source for source, _, _ in hits]


if __name__ == "__main__":
    answer, sources = ask("Torque is very high on machine M-103. What should I check?")
    print(answer)
    print("Sources:", sources)
