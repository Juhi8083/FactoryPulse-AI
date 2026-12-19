from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# har SOP file ek document
docs = [{"source": f.name, "text": f.read_text(encoding="utf-8")}
        for f in sorted(Path("sops").glob("*.md"))]

vectorizer = TfidfVectorizer(stop_words="english")
matrix = vectorizer.fit_transform([d["text"] for d in docs])


def search(question, k=2):
    """Sabse milte-julte SOPs, source file ke naam ke saath."""
    scores = cosine_similarity(vectorizer.transform([question]), matrix)[0]
    top = scores.argsort()[::-1][:k]
    return [(docs[i]["source"], float(scores[i]), docs[i]["text"]) for i in top]


if __name__ == "__main__":
    for q in ["What should I check if torque is too high?",
              "The tool is worn out, what now?",
              "Machine is overheating, vents blocked"]:
        print("\nQ:", q)
        for source, score, text in search(q, k=1):
            print(f"  [{source}] score={score:.2f}")
            print("  ", text.splitlines()[-2])