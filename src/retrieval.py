"""
Retrieval layer over the policy documents in data/policies/.

Engineering note: Chroma's default embedding function tries to download
an ONNX model from the internet at first use, and a real semantic-embedding
API (Voyage, OpenAI) needs its own API key and network access. Neither is
guaranteed in every environment this project might run in (including the
sandbox this was originally prototyped in, where the model download was
blocked by the network egress policy). So Day 2's retrieval layer uses
TF-IDF + cosine similarity instead: zero network dependency, zero API cost,
and it works well here specifically because policy language and denial-
letter/clinical-note language share a lot of exact technical vocabulary
("conservative treatment," "medical necessity," "MRADL," "KX modifier") —
which is exactly what TF-IDF rewards.

This is a deliberate, documented trade-off, not an oversight: swap in a
real embedding model here (a single function to change, see
`embed_and_retrieve`) if/when semantic retrieval quality matters more than
zero-dependency portability — e.g. once this moves off a constrained
sandbox and onto real infrastructure with API access.
"""
import re
from pathlib import Path
from dataclasses import dataclass
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

POLICY_DIR = Path(__file__).parent.parent / "data" / "policies"

# Explicit mapping from case category (as used in schemas.py / cases.json)
# to the policy filename stem. Deliberately explicit rather than a substring
# match — "outpatient_pt_threshold" is not a substring of the actual file
# "outpatient_pt_kx_threshold_criteria.md", which silently broke retrieval
# for that category during testing. Explicit mapping can't drift like that.
CATEGORY_TO_FILESTEM = {
    "lumbar_mri": "lumbar_mri_criteria",
    "power_wheelchair": "power_wheelchair_criteria",
    "outpatient_pt_threshold": "outpatient_pt_kx_threshold_criteria",
}


@dataclass
class Chunk:
    source_doc: str
    text: str


def load_and_chunk_policies() -> list[Chunk]:
    """Chunk each policy markdown file by section (## headers)."""
    chunks = []
    for path in sorted(POLICY_DIR.glob("*.md")):
        text = path.read_text()
        sections = re.split(r"\n(?=## )", text)
        for section in sections:
            section = section.strip()
            if len(section) < 40:  # skip near-empty fragments
                continue
            chunks.append(Chunk(source_doc=path.stem, text=section))
    return chunks


class PolicyRetriever:
    """TF-IDF retriever, fit once over all policy chunks at startup."""

    def __init__(self):
        self.chunks = load_and_chunk_policies()
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform([c.text for c in self.chunks])

    def retrieve(self, query: str, k: int = 4, category_filter: str | None = None) -> list[dict]:
        """Return top-k policy chunks most relevant to `query`.

        category_filter, if given, restricts to chunks whose source_doc
        contains that string (e.g. "lumbar_mri") — since in production
        you'd usually already know which policy category a case belongs
        to, and shouldn't let, say, wheelchair criteria leak into an MRI
        appeal's retrieved context.
        """
        candidates = self.chunks
        if category_filter:
            filestem = CATEGORY_TO_FILESTEM.get(category_filter)
            if filestem is None:
                raise ValueError(
                    f"Unknown category '{category_filter}'. "
                    f"Known categories: {list(CATEGORY_TO_FILESTEM)}"
                )
            candidates = [c for c in self.chunks if c.source_doc == filestem]
        if not candidates:
            return []
        idx_map = [self.chunks.index(c) for c in candidates]
        sub_matrix = self.matrix[idx_map]
        query_vec = self.vectorizer.transform([query])
        sims = cosine_similarity(query_vec, sub_matrix)[0]
        ranked = sorted(zip(candidates, sims), key=lambda x: -x[1])[:k]
        return [
            {"source_doc": c.source_doc, "text": c.text, "relevance_score": round(float(s), 4)}
            for c, s in ranked if s > 0
        ]


if __name__ == "__main__":
    # Smoke test: retrieve against a query for each of the 3 categories
    retriever = PolicyRetriever()
    print(f"Loaded {len(retriever.chunks)} policy chunks from {POLICY_DIR}")
    test_queries = [
        ("lumbar_mri", "patient has chronic low back pain for 10 weeks, completed physical therapy"),
        ("power_wheelchair", "patient unable to transfer independently due to upper extremity weakness"),
        ("outpatient_pt_threshold", "incurred expense above threshold, objective functional progress documented"),
    ]
    for category, query in test_queries:
        print(f"\n=== Query ({category}): {query[:60]}... ===")
        results = retriever.retrieve(query, k=2, category_filter=category)
        for r in results:
            print(f"  [{r['relevance_score']}] {r['source_doc']}: {r['text'][:100]}...")
