"""A playground for the embedding model. Run with: alfred-embed --help

  alfred-embed demo                                  a ready-made example
  alfred-embed vector "some text"                    look at one embedding
  alfred-embed compare "text a" "text b" ...         similarity of every pair
  alfred-embed search "question" "cand 1" "cand 2"   rank candidates by meaning
"""

import argparse
import sys

try:
    from .embeddings import EmbeddingsUnavailable, get_embedder, search, similarity_matrix
except ImportError:
    sys.exit("Embeddings aren't installed. Run: uv sync")

DEMO_QUERY = "why do packets get lost?"
DEMO_TEXTS = [
    "TCP retransmits segments that were never acknowledged",
    "Routers drop packets when their buffers overflow on a busy link",
    "The three-way handshake opens a TCP connection",
    "A Kubernetes Service gives a stable address to a set of pods",
    "Ingress routes HTTP traffic into the cluster",
    "Koshari needs crispy fried onions on top",
]


def bar(score: float, width: int = 24) -> str:
    filled = max(0.0, score) * width
    return "█" * int(filled) + ("▌" if filled - int(filled) >= 0.5 else "")


def cmd_vector(text: str) -> None:
    v = get_embedder().embed_passages([text])[0]
    print(f'"{text}"')
    print(f"  model:      {get_embedder().model_name}")
    print(f"  dimensions: {len(v)}")
    print(f"  first 8:    {', '.join(f'{x:+.3f}' for x in v[:8])}, …")
    print(f"  length:     {float((v @ v) ** 0.5):.3f}  (scaled to 1, so cosine = dot product)")


def cmd_compare(texts: list[str]) -> None:
    m = similarity_matrix(texts, get_embedder())
    print("Similarity of every pair (1.0 = same meaning):\n")
    pairs = [(float(m[i, j]), i, j) for i in range(len(texts)) for j in range(i + 1, len(texts))]
    for score, i, j in sorted(pairs, reverse=True):
        print(f"  {score:5.2f} {bar(score):<25} {texts[i]!r}  ~  {texts[j]!r}")


def cmd_search(query: str, candidates: list[str]) -> None:
    print(f"Query: {query!r}\n")
    for rank, (score, text) in enumerate(search(query, candidates, get_embedder()), 1):
        print(f"  {rank}. {score:5.2f} {bar(score):<25} {text}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="alfred-embed", description="Play with the embedding model.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo", help="rank a few example sentences against a question")
    p = sub.add_parser("vector", help="show one text's embedding")
    p.add_argument("text")
    p = sub.add_parser("compare", help="similarity of every pair of texts")
    p.add_argument("texts", nargs="+")
    p = sub.add_parser("search", help="rank candidates by meaning")
    p.add_argument("query")
    p.add_argument("candidates", nargs="+")
    args = parser.parse_args()

    try:
        if args.cmd == "demo":
            cmd_search(DEMO_QUERY, DEMO_TEXTS)
            print('\nNote: the top two share almost no words with the question. That\'s meaning, not keywords.')
        elif args.cmd == "vector":
            cmd_vector(args.text)
        elif args.cmd == "compare":
            if len(args.texts) < 2:
                sys.exit("Give at least two texts.")
            cmd_compare(args.texts)
        elif args.cmd == "search":
            cmd_search(args.query, args.candidates)
    except EmbeddingsUnavailable as err:
        sys.exit(str(err))


if __name__ == "__main__":
    main()
