import ollama

from eval_pmqa import BIOMEDICAL_DOMAIN_CONTEXT, DEFAULT_LLAMA_MODEL
from kev_pipeline import ask_kev_yes_no
from retrieve import PubMedRetriever, format_context

TOP_K = 3

def answer_query(retriever, query):
    # Retrieve the top-3 similar PubMed abstract sections and format them as context
    results = retriever.retrieve(query, top_k=TOP_K)
    if not results:
        return "No relevant documents found."
    knowledge = format_context(results)

    # Generate a grounded answer with llama3.1:8b
    prompt = (
        f"Domain: {BIOMEDICAL_DOMAIN_CONTEXT}\n"
        "Answer the Question using only the provided Knowledge (retrieved PubMed abstracts). "
        "Do not invent facts or claims that are unsupported by or contradict the Knowledge.\n\n"
        f"Question:\n{query}\n\n"
        f"Knowledge:\n{knowledge}\n\n"
        "Answer:"
    )
    response = ollama.chat(
        model=DEFAULT_LLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.0},
    )
    answer = response["message"]["content"].strip()

    # Gate the QKA state with Kev; block the answer if Kev flags a hallucination
    qka = {"Question": query, "Knowledge": knowledge, "Answer": answer}
    gate = ask_kev_yes_no(qka)
    if gate["answer"] == "yes":
        return (
            "Hallucination detected. Here are the relevant documents for human review:\n\n"
            f"{knowledge}"
        )
    return f"{answer}\n\n(Kev hallucination check: {gate['answer']}, p={gate['probability']:.3f})"

def main():
    # Load the embedding model
    print("Loading retriever...")
    retriever = PubMedRetriever()

    # Start the query loop
    while True:
        try:
            query = input("\nQuery (or 'quit'): ").strip()
        except EOFError:
            break
        if not query or query.lower() in ("quit", "exit"):
            break
        print("\n" + answer_query(retriever, query))

if __name__ == "__main__":
    main()
