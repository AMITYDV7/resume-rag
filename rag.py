from llm import ask_llm


def answer_question(query, vector_store):
    retrieved_docs = vector_store.similarity_search(query)
    context = "\n\n".join(doc.page_content for doc in retrieved_docs)
    answer = str(ask_llm(context, query))

    return answer, retrieved_docs