# generator.py
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


def generate_answer(query: str, chunks: list, stream: bool = True):
    """
    Generate an answer from retrieved chunks.
    If stream=True, yields tokens one by one.
    If stream=False, returns full string.
    """
    llm_client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY")
    )
    if chunks:
        context = "\n\n".join(
            f"[Chunk {i+1} | Score: {c['score']}]\n{c['text']}"
            for i, c in enumerate(chunks)
        )
    else:
        context = "No relevant chunks were retrieved."

    system = f"""You are a helpful document assistant.

Answer the user's question using ONLY the context provided below.
If the answer is not clearly in the context, say:
"I couldn't find a clear answer in the document. Try rephrasing your question."

Rules:
- Never guess specific numbers, dates, or facts not in context
- Be concise and direct — under 150 words
- Cite which chunk your answer comes from when relevant

RETRIEVED CONTEXT:
{context}"""

    response = llm_client.chat.completions.create(
        model="meta-llama/llama-3.3-70b-instruct",
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": query}
        ],
        max_tokens  = 400,
        temperature = 0.1,
        stream      = stream
    )

    if stream:
        for chunk in response:
            token = chunk.choices[0].delta.content
            if token:
                yield token
    else:
        return response.choices[0].message.content
