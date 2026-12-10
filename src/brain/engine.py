import os
import asyncio
from openai import AsyncOpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()


class AssistantEngine:
    def __init__(self, max_history_messages: int = 10):
        self.client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

        self.model_name = os.getenv("OPENAI_MODEL", "gpt-4o")
        self.max_history_messages = max_history_messages
        self.history: list[dict[str, str]] = []

        self.vector_db = Chroma(
            persist_directory="./database/chroma_db",
            embedding_function=OpenAIEmbeddings()
        )

    async def get_context(self, user_query: str) -> str:
        if not user_query.strip():
            return ""

        try:
            docs = await asyncio.to_thread(self.vector_db.similarity_search, user_query, k=3)
            return "\n".join(d.page_content for d in docs)
        except Exception as e:
            print(f"Vector DB error: {e}")
            return ""

    async def generate_response(self, user_input: str):
        if not user_input.strip():
            return

        context = await self.get_context(user_input)

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful, friendly voice assistant. "
                    "Answer naturally and concisely for spoken output."
                )
            }
        ]

        if context:
            messages.append({
                "role": "system",
                "content": f"Relevant context:\n{context}"
            })

        messages.extend(self.history[-self.max_history_messages:])
        messages.append({
            "role": "user",
            "content": user_input
        })

        try:
            stream = await self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                stream=True
            )

            full_reply = []
            async for chunk in stream:
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    full_reply.append(delta.content)
                    yield delta.content

            assistant_text = "".join(full_reply).strip()
            if assistant_text:
                self.history.append({"role": "user", "content": user_input})
                self.history.append({"role": "assistant", "content": assistant_text})
                if len(self.history) > self.max_history_messages:
                    self.history = self.history[-self.max_history_messages:]

        except Exception as e:
            print(f"LLM error: {e}")
            return
