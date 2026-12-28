import re
from dataclasses import dataclass, field

from src.LLM.prompts import AGENT_PROMPT, QUERY_PROMPT, RAG_PROMPT, SEARCH_LIMIT_REACHED, SYSTEM_PROMPT
from src.RAG.retriever import retrieve
from google.genai import types


@dataclass
class RAGResult:
    question: str
    answer: str
    documents: list = field(default_factory=list)
    queries: list = field(default_factory=list)

    @property
    def source_ids(self):
        return list(dict.fromkeys(d.metadata.get("id") for d in self.documents))


def doc_key(doc):
    return doc.id or doc.page_content


def label(doc):
    return f"{doc.metadata.get('chapter')} kap. {doc.metadata.get('section')} §"


def format_docs(docs, start=1):
    return "\n\n".join(f"[{i}] {label(d)}\n{d.page_content.strip()}" for i, d in enumerate(docs, start)) or "(inga källor)"


def truncate(docs, max_docs=None, max_chars=None):
    docs = docs[:max_docs]
    if max_chars is None:
        return docs
    kept, used = [], 0
    for d in docs:
        used += len(d.page_content)
        if used > max_chars:
            break
        kept.append(d)
    return kept


def reciprocal_rank_fusion(rankings, k=60):
    scores, docs = {}, {}
    for ranking in rankings:
        for rank, d in enumerate(ranking, start=1):
            key = doc_key(d)
            docs[key] = d
            scores[key] = scores.get(key, 0) + 1 / (k + rank)
    return [docs[key] for key in sorted(scores, key=scores.get, reverse=True)]


def parse_queries(text, n): # parse quesries from output of llm that generates queries
    queries = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip("\"'”“")
        if line and not line.endswith(":") and line not in queries:
            queries.append(line)
    return queries[:n]


# This is a baseline that uses the llm to generate response without any rag to measure how well it can solve problems from just the text
class BaseLineNoRag:
    def __init__(self, llm, system_prompt=SYSTEM_PROMPT):
        self.llm = llm
        self.system_prompt = system_prompt

    def run(self, question):
        answer = self.llm.generate(question, system=self.system_prompt)
        return RAGResult(question, answer)


# This just takes query of question and retreives documents and adds k to context (with some trimming just in case)
class NaiveRAG:
    def __init__(self, llm, k=3, max_chars=3000,
                 system_prompt=SYSTEM_PROMPT, retriever=retrieve):
        self.llm = llm
        self.k = k
        self.max_chars = max_chars
        self.system_prompt = system_prompt
        self.retriever = retriever

    def run(self, question):
        docs = truncate(self.retriever(question, k=self.k), max_chars=self.max_chars)
        prompt = RAG_PROMPT.format(context=format_docs(docs), question=question)
        return RAGResult(question, self.llm.generate(prompt, system=self.system_prompt), docs, [question])


# Asks n_queries generated from the question into sub questions, gets k per query and then with some filtering
class MultiQueryRAG:
    def __init__(self, llm, n_queries=3, k_per_query=3, max_docs=5,
                 max_chars=None, query_temperature=0.7,
                 system_prompt=SYSTEM_PROMPT, retriever=retrieve):
        self.llm = llm
        self.n_queries = n_queries
        self.k_per_query = k_per_query
        self.max_docs = max_docs
        self.max_chars = max_chars
        self.query_temperature = query_temperature
        self.system_prompt =  system_prompt
        self.retriever = retriever

    def run(self, question):
        raw = self.llm.generate(QUERY_PROMPT.format(n=self.n_queries, question=question), temperature=self.query_temperature)
        queries = [question] + [q for q in parse_queries(raw, self.n_queries) if q != question]
        rankings = [self.retriever(q, k=self.k_per_query) for q in queries]
        docs = truncate(reciprocal_rank_fusion(rankings), self.max_docs, self.max_chars)
        prompt = RAG_PROMPT.format(context=format_docs(docs), question=question)
        return RAGResult(question, self.llm.generate(prompt, system=self.system_prompt), docs, queries)

# Uses agentic rag instead to let model decide if it should search
class AgenticRAG:
    def __init__(self, llm, k=3, max_searches=5,
                 system_prompt=SYSTEM_PROMPT, retriever=retrieve):
        if llm.backend != "gemini":
            raise ValueError("AgenticRAG needs the gemini backend (tool calling)")
        self.llm = llm
        self.k = k
        self.max_searches = max_searches
        self.system_prompt = system_prompt
        self.retriever = retriever

    def run(self, question):
        tool = types.Tool(function_declarations=[types.FunctionDeclaration(
            name="sok_lagtext",
            description="Semantisk sökning i hyreslagen (12 kap. jordabalken). Returnerar de mest relevanta paragraferna.",
            parameters_json_schema={
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Sökfråga på svenska."}},
                "required": ["query"],
            },
        )])
        config = types.GenerateContentConfig(
            system_instruction=f"{self.system_prompt}\n\n{AGENT_PROMPT.format(max_searches=self.max_searches)}",
            temperature=self.llm.temperature,
            tools=[tool],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        no_tools = config.model_copy(update={"tool_config": types.ToolConfig(
            function_calling_config=types.FunctionCallingConfig(mode="NONE"))})

        chat = self.llm.client.chats.create(model=self.llm.model, config=config)
        response = chat.send_message(question)
        documents, queries = [], []
        number = {}

        while response.function_calls:
            replies = []
            for call in response.function_calls:
                query = call.args.get("query", "")
                if len(queries) >= self.max_searches:
                    result = SEARCH_LIMIT_REACHED
                else:
                    queries.append(query)
                    blocks = []
                    for d in self.retriever(query, k=self.k):
                        if doc_key(d) in number:
                            blocks.append(f"[{number[doc_key(d)]}] {label(d)} (visad tidigare)")
                        else:
                            documents.append(d)
                            number[doc_key(d)] = len(documents)
                            blocks.append(format_docs([d], start=len(documents)))
                    result = "\n\n".join(blocks) or "Inga träffar."
                replies.append(types.Part.from_function_response(name=call.name, response={"result": result}))
            response = chat.send_message(replies, config=no_tools if len(queries) >= self.max_searches else None)

        return RAGResult(question, (response.text or "").strip(), documents, queries)
