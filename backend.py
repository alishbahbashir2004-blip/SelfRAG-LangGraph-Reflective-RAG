from typing import List, TypedDict, Literal
from pydantic import BaseModel, Field
from typing import TypedDict

from langchain_community.document_loaders import PyPDFLoader
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_community.vectorstores import Chroma


from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

load_dotenv()
llm = ChatGroq(model="openai/gpt-oss-120b")
docs = (
    PyPDFLoader("Alishbah_SOC_Project.pdf").load() )
# 2) Chunk
chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(docs)

# 3) Clean text to avoid UnicodeEncodeError (surrogates from PDF extraction)
for d in chunks:
    d.page_content = d.page_content.encode("utf-8", "ignore").decode("utf-8", "ignore")
# 3) Index (fresh collection each run)
embeddings = HuggingFaceEndpointEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
)

vector_store = Chroma.from_documents(chunks, embeddings)


retriever = vector_store.as_retriever(
    search_type='mmr',           # Maximum Marginal Relevance → forces diversity
    search_kwargs={'k': 4, 'fetch_k': 20, 'lambda_mult': 0.5}
)


class State(TypedDict):
    query: str
    should_retrieve: bool = Field(..., description="True if retrieve from provided docs, False if generate directly from LLM's existing knowledge")
    docs: List[Document]

    relevant_docs: List[Document]  

    issup: Literal["fully_supported", "partially_supported", "no_support"]

    answer: str
    retries: int
    revised_answer: str

    isuse: Literal["useful", "not_useful"]
    
    retrieval_query: str
    rewrite_tries: int
decide_retrieval_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You decide whether retrieval is needed.\n"
            "Return JSON that matches this schema:\n"
            "{{'should_retrieve': boolean}}\n\n"
            "Guidelines:\n"
            "- should_retrieve=True if answering requires specific facts, citations, or info likely not in the model.\n"
            "- should_retrieve=False for general explanations, definitions, or reasoning that doesn't need sources.\n"
            "- If unsure, choose True."
        ),
        ("human", "Question: {question}"),
    ]
)

class is_ret(BaseModel):
   should_retrieve: bool = Field(..., description="True if retrieve from provided docs, False if generate directly from LLM's existing knowledge")

decider_llm = llm.with_structured_output(is_ret)
decide_chain = decide_retrieval_prompt | decider_llm

def decide_retrieval(state: State):
    ret = decide_chain.invoke({'question': state['query']})
    return {'should_retrieve': ret.should_retrieve}
  
def retrieve(state: State):
    query_to_use = state.get("retrieval_query") or state["query"]
    raw_docs = retriever.invoke(query_to_use)  
    
    # deduplicate by content
    seen = set()
    unique = []
    for doc in raw_docs:
        content = doc.page_content.strip()
        if content not in seen:
            seen.add(content)
            unique.append(doc)
    
    return {'docs': unique}
class RelevanceDecision(BaseModel):
    is_relevant: bool = Field(
        ...,
        description="True if the document helps answer the question, else False."
    )

is_relevant_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are judging document relevance.\n"
            "Return JSON that matches this schema:\n"
            "{{'is_relevant': boolean}}\n\n"
            "A document is relevant if it contains information useful for answering the question."
        ),
        (
            "human",
            "Question:\n{question}\n\nDocument:\n{document}"
        ),
    ]
)
relevance_llm = llm.with_structured_output(RelevanceDecision)
relevance_chain = is_relevant_prompt | relevance_llm



def is_relevant(state: State):
    relevant_docs: List[Document] = []
    for doc in state.get("docs", []):
        decision: RelevanceDecision = relevance_llm.invoke(
            is_relevant_prompt.format_messages(
                question=state["query"],
                document=doc.page_content,
            )
        )
        if decision.is_relevant:
            relevant_docs.append(doc)
    return {"relevant_docs": relevant_docs}

MAX_TRIES=10
rag_generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a business RAG assistant.\n"
            "Answer the user's question using ONLY the provided context.\n"
            "If the context does not contain enough information, say:\n"
            "'No relevant document found.'\n"
            "Do not use outside knowledge.\n"
        ),
        (
            "human",
            "Question:\n{question}\n\n"
            "Context:\n{context}\n"
        ),
    ]
)

def generate_from_context(state: State):

    context = "\n".join( [d.page_content for d in (state.get('relevant_docs', []))]).strip()
    response = llm.invoke(rag_generation_prompt.format_messages(question=state['query'], context=context))
    return {'answer': response.content}
class IsSUPDecision(BaseModel):
    issup: Literal["fully_supported", "partially_supported", "no_support"]

issup_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are verifying whether the ANSWER is supported by the CONTEXT.\n"
            "Return JSON with keys: issup, evidence.\n"
            "issup must be one of: fully_supported, partially_supported, no_support.\n\n"
            "How to decide issup:\n"
            "- fully_supported:\n"
            "  Every meaningful claim is explicitly supported by CONTEXT, and the ANSWER does NOT introduce\n"
            "  any qualitative/interpretive words that are not present in CONTEXT.\n"
            "  (Examples of disallowed words unless present in CONTEXT: culture, generous, robust, designed to,\n"
            "  supports professional development, best-in-class, employee-first, etc.)\n\n"
            "- partially_supported:\n"
            "  The core facts are supported, BUT the ANSWER includes ANY abstraction, interpretation, or qualitative\n"
            "  phrasing not explicitly stated in CONTEXT (e.g., calling policies 'culture', saying leave is 'generous',\n"
            "  or inferring outcomes like 'supports professional development').\n\n"
            "- no_support:\n"
            "  The key claims are not supported by CONTEXT.\n\n"
            "Rules:\n"
            "- Be strict: if you see ANY unsupported qualitative/interpretive phrasing, choose partially_supported.\n"
            "- If the answer is mostly unrelated to the question or unsupported, choose no_support.\n"
            "- Do not use outside knowledge."
        ),
        (
            "human",
            "Question:\n{question}\n\n"
            "Answer:\n{answer}\n\n"
            "Context:\n{context}\n"
        ),
    ]
)
supporter_llm = llm.with_structured_output(IsSUPDecision)
supporter_chain = issup_prompt | supporter_llm
def is_sup(state: State):
    answer=state['answer']
    context = "\n".join( [d.page_content for d in (state.get('relevant_docs', []))]).strip()
    response = supporter_chain.invoke({
        'question': state['query'],
        'answer': answer, 
        'context': context})


    return {'issup': response.issup}
revise_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a STRICT reviser.\n\n"
            "Rules:\n"
            "- Use ONLY the CONTEXT.\n"
            "- Do NOT add any new words besides bullet dashes and the quotes themselves.\n"
            "- Do NOT explain anything.\n"
            "- Do NOT say 'context', 'not mentioned', 'does not mention', 'not provided', etc.\n"
        ),
        (
            "human",
            "Question:\n{question}\n\n"
            "Current Answer:\n{answer}\n\n"
            "CONTEXT:\n{context}"
        ),
    ]
)

def revise_answer(state: State):
    context = "\n".join(doc.page_content for doc in state['relevant_docs'])
    revised_answer = llm.invoke(revise_prompt.format_messages(question=state['query'], answer=state['answer'], context=context))
    return {'revised_answer': revised_answer.content,  "retries": state.get("retries", 0) + 1, 'answer': 'revised_answer'}
class IsUSEDecision(BaseModel):
    isuse: Literal["useful", "not_useful"]

isuse_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are judging USEFULNESS of the ANSWER for the QUESTION.\n\n"
            "Goal:\n"
            "- Decide if the answer actually addresses what the user asked.\n\n"
            "Return JSON with keys: isuse, reason.\n"
            "isuse must be one of: useful, not_useful.\n\n"
            "Rules:\n"
            "- useful: The answer directly answers the question or provides the requested specific info.\n"
            "- not_useful: The answer is generic, off-topic, or only gives related background without answering.\n"
            "- Do NOT use outside knowledge.\n"
            "- Do NOT re-check grounding (IsSUP already did that). Only check: 'Did we answer the question?'\n"
            "- Keep reason to 1 short line."
        ),
        (
            "human",
            "Question:\n{question}\n\nAnswer:\n{answer}"
        ),
    ]
)
isuse_llm = llm.with_structured_output(IsUSEDecision)

def is_use(state: State):
    decision: IsUSEDecision = isuse_llm.invoke(
        isuse_prompt.format_messages(
            question=state["query"],
            answer=state.get("answer", ""),
        )
    )
    return {"isuse": decision.isuse}
class RewriteDecision(BaseModel):
    retrieval_query: str = Field(
        ...,
        description="Rewritten query optimized for vector retrieval against internal company PDFs."
    )
rewrite_for_retrieval_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the user's QUESTION into a query optimized for vector retrieval over given PDFs.\n\n"
            "Rules:\n"
            "- Keep it short (6–16 words).\n"
            "- Preserve key entities\n"
            "- Add 2–5 high-signal keywords that likely appear in provided docs.\n"
            "- Remove filler words.\n"
            "- Do NOT answer the question.\n"
            "- Output JSON with key: retrieval_query\n\n"
            "Examples:\n"
            "Q: 'Do NexaAI plans include a free trial?'\n"
            "-> {{'retrieval_query': 'NexaAI free trial duration trial period plans'}}\n\n"
            "Q: 'What is NexaAI refund policy?'\n"
            "-> {{'retrieval_query': 'NexaAI refund policy cancellation refund timeline charges'}}"
        ),
        (
            "human",
            "QUESTION:\n{question}\n\n"
            "Previous retrieval query:\n{retrieval_query}\n\n"
            "Answer (if any):\n{answer}"
        ),
    ]
)
rewrite_llm = llm.with_structured_output(RewriteDecision)

def rewrite_question(state: State):
    decision: RewriteDecision = rewrite_llm.invoke(
        rewrite_for_retrieval_prompt.format_messages(
            question=state["query"],
            retrieval_query=state.get("retrieval_query", ""),
            answer=state.get("answer", ""),
        )
    )

    return {
        "retrieval_query": decision.retrieval_query,
        "rewrite_tries": state.get("rewrite_tries", 0) + 1,
   
    } 
direct_generation_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Answer the question using only your general knowledge.\n"
            "Do NOT assume access to external documents.\n"
            "If you are unsure or the answer requires specific sources, say:\n"
            "'I don't know based on my general knowledge.'"
        ),
        ("human", "{question}"),
    ]
)


def generate(state: State):
    response = llm.invoke(direct_generation_prompt.format_messages(question=state['query']))
    return {'answer': response.content}
def no_answer_found(state: State):
    return {'answer': 'No Relevant docs found'}
def accept_answer(state: State):
    return {'answer': state['answer'], 'revised_answer': state.get('revised_answer', 'No revision was needed')
}
def route(state: State):
    if state['should_retrieve']:
        return 'retrieve'
    else:
        return 'generate'
def route2(state: State):
    return 'generate_from_context' if state['relevant_docs'] else 'no_answer_found'
def route3(state: State):
    is_sup = state['issup']
    if (is_sup=='partially_supported' or is_sup=='no_support') and (state.get('retries', 0)<MAX_TRIES):
        return 'revise_answer' 
    elif (is_sup=='fully_supported' or state['retries']>=MAX_TRIES):
        return 'accept_answer'
MAX_REWRITE_TRIES = 3  # tune (2–4 is usually fine)

def route4(state: State):
    if state['isuse'] == 'useful':
        return 'END'
    elif state['isuse'] =='not_useful' and state.get('rewrite_tries', 0) < MAX_REWRITE_TRIES:
        return 'rewrite_question'
    elif state['isuse'] == 'not_useful' and state.get('rewrite_tries', 0) >= MAX_REWRITE_TRIES:
        return 'no_answer_found'
g = StateGraph(State)

g.add_node('decide_retrieval', decide_retrieval)
g.add_node('generate', generate)
g.add_node('retrieve', retrieve)
g.add_node('is_relevant', is_relevant)
g.add_node('generate_from_context', generate_from_context)
g.add_node('no_answer_found', no_answer_found)
g.add_node('is_sup', is_sup)
g.add_node('revise_answer', revise_answer)
g.add_node("is_use", is_use)
g.add_node("rewrite_question", rewrite_question)


g.add_edge(START, "decide_retrieval")
g.add_conditional_edges("decide_retrieval", route, {'generate': 'generate', 'retrieve': 'retrieve'})
g.add_edge('retrieve', 'is_relevant')
g.add_conditional_edges('is_relevant', route2, {'generate_from_context': 'generate_from_context', 'no_answer_found': 'no_answer_found'})
g.add_edge('generate', END)
g.add_edge('generate_from_context', 'is_sup')
g.add_conditional_edges('is_sup', route3, {'revise_answer': 'revise_answer', 'accept_answer': 'is_use'})

g.add_edge('revise_answer', 'is_sup')
g.add_conditional_edges('is_use', route4, {'END': END, 'rewrite_question': 'rewrite_question', 'no_answer_found': 'no_answer_found'})
g.add_edge('rewrite_question', 'retrieve')
g.add_edge('no_answer_found', END)


workflow = g.compile()
# ── Everything above stays exactly as-is ──

workflow = g.compile()
app = workflow   # ← add this one line so frontend can import `app`

# ── Wrap ALL the test/debug lines below in this guard ──
if __name__ == "__main__":
    res = workflow.invoke({
        'query': "According to Alishbah's SOC report what are the mental health challenges youth may face because of excessive use of social media"
    })
    print(len(res['answer']))
    print(res['answer'])
    print(res['should_retrieve'])
    print(res['docs'])
    print(res['issup'])
    print(res.get('revised_answer', 'No revision was needed'))  # ← safe .get()
    print(res.get('retries'))
    print(res.get('retrieval_query'))
    print(res.get('rewrite_tries'))
    print(res.get('relevant_docs'))