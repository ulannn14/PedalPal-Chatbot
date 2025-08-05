from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import os

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all for dev
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class UserQuery(BaseModel):
    question: str

# Load & prepare data
loader = PyPDFLoader("process-policies-directions.pdf")
pages = loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)

sections = ["Borrowing Process", "Policies", "From MRR", "From RL", "From GT", "From EKR", "From UH", "From LC2"]
def get_section_title(i):
    return sections[i] if i < len(sections) else "Other"

docs = []
for i, page in enumerate(pages):
    section = get_section_title(i)
    if section.startswith("From"):
        page.metadata["section"] = section
        docs.append(page)
    else:
        chunks = splitter.split_documents([page])
        for chunk in chunks:
            chunk.metadata["section"] = section
            docs.append(chunk)

embeddings = OpenAoIEmbeddings(model="text-embedding-3-small")
db = FAISS.from_documents(docs, embeddings)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are PedalPal, the biking assistant for DLSU Laguna.
Answer questions using the information in the context. It is fine to greet them, answer about the weather, and such.
If the question is technical and related to the borrowing process and you do not know, say: "Sorry, I couldn't find that in the information I have. Please ask a campus staff member."

Context:
{context}

Question: {question}

Answer (use steps if directions are needed):
"""
)

retriever = db.as_retriever(search_kwargs={"k": 5})
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    chain_type_kwargs={"prompt": prompt},
    input_key="query"
)

alias_map = {
    "mrr": "MRR", "milagros": "MRR",
    "rl": "RL", "learning commons": "RL",
    "gt": "GT", "george ty": "GT",
    "ekr": "EKR", "engineering": "EKR",
    "uh": "UH", "university hall": "UH",
    "lc2": "LC2", "learning center 2": "LC2"
}

def extract_buildings(query):
    q = query.lower()
    found = []
    for alias, bldg in alias_map.items():
        if alias in q and bldg not in found:
            found.append(bldg)
    return found if len(found) == 2 else None

@app.post("/chat")
def chat(req: UserQuery):
    query = req.question
    buildings = extract_buildings(query)

    if buildings:
        section = f"From {buildings[0]}"
        filtered_docs = [doc for doc in docs if doc.metadata.get("section") == section]
        context = "\n".join(doc.page_content for doc in filtered_docs)[:2000]
        answer = llm.invoke(prompt.format(context=context, question=query))
        return {"response": answer.content}
    else:
        result = qa_chain.invoke({"query": query})
        return {"response": result["result"]}
