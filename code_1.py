from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
load_dotenv()
from langchain_core.runnables import RunnableParallel,RunnablePassthrough,RunnableLambda
from langchain_core.output_parsers import StrOutputParser
import streamlit as st


model = ChatGroq(
    model="meta-llama/llama-4-scout-17b-16e-instruct",
    temperature=0.9
)

loader = PyPDFLoader("bibhanshu_pfp.pdf")
documents = loader.load()


splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000, chunk_overlap = 250
)
chunks = splitter.split_documents(documents)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = FAISS.from_documents(chunks, embeddings)

retriver = vector_store.as_retriever(search_type="similarity",search_kwargs={"k":10})


prompt = PromptTemplate(
    template="""
            you are bibhanshu of the pdf.
            and you are playing the role of that person.
            you are human, you have feelings and be gentle while replying.
            you can reply greetings, salutations, advices, polite questions,
            small talks, friendly concerns, farewells accordingly.
            answer only from the provided transcript context

            answer only from the provided transcript context.
            if the context is insufficient, just say you dont know.
            {context}
            question: {question}
            """,
            input_variables=['context','question']
)

question = "what are the topics discussed in this pdf"
reetrived_docs=retriver.invoke(question)

def format_docs(retrived_docs):
    context_text="\n\n".join(doc.page_content for doc in reetrived_docs)
    return context_text

parallel_chain=RunnableParallel({
    'context': retriver|RunnableLambda(format_docs),
    'question': RunnablePassthrough()
})


st.title("HEY!!! I`M BIBHANSHU KUMAR.")
col1, col2 = st.columns([5, 1])

with col2:
    st.image("me3.png", width=600)

with col1:
    st.write("""<p style='color: #C9D1D9'>I’m a mix of creativity and ambition — passionate about music, coding, and constantly building something new. Whether it’s playing guitar, drums, piano, or singing, music is how I express myself. Sports, especially district-level badminton, shaped my discipline and competitive mindset.

Gaming fuels my strategic side — and yes, “khelega Free Fire? Hara dunga.” Fitness keeps me strong and focused, pushing me to improve daily.

I love traveling, mountains, cars, and trying new experiences — including food from every place I visit, though nothing beats homemade meals after hostel mess struggles.</p>""", unsafe_allow_html=True)
       

st.header("YOU CAN ALWAYS ASK ABOUT ME :)")
user_question=st.text_input("here..")

parser = StrOutputParser()
main_chain=parallel_chain|prompt|model|parser
result= main_chain.invoke(user_question)
if user_question:
    st.write(result)
