import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import os
from dotenv import load_dotenv
from groq import Groq


st.set_page_config(
    page_title="RAG Document Chatbot",
    page_icon= "📄",
    layout="wide"
)

load_dotenv()
GROQ_API_KEY=os.getenv("GROQ_API_KEY")
GROQ_MODEL=os.getenv("GROQ_MODEL")

if not GROQ_API_KEY:
    st.error(
        "GROQ KEY IS MISSING "
    )
    st.stop()
groq_client=Groq(
    api_key=GROQ_API_KEY
  
 )

if "messages" not in st.session_state:
    st.session_state.messages=[]

if "uploaded_file_name" not in st.session_state:
    st.session_state.uploaded_file_name=None
 

@st.cache_resource
def compute_embeddings():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

embedding_model=compute_embeddings()

def extract_text_from_pdf(uploaded_file):
    pdf_reader=PdfReader(uploaded_file)
    extracted_pages=[]
    for page in pdf_reader.pages:
        page_text=page.extract_text()
        if page_text:
            extracted_pages.append(page_text)

    document_text="\n".join(extracted_pages)

    return document_text,len(extracted_pages)

def split_text_into_chunks(text,chunk_Size=180,chunk_overlap=40):
    word=text.split()
    chunks=[]
    step_size=chunk_Size-chunk_overlap
    for start_size in range(0,len(word),step_size):
       end_size=start_size+chunk_Size
       chunk_word=word[start_size:end_size]
       chunk_text=" ".join(chunk_word)
       if chunk_text.strip():
        chunks.append(chunk_text)
    return chunks

def create_chunk_embedding(chunks,embedding_model):
    chunk_embedding=embedding_model.encode(
        chunks,
        normalize_embeddings=True,
        convert_to_numpy=True
    )
    return chunk_embedding

def create_faiss_index(chunk_embedding):
    embedding_dimension = chunk_embedding.shape[1]
    index=faiss.IndexFlatIP(embedding_dimension)
    index.add(chunk_embedding.astype("float32"))
    return index

def retrieve_relevant_chunks(
    question,model,index,chunks,top_k=3):

    question_embedding=embedding_model.encode(question,

    convert_to_numpy=True,
    normalize_embeddings=True
    )
    question_embedding=(question_embedding.astype("float32").reshape(1,-1))
    top_k=min(top_k,len(chunks))
    score,indices=index.search(question_embedding,top_k)
   
    relevant_chunks=[]
    for index in indices[0]:
        relevant_chunks.append(chunks[index])
    return relevant_chunks

def generate_answer(relevant_chunks,user_question,client,model):
    context="\n\n".join(relevant_chunks)
    system_prompt="""you are a document question-answering assistant. 
    you will be provided with a document context and a user question. 
    your task is to provide a concise and accurate answer to the user's question based on the provided context.
     if the answer is not present in the context, 
     please respond with "i'm sorry, but i cannot find the answer to your question in the provided document."
      do not make up answers or provide information that is not present in the context. 
      please ensure that your response is clear, informative, and directly addresses the user's question."""
    
    user_prompt=f"""document-context:{context}
    question:{user_question}
    """

    response=client.chat.completions.create(
        model=model,
        messages=[
            {"role":"system",
            "content":system_prompt
            },
            {
            "role":"user",
            "content":user_prompt
            }
        ],
        temperature=0
    )
    answer=response.choices[0].message.content
    return answer


st.title("RAG Document Chatbot")
st.write("upload your document and ask questions about it!")


uploaded_file=st.file_uploader("upload your document",
 type=["pdf"])

if uploaded_file is not None:
    if st.session_state.uploaded_file_name!=uploaded_file.name:
        st.session_state.messages=[]
        st.session_state.uploaded_file_name=(
            uploaded_file.name
        )
    st.success(
        f"uploaded file:{uploaded_file.name}"
    )
   

    document_text,page_count=extract_text_from_pdf(uploaded_file)

    if not document_text.strip():
        st.error(
            "no readable text was found in the upoloaded document. please upload a different document."
            )
        st.stop()
    word_count=len(document_text.split())
    document_chunk=split_text_into_chunks(document_text)
    chunk_count=len(document_chunk)
    with st.spinner("creating document embedding..."):
        chunk_embedding=create_chunk_embedding(document_chunk,embedding_model)

    faiss_index=create_faiss_index(chunk_embedding)
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
             st.markdown(message["content"])
    user_question= st.chat_input("Ask A Question...")

    if user_question:
        st.session_state.messages.append(
            {
                "role":"user",
                "content":user_question
            }
        )

        with st.chat_message("user"):
            st.markdown(user_question)
        relevant_chunks = retrieve_relevant_chunks(
            user_question, embedding_model,
            faiss_index, document_chunk)
        try:
            with st.chat_message("Assistant"):
                with st.spinner("generating answer..."):
                    answer=generate_answer(
                    relevant_chunks,user_question,groq_client,GROQ_MODEL)
        except Exception as error:
            st.error("Unable to generate an answer.")
            st.caption(str(error))
            st.stop()

        if not answer or not answer.strip():
            st.error(
                    "the model returned an empty response"
                    "please try again later"
                ) 
            st.stop()
        with st.chat_message("assistant"):
            st.markdown(answer)

            st.session_state.messages.append(
                {
                    "role":"assistant",
                    "content":answer
                }
            )

    info_col1,info_col2,info_col3=st.columns(3)

    with info_col1:
        st.info(f"pagecount:{page_count}")
    with info_col2:
        st.info(f"wordcount:{word_count}")
    with info_col3:
        st.info(f"chunkcount:{chunk_count}")

    with st.expander("preview document text"):
        st.text_area(
            "document text",
            document_text,
            height=300,
            disabled=True
        )
    with st.expander("preview document chunks"):
        preview_count=min(3,len(document_chunk))
        for i in range(preview_count):
            st.markdown(f"**chunk{i+1}**")
            st.write(document_chunk[i])
            st.divider()
