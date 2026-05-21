import streamlit as st
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from typing import List, Optional
from langchain_core.output_parsers import PydanticOutputParser
from langchain_mistralai import ChatMistralAI

# -------------------- Load Environment --------------------
load_dotenv()

# -------------------- Load Model --------------------
@st.cache_resource
def get_model():
    return ChatMistralAI(model="mistral-small-2506")

model = get_model()

# -------------------- Movie Schema --------------------
class Movie(BaseModel):
    title: str
    release_year: Optional[int]
    genre: List[str]
    director: Optional[str]
    cast: List[str]
    rating: Optional[float]
    summary: str

# -------------------- Parser --------------------
parser = PydanticOutputParser(pydantic_object=Movie)

# -------------------- Prompt --------------------
prompt = ChatPromptTemplate.from_messages([
    ("system",
"""
Extract movie information from the paragraph.

{format_instructions}
"""
    ),
    ("human", "{paragraph}")
])

# -------------------- Streamlit UI --------------------
st.set_page_config(
    page_title="Movie Information Extractor",
    page_icon="🎬",
    layout="centered"
)

st.title("🎬 Movie Information Extractor")

st.write(
    "Enter any movie-related paragraph and AI will extract structured movie information."
)

paragraph = st.text_area(
    "Enter Movie Paragraph",
    height=220
)

# -------------------- Extraction Logic --------------------
if st.button("Extract Information"):

    if not paragraph.strip():
        st.warning("Please enter a paragraph.")
    else:

        with st.spinner("Extracting Movie Information..."):

            try:

                final_prompt = prompt.invoke({
                    "paragraph": paragraph,
                    "format_instructions": parser.get_format_instructions()
                })

                response = model.invoke(final_prompt)

                movie_data = parser.parse(response.content)

                st.subheader("🎥 Extracted Movie Information")

                st.json(movie_data.dict())

                st.success("Extraction Completed Successfully!")

            except Exception as e:

                st.error("Failed to parse model output.")

                st.exception(e)