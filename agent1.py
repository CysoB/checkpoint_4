import pdfplumber
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import RunnableLambda
from dotenv import load_dotenv
from pydantic import BaseModel,constr
from datetime import datetime

class Paper(BaseModel):
    title: constr(min_length=5, max_length=20)
    author: str
    date: datetime
    content: constr(min_length=20, max_length=50)

load_dotenv()

pdf_path = "NIPS-2017-attention-is-all-you-need-Paper.pdf"


def extract_text(pdf_path):
    with pdfplumber.open(pdf_path) as pdf:
        text = ""
        for page in pdf.pages[:5]:
            text += page.extract_text()

    return text



prompt = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant that extracts information from a PDF file. 
Extract the following information and return it as valid JSON with these exact keys:
- title: The paper title (5-20 characters)
- author: The author(s) name(s)
- date: The publication date in ISO format (YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS)
- content: The main subject/content of the paper (20-50 characters summary)

IMPORTANT: Return ONLY valid JSON, no additional text, no markdown, no code blocks."""),
    ("human", "{input}"),
])

model = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

json_parser = JsonOutputParser(pydantic_object=Paper)

chain = prompt | model | json_parser

pdf_text = extract_text(pdf_path)
result = chain.invoke({"input": pdf_text})

print("\n" + "="*70)
print("EXTRACTED INFORMATION:")
print("="*70)
print(result)







