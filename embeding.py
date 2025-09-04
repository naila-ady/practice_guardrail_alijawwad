# from google import genai
# from dotenv import load_dotenv,find_dotenv
# load_dotenv(find_dotenv())
# import os
# gemini_api_key=os.getenv("GEMINI_API_KEY")
# client = genai.Client(api_key=gemini_api_key)

# result = client.models.embed_content(
#         model="models/embedding-001",
#         contents="What is the meaning of life?")

# print(result.embedding)


from google import genai
from dotenv import load_dotenv, find_dotenv
import os

# Load environment variables
load_dotenv(find_dotenv())

# Get Gemini API key
gemini_api_key = os.getenv("GEMINI_API_KEY")

# Create client
client = genai.Client(api_key=gemini_api_key)

# Generate embeddings
result = client.models.embed_content(
    model="models/embedding-001",   # ✅ correct model name
    contents="Mustafa"
)

# Access embeddings
print(result.embeddings)        # ✅ embeddings (list of vectors)
print("length of embedding vector",len(result.embeddings[0].values))  # ✅ length of embedding vector

"""Embedding ek list of numbers (vector) hai jo kisi bhi text ka mathematical representation hota hai.
Ye vector computer ko help karta hai text ke meaning samajhne me — sirf characters nahi.
📌 Key Points
Har text (word, sentence, paragraph) ko ek fixed-length vector me convert kiya jata hai.
Gemini: 768 numbers
OpenAI (small model): 1536 numbers
OpenAI (large model): 3072 numbers
Embedding ka kaam:
Similar meaning → similar vectors
Different meaning → different vector
Use cases
Search (semantic search)
Recommendation systems
Clustering (grouping similar text)

Chatbots memory

🏦 Real-World Example

Socho tumhare paas ek shopping website hai:
User likhta hai: "comfortable walking shoes"
Database me products hain:
"Nike running sneakers"
"Perfume by Chanel"
"Leather formal shoes"
👉 Ab normal keyword search me "walking shoes" aur "Nike running sneakers" ka match nahi banta.
👉 Lekin embeddings me dono vectors similar hote hain (kyunki meaning related hai)."""