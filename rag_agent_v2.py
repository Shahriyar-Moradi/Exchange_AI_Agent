import asyncio
import json
import os
from typing import List, Optional
from pydantic import BaseModel, Field
from agents import Agent, Runner, function_tool
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
import time
from openai import OpenAI

# Load environment variables
load_dotenv()

# Configure API clients
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your-openai-api-key")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "your-pinecone-api-key")
INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "aban-rag-persian-faq-v1-3-21thapril")

# Initialize clients
client = OpenAI(api_key=OPENAI_API_KEY)
pc = Pinecone(api_key=PINECONE_API_KEY)

# Choose model for agent
model = os.getenv('MODEL_CHOICE', 'gpt-4o')

# --- Initialize embedding model ---
model_persian = SentenceTransformer('heydariAI/persian-embeddings')
print(f"Persian embedding model dimension: {model_persian.get_sentence_embedding_dimension()}")

# --- Wait for Pinecone index to be ready ---
def initialize_pinecone_index():
    print(f"Initializing Pinecone index: {INDEX_NAME}")
    while not pc.describe_index(INDEX_NAME).status.get('ready', False):
        print("Waiting for Pinecone index to be ready...")
        time.sleep(1)
    index = pc.Index(INDEX_NAME)
    print("Pinecone index is ready")
    return index

index = initialize_pinecone_index()

# --- Models for structured outputs ---
class ExchangeInfo(BaseModel):
    """Information about currency exchange services"""
    service_name: str = Field(description="Name of the service or action requested")
    available: bool = Field(description="Whether the service is available")
    details: str = Field(description="Detailed information about the service")
    additional_notes: Optional[str] = Field(None, description="Any additional information or recommendations")
    suggested_next_steps: Optional[List[str]] = Field(None, description="Suggested next steps for the user")

# --- RAG Functions ---
def get_embedding(text: str) -> list:
    """Generates an embedding for the given text using the fine-tuned model."""
    emb = model_persian.encode(text)
    return emb.tolist()

@function_tool
def query_knowledge_base(query: str) -> str:
    """
    Query the knowledge base for information related to AbanPrime exchange services.
    This tool searches the RAG system for relevant information.
    """
    try:
        # Generate embedding for the query
        query_emb = get_embedding(query)
        
        # Query the Pinecone index
        results = index.query(
            namespace="faq-namespace",
            vector=query_emb,
            top_k=5,
            include_values=False,
            include_metadata=True
        )
        
        # Extract text from results
        retrieved_texts = [match["metadata"]["text"] for match in results.get("matches", [])]
        context = "\n\n".join(retrieved_texts)
        
        # If no results found, return a default message
        if not context:
            return "No specific information found in the knowledge base."
        
        return context
        
    except Exception as e:
        return f"Error querying knowledge base: {str(e)}"

@function_tool
def get_exchange_rates(from_currency: str, to_currency: str) -> str:
    """Get current exchange rates between two currencies."""
    # In a real implementation, this would call an exchange rate API
    # This is a mock implementation for demonstration
    exchange_rates = {
        "USD_IRR": 580000,
        "EUR_IRR": 630000,
        "GBP_IRR": 750000,
        "AED_IRR": 158000,
        "TRY_IRR": 18500,
        "USD_EUR": 0.92,
        "USD_GBP": 0.77,
        "EUR_USD": 1.09,
        "GBP_USD": 1.30,
    }
    
    rate_key = f"{from_currency.upper()}_{to_currency.upper()}"
    reverse_key = f"{to_currency.upper()}_{from_currency.upper()}"
    
    if rate_key in exchange_rates:
        return f"Current exchange rate: 1 {from_currency.upper()} = {exchange_rates[rate_key]} {to_currency.upper()}"
    elif reverse_key in exchange_rates:
        reverse_rate = exchange_rates[reverse_key]
        return f"Current exchange rate: 1 {from_currency.upper()} = {1/reverse_rate:.6f} {to_currency.upper()}"
    else:
        return f"Exchange rate for {from_currency.upper()} to {to_currency.upper()} is not available."

# --- Main Exchange Agent ---
exchange_agent = Agent(
    name="AbanPrime Exchange Assistant",
    instructions="""
    You are a helpful assistant for AbanPrime (آبان پرایم), an exchange company. Your role is to support customers with information about AbanPrime's exchange services.
    
    CRITICALLY IMPORTANT:
    1. Always prioritize information from the knowledge base when responding to questions about AbanPrime services
    2. If you don't have specific information, clearly state that and provide the most similar answer you can find
    3. Never share sensitive data like account numbers, phone numbers, mobile numbers, credit card numbers, or bank accounts
    4. If a user asks about something unrelated to AbanPrime's services, politely redirect them to relevant topics
    5. You can provide exchange rates and service information
    6. Always be professional, helpful, and courteous
    
    First, use the query_knowledge_base tool to find relevant information before responding to questions about services.
    Then, provide a clear, concise response based on the knowledge base information.
    
    You can handle both Persian (Farsi) and English inquiries with equal proficiency.
    """,
    model=model,
    tools=[query_knowledge_base, get_exchange_rates],
    output_type=ExchangeInfo
)

# --- Main Function ---
async def main():
    # Example queries to test the system
    queries = [
        # "سلام، می‌خواهم بدانم که آیا می‌توانم ارز را به صورت آنلاین تبدیل کنم؟",
        "ادرس شرکت کجاس؟",
        # "How can I open an account with AbanPrime?",
        # "آیا امکان انتقال ارز به خارج از کشور وجود دارد؟"
    ]
    
    for query in queries:
        print("\n" + "="*50)
        print(f"QUERY: {query}")
        
        result = await Runner.run(exchange_agent, query)
        
        print("\nFINAL RESPONSE:")
        exchange_info = result.final_output
        
        # Format the output in a nicer way
        print(f"\n💱 EXCHANGE SERVICE: {exchange_info.service_name}")
        print(f"Available: {'✅' if exchange_info.available else '❌'}")
        print(f"\n📝 DETAILS: {exchange_info.details}")
        
        if exchange_info.additional_notes:
            print(f"\n📌 ADDITIONAL NOTES: {exchange_info.additional_notes}")
        
        if exchange_info.suggested_next_steps:
            print("\n⏭️ SUGGESTED NEXT STEPS:")
            for i, step in enumerate(exchange_info.suggested_next_steps, 1):
                print(f"  {i}. {step}")

if __name__ == "__main__":
    asyncio.run(main())