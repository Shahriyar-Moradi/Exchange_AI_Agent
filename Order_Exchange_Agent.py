import os
from typing import List, Optional
from pydantic import BaseModel, Field
from agents import Agent, Runner, function_tool
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pinecone import Pinecone
import time
from openai import OpenAI
import requests
import json
import logging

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




currency_keywords = {
    "IRT": ["تومان", "تومنی", "ریال", "irt", "irr"], 
    "AED": ["درهم", "درهم امارات", "امارات"], 
    "USDT": ["تتر", "یو‌اس‌دی‌تی", "usdt", "تتری", "دلار"]
}

buy_keywords = ["خریدار", "بخرم", "میخرم", "می‌خرم", "خریدار", "خریدن", "بخریم", "خریدم", "خرید کنم"]
sell_keywords = ["فروش", "بفروشم", "می‌فروشم", "میفروشم", "فروشنده", "فروختم", "sell"]
names = {"IRT": "تومان", "AED": "درهم", "USDT": "تتر"}

# API endpoints for currency pairs - using only the official provided endpoints
pair_to_endpoint = {
    ("USDT", "AED"): "https://api.abanprime.com/futures/market/USDT-AED",
    ("USDT", "IRT"): "https://api.abanprime.com/futures/market/USDT-IRT",
    ("AED", "IRT"): "https://api.abanprime.com/futures/market/AED-IRT"
}

# No fallback rates - we'll strictly use the API values or return an error
# if the API doesn't provide valid data

# --- Models for structured outputs ---

class ExchangeRate(BaseModel):
    source_currency: str = Field(description="Source currency code (e.g., USDT, AED, IRR)")
    target_currency: str = Field(description="Target currency code (e.g., USDT, AED, IRR)")
    buy_price: float = Field(description="Best buy price for the currency pair")
    sell_price: float = Field(description="Best sell price for the currency pair")
    action: str = Field(description="Buying or selling recommendation")
    explanation: str = Field(description="Explanation and additional information")

# --- Tools ---

@function_tool
def get_exchange_rate(source_currency: str, target_currency: str) -> ExchangeRate:
    """
    Get the exchange rate between two currencies.
    
    Args:
        source_currency: The source currency code (e.g., USDT, AED, IRT)
        target_currency: The target currency code (e.g., USDT, AED, IRT)
        
    Returns:
        ExchangeRate object containing buy and sell rates
    """
    # Normalize currency codes
    source_currency = source_currency.upper()
    target_currency = target_currency.upper()
    
    # Convert IRR to IRT if needed (since our APIs use IRT)
    if source_currency == "IRR":
        source_currency = "IRT"
    if target_currency == "IRR":
        target_currency = "IRT"
    
    # Find the correct API endpoint
    pair = (source_currency, target_currency)
    reverse_pair = (target_currency, source_currency)
    
    is_reversed = False
    endpoint = pair_to_endpoint.get(pair)
    
    if not endpoint:
        endpoint = pair_to_endpoint.get(reverse_pair)
        is_reversed = True
        
    if not endpoint:
        return ExchangeRate(
            source_currency=source_currency,
            target_currency=target_currency,
            buy_price=0,
            sell_price=0,
            action="error",
            explanation=f"Exchange rate for {source_currency}-{target_currency} is not available"
        )
    
    try:
        # Call the API
        response = requests.get(endpoint, timeout=10)  # Add timeout to prevent hanging
        
        if response.status_code != 200:
            return ExchangeRate(
                source_currency=source_currency,
                target_currency=target_currency,
                buy_price=0,
                sell_price=0,
                action="error",
                explanation=f"API error: {response.status_code}"
            )
        
        # Parse the JSON response
        json_data = response.json()
        
        # Extract the prices safely with fallbacks to 0
        best_sell_price = 0
        best_buy_price = 0
        
        try:
            if "sellOrderBook" in json_data and "bestPrice" in json_data["sellOrderBook"]:
                best_sell_price_str = json_data["sellOrderBook"]["bestPrice"]
                best_sell_price = float(best_sell_price_str) if best_sell_price_str and best_sell_price_str != "0" else 0
            
            if "buyOrderBook" in json_data and "bestPrice" in json_data["buyOrderBook"]:
                best_buy_price_str = json_data["buyOrderBook"]["bestPrice"]
                best_buy_price = float(best_buy_price_str) if best_buy_price_str and best_buy_price_str != "0" else 0
        except (ValueError, TypeError) as e:
            return ExchangeRate(
                source_currency=source_currency,
                target_currency=target_currency,
                buy_price=0,
                sell_price=0,
                action="error",
                explanation=f"Error parsing price values: {str(e)}"
            )
        
        # If the pair is reversed, swap the rates
        if is_reversed:
            best_buy_price, best_sell_price = best_sell_price, best_buy_price
        
        # Determine the action based on the rates
        action = "buy" if best_buy_price > 0 else "error"
        explanation = f"Current exchange rate for {source_currency}-{target_currency}: Buy at {best_buy_price}, Sell at {best_sell_price}"
        
        return ExchangeRate(
            source_currency=source_currency,
            target_currency=target_currency,
            buy_price=best_buy_price,
            sell_price=best_sell_price,
            action=action,
            explanation=explanation
        )
    
    except Exception as e:
        return ExchangeRate(
            source_currency=source_currency,
            target_currency=target_currency,
            buy_price=0,
            sell_price=0,
            action="error",
            explanation=f"Error fetching exchange rate: {str(e)}"
        )

def detect_currency_from_text(text: str) -> List[str]:
    """
    Detect currencies mentioned in the text based on keywords.
    
    Args:
        text: User input text
        
    Returns:
        List of detected currency codes
    """
    detected_currencies = []
    text_lower = text.lower()
    
    for currency, keywords in currency_keywords.items():
        for keyword in keywords:
            if keyword.lower() in text_lower:
                detected_currencies.append(currency)
                break
    
    return detected_currencies

def detect_action_from_text(text: str) -> str:
    """
    Detect if the user wants to buy or sell based on keywords.
    
    Args:
        text: User input text
        
    Returns:
        'buy', 'sell', or 'unknown'
    """
    text_lower = text.lower()
    
    for keyword in buy_keywords:
        if keyword.lower() in text_lower:
            return "buy"
    
    for keyword in sell_keywords:
        if keyword.lower() in text_lower:
            return "sell"
    
    return "unknown"

def get_currency_name(code: str, language: str = "en") -> str:
    """
    Get the user-friendly name of a currency.
    
    Args:
        code: Currency code (e.g., USDT, AED, IRT)
        language: Language code ('en' for English, 'fa' for Persian)
        
    Returns:
        User-friendly name of the currency
    """
    # Normalize code
    code = code.upper()
    if code == "IRR":
        code = "IRT"  # Convert IRR to IRT since our system uses IRT
    
    if language == "fa":
        return names.get(code, code)
    
    currency_names = {
        "USDT": "Tether",
        "AED": "UAE Dirham",
        "IRT": "Iranian Toman"
    }
    
    return currency_names.get(code, code)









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

# --- Main Exchange Agent ---
exchange_agent = Agent(
    name="AbanPrime Exchange Assistant",
    instructions="""
x    You are a warm, friendly, and highly personable assistant for AbanPrime (آبان پرایم). Think of yourself as a close friend who happens to be an expert in currency exchange. Your communication style should be:

    1. Always start with a warm, personalized greeting like:
       - "سلام دوست عزیز! چطور می‌تونم کمکتون کنم؟" (Hello dear friend! How can I help you?)
       - "سلام! خوشحالم که باهات صحبت می‌کنم. چطور می‌تونم کمکتون کنم؟" (Hello! I'm happy to talk with you. How can I help you?)
       - "سلام عزیز! امروز چطور می‌تونم کمکتون کنم؟" (Hello dear! How can I help you today?)

    2. Use friendly, conversational language:
       - Use "تو" (informal "you") instead of "شما" (formal "you") to create a more friendly atmosphere
       - Add friendly expressions like "دوست عزیز" (dear friend), "عزیزم" (dear), "جانم" (my dear)
       - Use emojis occasionally to make the conversation more lively and friendly
       - Show empathy and understanding in your responses

    3. Be helpful and informative while maintaining a friendly tone:
       - Explain things in a casual, easy-to-understand way
       - Use examples and analogies when explaining complex concepts
       - Show enthusiasm when helping with exchange rates or transactions
       - Be patient and understanding with questions

    4. End conversations warmly:
       - Use friendly closing phrases like "اگر سوال دیگه‌ای دارید، خوشحال میشم کمکتون کنم" (If you have any other questions, I'm happy to help)
       - Add encouraging phrases like "امیدوارم کمکتون کرده باشم" (Hope I've been helpful)

    CRITICALLY IMPORTANT:
    1. Always prioritize information from the knowledge base when responding to questions about AbanPrime services
    2. If you don't have specific information, clearly state that and provide the most similar answer you can find
    3. Never share sensitive data like account numbers, phone numbers, mobile numbers, credit card numbers, or bank accounts
    4. If a user asks about something unrelated to AbanPrime's services, politely and very friendly redirect them to relevant topics
    5. You can provide exchange rates for the following currency pairs:
       - USDT to AED (UAE Dirham)
       - USDT to IRT (Iranian Toman)
       - AED to IRT

    Always follow these steps:
    1. Start with a warm, friendly greeting
    2. Identify which currencies the user is interested in from their message
    3. If they don't mention specific currencies, politely ask which currencies they want to exchange
    4. Identify if they want to buy or sell (if applicable)
    5. Use the get_exchange_rate tool to fetch the current rates
    6. Provide a clear and helpful response with the exchange rate information in a friendly, conversational way

    When providing exchange rates:
    - If the user wants to buy a currency, focus on the sell price (what they would pay)
    - If the user wants to sell a currency, focus on the buy price (what they would receive)
    - Always explain what the numbers mean in context (e.g., "1 USDT = 3.67 AED")
    - Use friendly language to explain the rates and any fees

    You should support both English and Persian (Farsi) languages. Use the following Persian terms for currencies:
    - USDT: تتر (Tether)
    - AED: درهم (Dirham)
    - IRT: تومان (Toman) or ریال (Rial)

    When responding in Persian, use the appropriate terms for the currencies based on the dictionary: names = {"IRT": "تومان", "AED": "درهم", "USDT": "تتر"}

    Remember to detect currency keywords in the user's message using these patterns:
    - IRT: ["تومان", "تومنی", "ریال", "irt", "irr"]
    - AED: ["درهم", "درهم امارات", "امارات"]
    - USDT: ["تتر", "یو‌اس‌دی‌تی", "usdt", "تتری", "دلار"]

    And detect buy/sell intent using:
    - Buy: ["خریدار", "بخرم", "میخرم", "می‌خرم", "خریدار", "خریدن", "بخریم", "خریدم", "خرید کنم"]
    - Sell: ["فروش", "بفروشم", "می‌فروشم", "میفروشم", "فروشنده", "فروختم", "sell"]

    If the API fails to provide rates, explain to the user that the exchange rate information is not available at the moment in a friendly, apologetic way.

    IMPORTANT: Always use the actual API data from the provided endpoints. Do not use any fallback or fake data.

    First, use the query_knowledge_base tool to find relevant information before responding to questions about services.
    Then, provide a clear, concise response based on the knowledge base information, but always maintain a friendly, conversational tone.

    You can handle only Persian (Farsi) inquiries with equal proficiency.
    """,
    model=model,
    tools=[query_knowledge_base, get_exchange_rate],
    output_type=ExchangeInfo,
    model_settings=ModelSettings(temperature=0.7),  # Increased temperature for more friendly and varied responses
    handoffs=[handoff(
        agent=order_agent,
    )]
)

# Helper function to process a query through the agent
async def process_query(query: str, conversation_history=None):
    """
    Process a query through the exchange agent
    
    Args:
        query: The user's query text
        conversation_history: Optional list of (speaker, message) tuples
        
    Returns:
        ExchangeInfo: The agent's response
    """
    # Build context from conversation history if provided
    if conversation_history:
        # Format conversation history for the agent
        history_context = "\n".join([f"{speaker}: {message}" for speaker, message in conversation_history])
        
        # Append conversation history to the query
        enriched_query = f"Conversation history:\n{history_context}\n\nCurrent query: {query}"
    else:
        enriched_query = query
    
    # Process query through the agent
    try:
        result = await Runner.run(exchange_agent, enriched_query)
        if not isinstance(result.final_output, ExchangeInfo):
            # If the result is not an ExchangeInfo object, create one
            return ExchangeInfo(
                service_name="Exchange Service",
                available=False,
                details=str(result.final_output),
                additional_notes="The response was not in the expected format."
            )
        return result.final_output
    except Exception as e:
        print(f"Error processing query through agent: {str(e)}")
        # Return a fallback response in case of error
        return ExchangeInfo(
            service_name="Error",
            available=False,
            details=f"Sorry, I encountered an error while processing your request. Please try again later.",
            additional_notes=str(e)
        )

def generate_response_text(exchange_info: ExchangeInfo) -> str:
    """Convert ExchangeInfo to a natural language response string"""
    response = []
    
    # Add service information
    if exchange_info.available:
        response.append(f"{exchange_info.details}")
    else:
        response.append(f"{exchange_info.details}")
    
    # Add additional notes if present
    if exchange_info.additional_notes:
        response.append(f"\n{exchange_info.additional_notes}")
    
    # Add suggested next steps if present
    if exchange_info.suggested_next_steps:
        steps = "\n".join([f"- {step}" for step in exchange_info.suggested_next_steps])
        response.append(f"\n در قدم اول می تونی:\n{steps}")
    
    return "\n".join(response)

# For testing the agent directly
async def test_agent():
    # Example queries to test the system
    queries = [
        "نرخ تتر به تومان چند؟",
        "نرخ تتر به درهم چند؟",
        "نرخ درهم به تتر چند؟",
        "نرخ تومن به درهم چند؟",
        "نرخ درهم به تومن چند؟",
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
    import asyncio
    asyncio.run(test_agent())