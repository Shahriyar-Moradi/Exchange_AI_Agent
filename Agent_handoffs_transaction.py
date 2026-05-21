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
import uuid

from datetime import datetime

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
def get_exchange_rate(source_currency: str, target_currency: str) -> dict:
    """
    Get the exchange rate between two currencies.
    
    Args:
        source_currency: The source currency code (e.g., USDT, AED, IRT)
        target_currency: The target currency code (e.g., USDT, AED, IRT)
        
    Returns:
        Dictionary containing buy and sell rates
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
        return {
            "error": f"Exchange rate for {source_currency}-{target_currency} is not available",
            "buy_price": 0,
            "sell_price": 0
        }
    
    try:
        # Call the API
        response = requests.get(endpoint, timeout=10)  # Add timeout to prevent hanging
        
        if response.status_code != 200:
            print(f"API error: {response.status_code} for {endpoint}")
            return {
                "error": f"API error: {response.status_code}",
                "buy_price": 0,
                "sell_price": 0
            }
        
        # Parse the JSON response
        json_data = response.json()
        
        # Debug: print the raw response
        print(f"Raw API response for {source_currency}-{target_currency}:")
        # print(json.dumps(json_data, indent=2))
        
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
            print(f"Error parsing price values: {e}")
            return {
                "error": f"Error parsing price values: {str(e)}",
                "buy_price": 0,
                "sell_price": 0
            }
        
        # If the pair is reversed, invert the rates
        if is_reversed:
            if best_sell_price > 0:
                best_sell_price = float(best_sell_price_str) if best_sell_price_str and best_sell_price_str != "0" else 0
                # best_sell_price = 1 / best_sell_price
            if best_buy_price > 0:
                best_buy_price = float(best_buy_price_str) if best_buy_price_str and best_buy_price_str != "0" else 0
                # best_buy_price = 1 / best_buy_price
            # Swap buy and sell prices
            best_buy_price, best_sell_price = best_sell_price, best_buy_price
            
        return {
            "buy_price": best_buy_price,
            "sell_price": best_sell_price
        }
    
    except Exception as e:
        print(f"Error fetching exchange rate: {str(e)}")
        return {
            "error": f"Error fetching exchange rate: {str(e)}",
            "buy_price": 0,
            "sell_price": 0
        }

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



class TransactionDraft(BaseModel):
    """Draft of a transaction before confirmation"""
    transaction_id: str = Field(description="Unique ID for this transaction draft")
    source_currency: str = Field(description="Source currency code (e.g., USDT, AED, IRT)")
    target_currency: str = Field(description="Target currency code (e.g., USDT, AED, IRT)")
    source_amount: float = Field(description="Amount in source currency")
    target_amount: float = Field(description="Amount in target currency")
    rate: float = Field(description="Exchange rate used for calculation")
    timestamp: str = Field(description="Timestamp of draft creation")
    status: str = Field(description="Status of the transaction draft (pending, confirmed, etc.)")


    
class Transaction(BaseModel):
    """Confirmed transaction data"""
    transaction_id: str = Field(description="Unique ID for this transaction")
    user_id: str = Field(description="User ID associated with the transaction")
    source_currency: str = Field(description="Source currency code")
    target_currency: str = Field(description="Target currency code")
    source_amount: float = Field(description="Amount in source currency")
    target_amount: float = Field(description="Amount in target currency")
    rate: float = Field(description="Exchange rate used")
    timestamp: str = Field(description="Timestamp of transaction")
    status: str = Field(description="Status of the transaction (completed, pending, failed)")



# --- Models for structured outputs ---
# class ExchangeInfo(BaseModel):
#     """Information about currency exchange services"""
#     service_name: str = Field(description="Name of the service or action requested")
#     available: bool = Field(description="Whether the service is available")
#     details: str = Field(description="Detailed information about the service")
#     additional_notes: Optional[str] = Field(None, description="Any additional information or recommendations")
#     suggested_next_steps: Optional[List[str]] = Field(None, description="Suggested next steps for the user")
    

class ExchangeInfo(BaseModel):
    """Information about currency exchange services"""
    service_name: str = Field(description="Name of the service or action requested")
    available: bool = Field(description="Whether the service is available")
    details: str = Field(description="Detailed information about the service")
    additional_notes: Optional[str] = Field(None, description="Any additional information or recommendations")
    suggested_next_steps: Optional[List[str]] = Field(None, description="Suggested next steps for the user")
    
    transaction_draft: Optional[TransactionDraft] = None
    awaiting_confirmation: Optional[bool] = None
# In-memory storage for transaction drafts
transaction_drafts = {}





@function_tool
def create_transaction_draft(
    source_currency: str,
    target_currency: str,
    source_amount: Optional[float] = None,
    target_amount: Optional[float] = None
) -> dict:
    """
    Create a transaction draft with the specified details.
    Either source_amount or target_amount should be provided.
    
    Args:
        source_currency: The source currency code (e.g., USDT, AED, IRT)
        target_currency: The target currency code (e.g., USDT, AED, IRT)
        source_amount: The amount in source currency (optional if target_amount is provided)
        target_amount: The amount in target currency (optional if source_amount is provided)
        
    Returns:
        Dictionary containing the transaction draft details
    """
    # Normalize currency codes
    source_currency = source_currency.upper()
    target_currency = target_currency.upper()
    
    # Convert IRR to IRT if needed
    if source_currency == "IRR":
        source_currency = "IRT"
    if target_currency == "IRR":
        target_currency = "IRT"
    
    # Initialize amounts to proper values if they're None
    if source_amount is None:
        source_amount = 0
    if target_amount is None:
        target_amount = 0
    
    # Get current exchange rate
    rate_result = get_exchange_rate(source_currency, target_currency)
    
    if "error" in rate_result and rate_result.get("buy_price", 0) == 0 and rate_result.get("sell_price", 0) == 0:
        return {
            "error": f"Cannot create transaction draft: {rate_result.get('error', 'Exchange rate not available')}",
            "transaction_id": ""
        }
    
    # Use sell_price for user buying target currency (giving source currency)
    rate = rate_result.get("sell_price", 0)
    
    # Calculate the missing amount
    if source_amount > 0 and target_amount == 0:
        target_amount = source_amount * rate
    elif target_amount > 0 and source_amount == 0:
        source_amount = target_amount / rate if rate > 0 else 0
    elif source_amount > 0 and target_amount > 0:
        # Both provided - keep source_amount and recalculate target_amount
        target_amount = source_amount * rate
    else:
        return {
            "error": "Either source_amount or target_amount must be greater than zero",
            "transaction_id": ""
        }
    
    # Create a unique ID for this transaction draft
    transaction_id = str(uuid.uuid4())
    timestamp = datetime.now().isoformat()
    
    # Create the transaction draft
    draft = TransactionDraft(
        transaction_id=transaction_id,
        source_currency=source_currency,
        target_currency=target_currency,
        source_amount=source_amount,
        target_amount=target_amount,
        rate=rate,
        timestamp=timestamp,
        status="pending"
    )
    
    # Store the draft
    transaction_drafts[transaction_id] = draft.dict()
    
    return {
        "transaction_id": transaction_id,
        "source_currency": source_currency,
        "target_currency": target_currency,
        "source_amount": source_amount,
        "target_amount": target_amount,
        "rate": rate,
        "timestamp": timestamp,
        "status": "pending"
    }
@function_tool
def confirm_transaction(transaction_id: str, user_id: Optional[str] = None) -> dict:
    """
    Confirm a transaction draft and create a completed transaction.
    
    Args:
        transaction_id: The ID of the transaction draft to confirm
        user_id: The user ID to associate with this transaction
        
    Returns:
        Dictionary containing the confirmed transaction details or error
    """
    # Use default user_id if none provided
    if user_id is None:
        user_id = "default_user"
        
    # Check if the transaction draft exists
    if transaction_id not in transaction_drafts:
        return {
            "error": "Transaction draft not found",
            "success": False
        }
    
    # Get the draft
    draft = transaction_drafts[transaction_id]
    
    # Create a transaction from the draft
    transaction = Transaction(
        transaction_id=draft["transaction_id"],
        user_id=user_id,
        source_currency=draft["source_currency"],
        target_currency=draft["target_currency"],
        source_amount=draft["source_amount"],
        target_amount=draft["target_amount"],
        rate=draft["rate"],
        timestamp=datetime.now().isoformat(),
        status="completed"
    )
    
    # In a real implementation, you would save this to a database
    # For now, just print it and return success
    print(f"Transaction confirmed: {transaction.dict()}")
    
    # Remove the draft
    transaction_drafts.pop(transaction_id)
    
    return {
        "success": True,
        "transaction_id": transaction.transaction_id,
        "source_currency": transaction.source_currency,
        "target_currency": transaction.target_currency,
        "source_amount": transaction.source_amount,
        "target_amount": transaction.target_amount,
        "rate": transaction.rate,
        "timestamp": transaction.timestamp,
        "status": transaction.status
    }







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
    
    
    
    

transaction_agent = Agent(
    name="Transaction Assistant",
    instructions="""
    You are a financial assistant for creating orders and transactions for AbanPrime exchange services.
    Always follow these steps:
     Always follow these steps:
    1. Identify which currencies the user is interested in from their message
    2. If they don't mention specific currencies, politely ask which currencies they want to exchange
    3. Identify if they want to buy or sell (if applicable)
    4. Use the get_exchange_rate tool to fetch the current rates
    5. Provide a clear and helpful response with the exchange rate information
    
    5. Check if they want to create a transaction/order/deal
    6. Use the appropriate tools to either:
       - Get the exchange rate with get_exchange_rate tool
       - Create a transaction draft with create_transaction_draft tool
    6. Provide a clear and helpful response with the requested information
    
    When processing TRANSACTIONS:
    1. If you detect a user wants to create a transaction or make a deal (using keywords like "معامله", "سفارش", "تراکنش"), follow this process:
       a. Identify source_currency and target_currency
       b. Ask for and extract the source_amount or target_amount if not provided
       c. Calculate the conversion with current rates
       d. Create a transaction draft using create_transaction_draft tool
       e. Show a summary of the draft in Persian and ASK FOR CONFIRMATION
       f. Only if the user explicitly confirms, call confirm_transaction to finalize
    
    2. When showing transaction summaries in Persian, format them like:
       '''
       [SUMMARY] خلاصه معامله:
       
       [EXCHANGE] تبدیل: {source_amount} {source_currency_name} به {target_currency_name}
       [AMOUNT] مبلغ قابل دریافت: {target_amount} {target_currency_name}
       [RATE] نرخ تبدیل: {rate}
       
       برای تایید این معامله، لطفا تایید کنید.
       '''
    
    3. Look for confirmation keywords like "تایید", "ثبت", "موافقم", "درسته", "ok", "yes", "confirm"
    
    When providing exchange rates:
    - If the user wants to buy a currency, focus on the sell price (what they would pay)
    - If the user wants to sell a currency, focus on the buy price (what they would receive)
    - Always explain what the numbers mean in context (e.g., "1 USDT = 3.67 AED")
    
    Be helpful and informative. When providing exchange rates, explain what the buy and sell prices mean in the context of currency exchange.
    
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
    
    And detect deal/transaction intent using:
    - Deal: ["معامله", "سفارش", "تراکنش", "ثبت سفارش", "ثبت معامله", "معامله کنم", "deal", "order", "transaction"]
    
    And detect confirmation using:
    - Confirm: ["تایید", "ثبت", "موافقم", "درسته", "انجام بده", "ok", "yes", "confirm", "ثبت کن", "قبول"]
    
    If the API fails to provide rates, explain to the user that the exchange rate information is not available at the moment.
    
    IMPORTANT: Always use the actual API data from the provided endpoints. Do not use any fallback or fake data.
    
    First, use the query_knowledge_base tool to find relevant information before responding to questions about services.
    Then, provide a clear, concise response based on the knowledge base information.
    
    You can handle only Persian (Farsi) inquiries with equal proficiency.
    """,
    model=model,
    tools=[ get_exchange_rate, create_transaction_draft, confirm_transaction],
    output_type=TransactionDraft
)


# --- Main Exchange Agent ---
exchange_agent = Agent(
    name="AbanPrime Exchange Assistant",
    instructions="""
    You are a native Persian (Farsi) speaker and you are a helpful and very friendly assistant for AbanPrime (آبان پرایم), an exchange company. Your role is to support customers only in persian (farsi) language with information about AbanPrime's exchange services.
    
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
    1. Identify which currencies the user is interested in from their message
    2. If they don't mention specific currencies, politely ask which currencies they want to exchange
    3. Identify if they want to buy or sell (if applicable)
    4. Use the get_exchange_rate tool to fetch the current rates
    5. Provide a clear and helpful response with the exchange rate information
    
    When providing exchange rates:
    - If the user wants to buy a currency, focus on the sell price (what they would pay)
    - If the user wants to sell a currency, focus on the buy price (what they would receive)
    - Always explain what the numbers mean in context (e.g., "1 USDT = 3.67 AED")
    
    Be helpful and informative. When providing exchange rates, explain what the buy and sell prices mean in the context of currency exchange.
    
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
    
    If the API fails to provide rates, explain to the user that the exchange rate information is not available at the moment.
    
    IMPORTANT: Always use the actual API data from the provided endpoints. Do not use any fallback or fake data.

    
    First, use the query_knowledge_base tool to find relevant information before responding to questions about services.
    Then, provide a clear, concise response based on the knowledge base information.
    
    You can handle only Persian (Farsi) inquiries with equal proficiency.
    """,
    model=model,
    tools=[query_knowledge_base, get_exchange_rate],
    handoffs=[transaction_agent],
    output_type=ExchangeInfo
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
        " می‌خوام ۱۰۰ تتر بخرم با تومن بخرم",
        "می‌خوام معامله کنم، ۱۰۰ دلار به تومان",
        "تایید می‌کنم"
        "امروز می خوام از ایران ۱۰۰ میلیون تومن بزنم توی دبی درهم دریافت کنم",
        "امروز می خوام از دبی ۱۰۰ درهم بزنم توی ایران دریافت کنم"
        "می‌خوام معامله کنم، ۱۰۰ دلار به تومان"
    ]
    
    for query in queries:
        print("\n" + "="*50)
        print(f"QUERY: {query}")
        
        result = await Runner.run(exchange_agent, query)
        transaction_result=await Runner.run(transaction_agent, query)
        
        print("\nFINAL RESPONSE:")
        exchange_info = result.final_output
        transaction_info = transaction_result.final_output
        print(f"Transaction Info: {transaction_info}")
        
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