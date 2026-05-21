import asyncio
import json
import requests
from typing import List, Optional, Dict, Tuple
from pydantic import BaseModel, Field
from agents import Agent, Runner, function_tool
from dotenv import load_dotenv
import os
import re

# Load environment variables
load_dotenv()

model = os.getenv('MODEL_CHOICE', 'gpt-4o')

# --- Currency configuration ---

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
def get_exchange_rate(source_currency: str, target_currency: str) -> Dict:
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
                best_sell_price = 1 / best_sell_price
            if best_buy_price > 0:
                best_buy_price = 1 / best_buy_price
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

# --- Main Exchange Agent ---

exchange_agent = Agent(
    name="Currency Exchange Agent",
    instructions="""
    You are a helpful currency exchange assistant that helps users get exchange rates between different currencies.
    
    You can provide exchange rates for the following currency pairs:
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
    """,
    model=model,
    tools=[get_exchange_rate],
    output_type=ExchangeRate
)

# --- Main Function ---

async def main():
    # Example queries to test the system
    queries = [
        # "What's the exchange rate for USDT to AED?",
        # "میخوام تتر بخرم، نرخش چنده؟",  # I want to buy Tether, what's the rate?
        # "می‌خوام درهم رو به تومان تبدیل کنم",  # I want to convert Dirham to Toman
        "بهترین قیمت برای تبدیل درهم به تومان چقدره؟",  # What's the best rate for converting Dirham to Toman?
    ]
    
    for query in queries:
        print("\n" + "="*50)
        print(f"QUERY: {query}")
        
        result = await Runner.run(exchange_agent, query)
        
        print("\nFINAL RESPONSE:")
        exchange_info = result.final_output
        
        # Format the output in a nicer way
        print(f"\n💱 EXCHANGE RATE: {exchange_info.source_currency} ➡️ {exchange_info.target_currency}")
        
        # Show appropriate message if rates are available
        if exchange_info.buy_price > 0 or exchange_info.sell_price > 0:
            print(f"Buy Price: {exchange_info.buy_price}")
            print(f"Sell Price: {exchange_info.sell_price}")
            print(f"Recommended Action: {exchange_info.action}")
        else:
            print("Exchange rate information is not available at the moment.")
        
        print(f"\n📝 EXPLANATION: {exchange_info.explanation}")

# Additional test function to check API connectivity
async def test_apis():
    """Test function to check API connectivity for all endpoints"""
    print("\n===== TESTING API ENDPOINTS =====")
    
    endpoints = [
        "https://api.abanprime.com/futures/market/USDT-AED",
        "https://api.abanprime.com/futures/market/USDT-IRT",
        "https://api.abanprime.com/futures/market/AED-IRT"
    ]
    
    for endpoint in endpoints:
        print(f"\nTesting endpoint: {endpoint}")
        try:
            response = requests.get(endpoint, timeout=10)
            print(f"Status code: {response.status_code}")
            
            if response.status_code == 200:
                data = response.json()
                if "sellOrderBook" in data and "buyOrderBook" in data:
                    sell_price = data["sellOrderBook"].get("bestPrice", "N/A")
                    buy_price = data["buyOrderBook"].get("bestPrice", "N/A")
                    print(f"Buy price: {buy_price}")
                    print(f"Sell price: {sell_price}")
                else:
                    print("Unexpected API response structure")
            else:
                print("Failed to get successful response")
        except Exception as e:
            print(f"Error testing endpoint: {str(e)}")
    
    print("\n===== API TESTING COMPLETE =====\n")

if __name__ == "__main__":
    # First test the API endpoints
    asyncio.run(test_apis())
    
    # Then run the main example queries
    asyncio.run(main())