import asyncio
from typing import List
from pydantic import BaseModel, Field
from agents import Agent, Runner
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

model = 'gpt-4o'

# --- Models for structured outputs ---

class Exchange(BaseModel):
    source_currency: str
    taregt_currency: str
    rate: int
    amount: float
    fee: float
    total: float
    source_account: str
    target_account: str
    # activities: List[str] = Field(description="List of recommended activities")
    # notes: str = Field(description="Additional notes or recommendations")

# --- Main Travel Agent ---

travel_agent = Agent(
    name="Exchange Agent",
    instructions="""
    You are a comprehensive exchange assistant that helps users exchange their currency.
    
    You can create personalized exchange itineraries based on the user's source and target currencies and preferences.
    
    Always be helpful, informative, and enthusiastic about exhange rates and deals. Provide specific recommendations
    based on the user's interests and preferences.
    
    When creating exchange deal, consider:
    - source and target currencies
    - amount to exchange
    - rate of exchange
    """,
    model=model,
    output_type=Exchange
)

# --- Main Function ---

async def main():
    # Example queries to test the system
    queries = [
        # "امروز می‌خوان ۱۰۰ میلیون تومن از ایران برام درهم بزنن، من اینجا درهم بگیرم امروز انجام میشه",
        "امروز می خوام از ایران ۱۰۰ میلیون تومن بزنم توی دبی درهم دریافت کنم"
        # "من درهم خرید توی ابان پرایم می خوام درهم رو توی حسابم در بانک امارات دبی دریافت کنم"
        # "من 100 درهم خرید توی ابان پرایم می خوام درهم رو توی حسابم در بانک امارات دبی دریافت کنم"
        
    ]
    
    for query in queries:
        print("\n" + "="*50)
        print(f"QUERY: {query}")
        
        result = await Runner.run(travel_agent, query)
        
        print("\nFINAL RESPONSE:")
        exchange_plan = result.final_output
        
        # Format the output in a nicer way
        # print(f"\n🌍 TRAVEL PLAN FOR {} 🌍")
        print(f"source: {exchange_plan.source_currency} {exchange_plan.amount}")
        print(f" target: {exchange_plan.taregt_currency} ")
        # print(f"exchange deal: {exchange_plan.taregt_currency} ")
        print(f"amount: {exchange_plan.amount}")
        print(f"source account: {exchange_plan.source_account}")
        print(f"target account: {exchange_plan.target_account}")
        
        # print("\n🎯 RECOMMENDED ACTIVITIES:")
        # for i, activity in enumerate(travel_plan.activities, 1):
        #     print(f"  {i}. {activity}")
        
        # print(f"\n📝 NOTES: {travel_plan.notes}")

if __name__ == "__main__":
    asyncio.run(main())
