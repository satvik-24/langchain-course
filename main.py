from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage,SystemMessage,ToolMessage
from langsmith import traceable

MAX_ITERATIONS = 5
MODEL = "gemma4:e4b"

#------Tool------


@tool
def get_product_price(product: str)-> float:
    """Lookup the price of a product in the catalog"""
    print(f"executing get_product for {product}")
    prices = {"laptop":1299.99,"headphones":150.99,"keyboard":89.50}
    return prices.get(product,0)


@tool
def apply_discount(price:float,tier:str)-> float:
    """Apply discount tier to a price and return final price
    Available tiers: bronze, silver, gold"""
    print(f"executing apply discount for {tier} and on {price}")
    discount_perct= {"bronze":5 ,"silver":12,"gold":25}
    discount=discount_perct.get(tier,0)
    return round(price*(1-discount/100),2)

@traceable(name="langchain Agent loop")
def run_agents(question: str):
    tools = [get_product_price,apply_discount]
    tool_dict = {t.name: t for t in tools}


    llm = init_chat_model(f"ollama:{MODEL}",temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    print(f"Question: {question}")

    print("=" * 60)

    messages= [
        SystemMessage(
            content=(
                "You are helpful shopping assistant"
                "You have access to a product catalog tool"
                "and a discount tool.\n\n"
                "STRICT RULES - you must follow these exactly:\n"
                "1.Never guess or assume any product price."
                "You must call get_product_price to get real price"
                "2. Only call apply_discount After you have received a price from get_product_price. Pass the exact price ,"
                "returned by get_product_price - do not pass made-up number. \n"
                "3. NEVER calcuate discount yourself using math"
                "Always use apply_discount tool. \n"
                "4. If user does not specify a discount tier ,"
                "ask them which tier to use - do not assume one."
            )
        ),
        HumanMessage(content=question),

    ]
    #loop
    for iteration in range(1, MAX_ITERATIONS+1):
        print(f"\n---ITERATION {iteration}----")
        ai_message = llm_with_tools.invoke(messages)

        tool_calls=ai_message.tool_calls

        #if no tool calls, this is final answer 
        if not tool_calls:
            print(f"\nFinal answer: {ai_message}")
            return ai_message.content
        
        #process only one tool per iteration -- process only first tool call
        tool_call=tool_calls[0]
        tool_name=tool_call.get("name")
        tool_args=tool_call.get("args",{})
        tool_call_id = tool_call.get("id")

        print(f"tool selected {tool_name} with args: {tool_args}")

        tool_to_use = tool_dict.get(tool_name)
        if tool_to_use is None:
            raise ValueError(f"Tool '{tool_name}' not found")
        

        observation=tool_to_use.invoke(tool_args)
        print(f" tool result : {observation}")

        messages.append(ai_message)
        messages.append(
            ToolMessage(content=str(observation),tool_call_id=tool_call_id)
        )
    print("error: max iiterations reached without final ans")
    return None

def main():
    print("Hello from langchain-course!")
    result = run_agents("what is price of laptop after applying gold discount")


if __name__ == "__main__":
    main()
