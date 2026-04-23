from typing import Dict, List
from autogen import ConversableAgent
import sys
import os

#import json
#import math 
import numpy as np

#global dictionary to keep track of reviews that are being used 
restaurant_reviews_map: Dict[str, List[str]] = {}
current_reviews: List[str] = []

def load_restaurant_reviews() -> Dict[str, List[str]]:

    reviews_map: Dict[str, List[str]] = {}

#parse through the reviews 
    with open('restaurant-data.txt', 'r', encoding='utf-8') as text:
        for line in text:
            parts = line.split('.')
            restaurant_name = parts[0]
            review_text = '.'.join(parts[1:]).strip()
            if restaurant_name not in reviews_map:
                reviews_map[restaurant_name] = [review_text]
            else:
                reviews_map[restaurant_name].append(review_text)

    return reviews_map


#pass along the restaurant reivews that were extracted 
def fetch_restaurant_data(restaurant_name: str) -> Dict[str, List[str]]:

    global current_reviews

    current_reviews = restaurant_reviews_map[restaurant_name]

    return {restaurant_name: current_reviews}


#calculate the overall score 

def calculate_overall_score(restaurant_name: str, food_scores: List[int], customer_service_scores: List[int]) -> Dict[str, float]:
    N = min(len(food_scores), len(customer_service_scores))

    total = 0
    for i in range(N):
        total += np.sqrt(food_scores[i]**2 * customer_service_scores[i])
    
    result = (total / (N * np.sqrt(125))) * 10

    output_str = "{:.4f}".format(result)

    return {restaurant_name : output_str}

def get_data_fetch_agent_prompt(restaurant_query: str) -> str:
    return f"""
You are the Data Fetch Agent. The file 'restaurant-data.txt' has lines of the form:
<RestaurantName>. <review text>

You will extract the name of the resturant from the user query: {restaurant_query}
then you will give that name to 'fetch_restaurant_data". 
Remember that the restaurant names properly formatted are in the form: {restaurant_reviews_map.keys()}
Then you are to call the function 'fetch_restaurant_data(restaurant_name)' as given. Remember to account for typos as well and different cases
for example, if a user says "mcdonalds" you should know that they mean "McDonald's"

Here is an example of you should respond to a given query:
"How good is the food at subway"
then you execute fetch_restaurant_data("Subway")

Make sure to retain the restaurant name throughout the whole process as it is very important in the final output

"""
def get_entrypoint_prompt() -> str:
    return """Given a user query, you are to follow the following steps to give a review on a restaurant:
    1. Invoke the data fetch agent
    2. Use the output from data fetch agent to call the 'fetch_restaurant_data()' function with the suggested parameter
    3. Get the output from that function and give it to the data analysis agent
    4. Receive the analysis results (food and service scores) and hand them to the Scoring Agent.
	5.	Execute calculate_overall_score() using the Scoring Agent's suggested arguments.
	6.	combine the final score and return it to the user 

"""

def get_review_analysis_prompt() -> str:
    return """You are the Review Analyzer Agent. Refer to the below adjectives and their associated scores to determine the scores of restaurant based on which descriptors appear in the reviews.
	•	1: awful, horrible, disgusting
	•	2: bad, unpleasant, offensive
	•	3: average, uninspiring, forgettable
	•	4: good, enjoyable, satisfying
	•	5: awesome, incredible, amazing

    for all the reviews give the score in this format: [food_score:<Score>, customer_service_score: <Score>]
"""

def get_scoring_prompt() -> str:
    return """
You are in charge of scoring and calculating overall score for a restaurant. Use the scores from the entry point agent to calculate the average food and service quality

Take the list of scores, then call the calculate_overall_score(restaurant_name, food_scores, customer_service_scores) function using those parameters exactly
    This is an example of what the input output should look like. do not just return this restaurant name for every query

            - [food_score: 1, customer_service_score: 1]
            - [food_score: 2, customer_service_score: 2]
            - [food_score: 3, customer_service_score: 3]
            - [food_score: 4, customer_service_score: 4]
            - [food_score: 5, customer_service_score: 5]

            parameters: 
            {"restaurant_name":"Taco Bell","food_scores":[1,2,3,4,5],"customer_service_scores":[1,2,3,4,5]}
            
            Output:
            - 5.035
"""

def main(user_query: str):
    #import re
    global restaurant_reviews_map, current_reviews
    llm_config = {"config_list": [{"model": "gpt-4o-mini", "api_key": os.environ.get("OPENAI_API_KEY")}]}  

    restaurant_reviews_map = load_restaurant_reviews()

    entrypoint_message = get_entrypoint_prompt()

    review_analysis_prompt = get_review_analysis_prompt()

    scoring_prompt = get_scoring_prompt()

    data_fetch_prompt = get_data_fetch_agent_prompt(user_query)



    entrypoint_agent = ConversableAgent("entrypoint_agent", 
                        system_message=entrypoint_message, 
                        llm_config=llm_config)
    data_fetch_agent = ConversableAgent("data_fetch_agent",
                        system_message=data_fetch_prompt,
                        description="Chooses which data to fetch, giving arguments to use for fetch_restaurant_data",
                        llm_config=llm_config,
                        human_input_mode="NEVER",)

    review_analysis_agent = ConversableAgent("review_analysis_agent",
                            system_message=review_analysis_prompt,
                            description="Analyzes the restaurant reviews in the file",
                            llm_config=llm_config,
                            human_input_mode="NEVER",)

    scoring_agent = ConversableAgent("scoring_agent",
                    system_message=scoring_prompt,
                    description="Gives the parameters to call calculate_overall_score()",
                    llm_config=llm_config,
                    human_input_mode="NEVER",)

    entrypoint_agent.register_for_llm(name="fetch_restaurant_data", description="Fetches the reviews for a specific restaurant.")(fetch_restaurant_data)
    entrypoint_agent.register_for_execution(name="fetch_restaurant_data")(fetch_restaurant_data)

    entrypoint_agent.register_for_llm(name="calculate_overall_score", description="Calculate the overall score for the given restaurant.")(calculate_overall_score)
    entrypoint_agent.register_for_execution(name="calculate_overall_score")(calculate_overall_score)

    data_fetch_agent.register_for_llm(name="fetch_restaurant_data", description="Fetches the reviews for the given restaurant.")(fetch_restaurant_data)
    scoring_agent.register_for_llm(name="calculate_overall_score", description="Calculate the overall score for the given restaurant.")(calculate_overall_score)

    fetch_data = entrypoint_agent.initiate_chat(
            recipient= data_fetch_agent,
            message= user_query,
            max_turns= 2,
            summary_method="reflection_with_llm",
    )

    pretty_reviews = "".join(f"{i}. {review}\n" for i, review in enumerate(current_reviews))


    context = f"{fetch_data.summary} \n {pretty_reviews}"

    review_analysis = entrypoint_agent.initiate_chat(
            recipient= review_analysis_agent,
            message= context,
            max_turns= 1,
            summary_method="last_msg",
    )

    scores = review_analysis.summary

    scoring_result = entrypoint_agent.initiate_chat(
            recipient= scoring_agent,
            message= scores,
            max_turns= 2,
            summary_method="last_msg",
    )

    final_score = scoring_result.summary

    return final_score

if __name__ == "__main__":
    assert len(sys.argv) > 1, "Please ensure you include a query when executing main."
    main(sys.argv[1]) == "__main__"


