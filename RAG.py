# import useful libraries 
import pandas as pd
import numpy as np 
import google.generativeai as genai 




# load csv 

recipes = pd.read_csv("regional_recipes - Sheet1.csv") 

# Clean column names
recipes.columns = recipes.columns.str.strip().str.lower()

# Rename to consistent names
recipes.rename(columns={
    "name": "dish_name",
    "ingredients": "ingredients",
    "instructions": "steps"
}, inplace=True)


# load embedding model 
embed_model = "models/text-embedding-004" 

# configue genai 
genai.configure(api_key = "AIzaSyB8bzKZknSsEZlSroTGj_6PA5EcN6HeuJ4")

gemini = genai.GenerativeModel("models/gemini-flash-lite-latest") 

# ingredient normalizer 

MASTER_INGREDIENTS = [
    "onion", "shallots", "tomato", "egg", "ginger", "garlic",
    "green chilli", "oil", "turmeric powder", "cumin", "salt","chicken" , "mutton" ,
    "fish" , "prawns" , "squid" , "curd" , "cooked rice" , "curry" ,  "milk" , "coriander" 
]


def normalize_ingredients_llm(user_input):
    prompt = f"""
    You are an ingredient normalizer.

    Allowed ingredients (only choose from this list):
    {MASTER_INGREDIENTS}

    Rules:
    - For each user ingredient, choose the closest allowed ingredient.
    - If nothing matches, return "unknown".
    - DO NOT add new items.
    - DO NOT hallucinate.
    - Return ONLY a Python list. Nothing else.

    User input: "{user_input}"
    """

    response = gemini.generate_content(prompt)
    return response.text

    
def get_embedding(text) : 
    embed = genai.embed_content(model = embed_model , content = text )
    return embed["embedding"] 
    

#create new column in recipes 

recipes["embedding"] = recipes["ingredients"].apply(get_embedding)


#cosine similarity 

def cosine_similarity(a, b) : 
    a = np.array(a) 
    b = np.array(b) 
    return np.dot(a,b) / (np.linalg.norm(a) * np.linalg.norm(b)) 



def rag_search(ingredient_list)  : 
    query = " ,".join(ingredient_list) 
    user_emb = get_embedding(query) 
    
    best_score = -1
    best_row = None 
    
    for _,row in recipes.iterrows() : 
        score = cosine_similarity(user_emb , row["embedding"]) 
        if score > best_score : 
            best_score = score 
            best_row = row 
            
    
    return best_score , best_row 


def tamil_fallback(ingredient_list):
    prompt = f"""
    Create ONE Tamil-style recipe.

    STRICT RULES:
    - Use ONLY these ingredients: {ingredient_list}
    - NO extra ingredients.
    - Language: English (Tamil cooking style)
    - Format must be exactly:

    Dish Name:
    Ingredients:
    Steps:

    - Do NOT include anything outside this format.
    - Do NOT add cultural notes.
    - Do NOT write explanations.
    """

    response = gemini.generate_content(prompt)
    return response.text.strip()

def refine_instructions(ingredients, steps):
    prompt = f"""
    Rewrite the following South Indian recipe instructions clearly.

    RULES:
    - DO NOT add new ingredients.
    - DO NOT change the ingredient list.
    - Use ONLY the ingredients from this list: {ingredients}
    - Just rewrite the steps in a cleaner, beginner-friendly way.
    - Keep it short and simple.

    Original steps:
    {steps}

    Output:
    - Improved Cooking Instructions:
    """

    result = gemini.generate_content(prompt)
    return result.text.strip()



def recommend_dish(user_input, cuisine="regional"):
    # 1. Normalize ingredients using LLM
    clean_output = normalize_ingredients_llm(user_input)

    try:
        ingredients = eval(clean_output)  # Convert string to Python list
    except:
        return "Error: Ingredient normalizer returned invalid output."

    print("Normalized:", ingredients)

    # ----------------------------------------------------
    # (A) GLOBAL CUISINE → Always use LLM
    # ----------------------------------------------------
    if cuisine.lower() == "global":
        prompt = f"""
        Suggest ONE global-style recipe using ONLY these ingredients:
        {ingredients}

        Rules:
        - STRICT: Do NOT add extra ingredients.
        - STRICT: Do NOT hallucinate.
        - Must be a valid recipe.
        - Steps must be short and beginner-friendly.
        """
        return gemini.generate_content(prompt).text

    # ----------------------------------------------------
    # (B) REGIONAL CUISINE → Use RAG
    # ----------------------------------------------------

    # Extract core ingredient (first item)
    core = ingredients[0].lower().strip()

    # Run RAG search
    score, row = rag_search(ingredients)

    # If no row found → fallback
    if row is None:
        return tamil_fallback(ingredients)

    # Convert recipe ingredients to list
    rag_ing = [i.strip().lower() for i in row["ingredients"].split(",")]

    # ----------------------------------------------------
    # (1) CORE INGREDIENT CHECK
    # ----------------------------------------------------
    if core not in rag_ing:
        return tamil_fallback(ingredients)

    # ----------------------------------------------------
    # (2) COVERAGE CHECK (must match at least 50%)
    # ----------------------------------------------------
    match_count = sum(ing in rag_ing for ing in ingredients)
    coverage = match_count / len(ingredients)

    if coverage < 0.5:
        return tamil_fallback(ingredients)

    # ----------------------------------------------------
    # (3) SIMILARITY CHECK
    # ----------------------------------------------------
    if score < 0.55:
        return tamil_fallback(ingredients)

    # ----------------------------------------------------
    # (4) PASS → Refine Instructions
    # ----------------------------------------------------
    better_steps = refine_instructions(row["ingredients"], row["steps"])

    return f"""
    Dish: {row['dish_name']}
    Ingredients: {row['ingredients']}
    
    {better_steps}
    """
    
# ------------------------------
# USER INPUT SECTION
# ------------------------------

print("🍽️  Welcome to the Recipe Recommender Prototype!")
print("----------------------------------------------------")

# Ask for ingredients
user_input = input("Enter your ingredients (comma-separated):\n> ")

# Ask for cuisine type
print("\nChoose cuisine type:")
print("1. regional (Tamil-style, uses RAG)")
print("2. global (LLM-only)")

cuisine_choice = input("Enter 1 or 2:\n> ")

if cuisine_choice == "1":
    cuisine = "regional"
elif cuisine_choice == "2":
    cuisine = "global"
else:
    print("Invalid choice. Defaulting to regional…")
    cuisine = "regional"

print("\n🔍 Generating your recipe…\n")

# Call the recommender
output = recommend_dish(user_input, cuisine)

print("----------------------------------------------------")
print(output)
print("----------------------------------------------------")