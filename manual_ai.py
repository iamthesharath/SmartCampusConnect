# =============================
# manual_ai.py
# College Assistant AI (Local LLaMA 3 + Manual + Scraped)
# =============================

from difflib import get_close_matches

# -----------------------------
# 1️⃣ Load manual building data
# -----------------------------
def load_building_data(filename):
    building_dict = {}
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            for line in f:
                if ':' in line:
                    key, value = line.split(':', 1)
                    building_dict[key.strip()] = value.strip()
    except FileNotFoundError:
        print(f"Warning: {filename} not found!")
    return building_dict

buildings = load_building_data('building.txt')

# -----------------------------
# 2️⃣ Load scraped data
# -----------------------------
def load_scraped_data(filename):
    data_dict = {}
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            for line in f:
                if ':' in line:
                    key, value = line.split(':', 1)
                    data_dict[key.strip()] = value.strip()
    except FileNotFoundError:
        print(f"Warning: {filename} not found!")
    return data_dict

scraped_data = load_scraped_data('scraped_data.txt')

# -----------------------------
# 3️⃣ Manual + fuzzy matching
# -----------------------------
def get_building_info(query):
    query_lower = query.lower()

    # 1. Exact substring match
    for building, info in buildings.items():
        if building.lower() in query_lower:
            return info

    # 2. Fuzzy match on full query
    building_names = list(buildings.keys())
    match = get_close_matches(query_lower, [b.lower() for b in building_names], n=1, cutoff=0.5)
    if match:
        for key in buildings.keys():
            if key.lower() == match[0]:
                return buildings[key]

    # 3. Word-level fuzzy matching
    query_words = query_lower.split()
    for building, info in buildings.items():
        building_words = building.lower().split()
        for bw in building_words:
            if get_close_matches(bw, query_words, n=1, cutoff=0.8):
                return info

    return None

def get_scraped_info(query):
    query_lower = query.lower()
    # Exact substring match
    for key, info in scraped_data.items():
        if key.lower() in query_lower:
            return info
    # Fuzzy match
    match = get_close_matches(query_lower, [k.lower() for k in scraped_data.keys()], n=1, cutoff=0.5)
    if match:
        for key in scraped_data.keys():
            if key.lower() == match[0]:
                return scraped_data[key]
    return None

# -----------------------------
# 4️⃣ Local LLaMA 3 fallback
# -----------------------------
def llama3_fallback(query):
    """
    Replace this with your local LLaMA 3 call.
    Example:
        output = generate_with_llama3(query)
        return output
    """
    # ---- EXAMPLE PLACEHOLDER ----
    # You need to implement generate_with_llama3() according to your local setup
    try:
        from llama_local import generate_with_llama3
        return generate_with_llama3(query)
    except ImportError:
        return "Sorry, I couldn't access LLaMA 3 locally."
    except Exception as e:
        return f"Error in LLaMA 3: {str(e)}"

# -----------------------------
# 5️⃣ Chat loop
# -----------------------------
print("AI: Hello! Ask me about campus buildings or anything from our data. (type 'exit' to quit)")

while True:
    user_input = input("You: ").strip()
    if user_input.lower() in ['exit', 'quit']:
        print("AI: Bye!")
        break

    # 1. Manual building data
    answer = get_building_info(user_input)

    # 2. Scraped data
    if answer is None:
        answer = get_scraped_info(user_input)

    # 3. LLaMA fallback
    if answer is None:
        answer = llama3_fallback(user_input)

    print("AI:", answer)

