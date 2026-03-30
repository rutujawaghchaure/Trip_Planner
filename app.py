# from flask import Flask, render_template, request
# import pandas as pd
# import re
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.metrics.pairwise import cosine_similarity
# from dataset_helper import get_recommendations, load_and_clean, generate_budget_graph


# app = Flask(__name__)

# # --- DATA LOADING & CLEANING ---
# def load_and_clean():
#     df = pd.read_csv('final_travel_data_1000.csv')
#     df.columns = df.columns.str.strip()
#     df['Type'] = df['Type'].fillna('general').str.lower()
#     df['Best Visit Time'] = df['Best Visit Time'].fillna('year-round').str.lower()
#     df['State'] = df['State'].fillna('India').str.upper()
    
#     # Cost cleaning logic
#     def clean_cost(val):
#         nums = re.findall(r'\d+', str(val).replace(',', ''))
#         if len(nums) >= 2:
#             return (int(nums[0]) + int(nums[1])) / 2
#         return int(nums[0]) if nums else 0

#     df['Budget_Num'] = df['Trip Cost'].apply(clean_cost)
#     return df

# df_master = load_and_clean()

# # --- RECOMMENDATION LOGIC ---
# def get_recommendations(month, state, budget, interests):
#     df = df_master.copy()
    
#     # Primary Filters (Month & Budget)
#     mask = (df['Best Visit Time'].str.contains(month.lower()) | (df['Best Visit Time'] == 'year-round')) & \
#            (df['Budget_Num'] <= float(budget))
    
#     # State Filter
#     if state != "All India":
#         mask = mask & (df['State'] == state)
        
#     filtered = df[mask].copy()
#     if filtered.empty: return []

#     # ML Logic (TF-IDF) for Interest Matching
#     tfidf = TfidfVectorizer(stop_words='english')
#     tfidf_matrix = tfidf.fit_transform(filtered['Type'].str.replace('/', ' '))
#     user_vec = tfidf.transform([interests.lower()])
    
#     filtered['Score'] = cosine_similarity(user_vec, tfidf_matrix).flatten()
#     # Top 12 results return karein
#     return filtered.sort_values(by='Score', ascending=False).head(12).to_dict('records')

# @app.route('/', methods=['GET', 'POST'])
# def index():
#     states = sorted(df_master['State'].unique())
#     months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
#     results = None

#     if request.method == 'POST':
#         month = request.form.get('month')
#         state = request.form.get('state')
#         budget = request.form.get('budget', 5000)
#         interests = request.form.get('interests', 'nature')
        
#         results = get_recommendations(month, state, budget, interests)

#     return render_template('index.html', states=states, months=months, results=results)

# # from dataset_helper import get_recommendations, load_and_clean, generate_budget_graph

# @app.route('/', methods=['GET', 'POST'])
# def index():
#     # ... purana code ...
#     graph = None
#     if request.method == 'POST':
#         # ... inputs lene wala code ...
#         results_data = get_recommendations(month, state, budget, interests)
#         results_df = pd.DataFrame(results_data)
        
#         # Graph generate karein
#         graph = generate_budget_graph(results_df)
#         results = results_data # Dictionary format for template

#     return render_template('index.html', states=states, months=months, results=results, graph=graph)
# if __name__ == '__main__':
#     app.run(debug=True)

from flask import Flask, render_template, request
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
# dataset_helper se sirf graph generate karne wala function import kar rahe hain
from dataset_helper import generate_budget_graph

app = Flask(__name__)

# --- 1. DATA LOADING & CLEANING ---
def load_and_clean():
    df = pd.read_csv('final_travel_data_1000.csv')
    df.columns = df.columns.str.strip()
    df['Type'] = df['Type'].fillna('general').str.lower()
    df['Best Visit Time'] = df['Best Visit Time'].fillna('year-round').str.lower()
    df['State'] = df['State'].fillna('India').str.upper()
    
    # Cost cleaning logic
    def clean_cost(val):
        nums = re.findall(r'\d+', str(val).replace(',', ''))
        if len(nums) >= 2:
            return (int(nums[0]) + int(nums[1])) / 2
        return int(nums[0]) if nums else 0

    df['Budget_Num'] = df['Trip Cost'].apply(clean_cost)
    return df

# Data ko ek baar load kar lete hain
df_master = load_and_clean()

# --- 2. RECOMMENDATION LOGIC ---
def get_recommendations(month, state, budget, interests):
    df = df_master.copy()
    
    # Filters
    mask = (df['Best Visit Time'].str.contains(month.lower()) | (df['Best Visit Time'] == 'year-round')) & \
           (df['Budget_Num'] <= float(budget))
    
    if state != "All India":
        mask = mask & (df['State'] == state)
        
    filtered = df[mask].copy()
    if filtered.empty: 
        return pd.DataFrame() # Khali DataFrame return karein

    # ML Logic (TF-IDF)
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(filtered['Type'].str.replace('/', ' '))
    user_vec = tfidf.transform([interests.lower()])
    
    filtered['Score'] = cosine_similarity(user_vec, tfidf_matrix).flatten()
    return filtered.sort_values(by='Score', ascending=False).head(12)

# --- 3. MAIN ROUTE (SIRF EK BAAR) ---
@app.route('/', methods=['GET', 'POST'])
def index():
    states = sorted(df_master['State'].unique())
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    results = None
    graph = None

    if request.method == 'POST':
        # Form se data lena
        month = request.form.get('month')
        state = request.form.get('state')
        budget = request.form.get('budget', 5000)
        interests = request.form.get('interests', 'nature')
        
        # Recommendations get karna (DataFrame format mein)
        results_df = get_recommendations(month, state, budget, interests)
        
        if not results_df.empty:
            # 1. Dictionary format for HTML table/cards
            results = results_df.to_dict('records')
            
            # 2. Graph generate karna (dataset_helper se)
            try:
                graph = generate_budget_graph(results_df)
            except Exception as e:
                print(f"Graph Error: {e}")

    return render_template('index.html', states=states, months=months, results=results, graph=graph)

if __name__ == '__main__':
    app.run(debug=True)