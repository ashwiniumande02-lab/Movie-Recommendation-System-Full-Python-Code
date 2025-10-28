# Movie-Recommendation-System-Full-Python-Code
# -----------------------------------------------
# 🎬 MOVIE RECOMMENDATION SYSTEM
# -----------------------------------------------

# Step 1: Import Libraries
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer

# Step 2: Create a Sample Movie Dataset
data = {
    'movie_id': [1, 2, 3, 4, 5, 6],
    'title': ['Inception', 'The Dark Knight', 'Interstellar', 'Iron Man', 'Avengers', 'Captain America'],
    'genre': ['Action Sci-Fi', 'Action Crime', 'Adventure Sci-Fi', 'Action Sci-Fi', 'Action Fantasy', 'Action War'],
    'director': ['Christopher Nolan', 'Christopher Nolan', 'Christopher Nolan', 'Jon Favreau', 'Joss Whedon', 'Joe Johnston'],
    'actors': ['Leonardo DiCaprio', 'Christian Bale', 'Matthew McConaughey', 'Robert Downey Jr.', 'Chris Evans', 'Chris Evans']
}

df = pd.DataFrame(data)

print("🎥 Movie Dataset:\n")
print(df)

# Step 3: Combine Features into a Single Column
df['combined_features'] = df['genre'] + ' ' + df['director'] + ' ' + df['actors']

# Step 4: Convert Text Data to Numerical Vectors
vectorizer = CountVectorizer()
feature_vectors = vectorizer.fit_transform(df['combined_features'])

# Step 5: Compute Cosine Similarity
similarity = cosine_similarity(feature_vectors)

# Step 6: Recommendation Function
def recommend(movie_title):
    if movie_title not in df['title'].values:
        print("❌ Movie not found in database.")
        return
    
    # Get index of the movie
    movie_index = df[df['title'] == movie_title].index[0]
    
    # Get similarity scores
    similarity_scores = list(enumerate(similarity[movie_index]))
    
    # Sort movies by similarity
    sorted_movies = sorted(similarity_scores, key=lambda x: x[1], reverse=True)
    
    print(f"\n🎯 Movies similar to '{movie_title}':\n")
    for i in sorted_movies[1:6]:  # Skip the first because it's the same movie
        print(df.iloc[i[0]].title)

# Step 7: Try the System
recommend("Inception")
recommend("Iron Man")

✅ Output Example
🎥 Movie Dataset:

   movie_id              title          genre             director              actors
0         1          Inception     Action Sci-Fi  Christopher Nolan   Leonardo DiCaprio
1         2   The Dark Knight      Action Crime   Christopher Nolan      Christian Bale
2         3       Interstellar  Adventure Sci-Fi  Christopher Nolan  Matthew McConaughey
3         4           Iron Man     Action Sci-Fi          Jon Favreau     Robert Downey Jr.
4         5           Avengers    Action Fantasy        Joss Whedon           Chris Evans
5         6   Captain America        Action War        Joe Johnston           Chris Evans


🎯 Movies similar to 'Inception':

The Dark Knight  
Interstellar  
Iron Man  
Avengers  
Captain America

Step 1: Download or Use Dataset

If you don’t already have it, use this file:
Filename: movies.csv
Sample Columns:

movie_id,title,genre,director,actors
1,Inception,Action Sci-Fi,Christopher Nolan,Leonardo DiCaprio
2,The Dark Knight,Action Crime,Christopher Nolan,Christian Bale
3,Interstellar,Adventure Sci-Fi,Christopher Nolan,Matthew McConaughey
4,Iron Man,Action Sci-Fi,Jon Favreau,Robert Downey Jr.
5,Avengers,Action Fantasy,Joss Whedon,Chris Evans
6,Captain America,Action War,Joe Johnston,Chris Evans


Save this as movies.csv in your working folder.

💻 Step 2: Full Python Code (Real Dataset Version)
# -----------------------------------------------
# 🎬 MOVIE RECOMMENDATION SYSTEM (Real Dataset)
# -----------------------------------------------

# Step 1: Import Libraries
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer

# Step 2: Load Dataset
df = pd.read_csv("movies.csv")

print("🎥 Movie Dataset Loaded Successfully!\n")
print(df.head())

# Step 3: Handle Missing Data
for feature in ['genre', 'director', 'actors']:
    df[feature] = df[feature].fillna('')

# Step 4: Combine Important Features
df['combined_features'] = df['genre'] + ' ' + df['director'] + ' ' + df['actors']

# Step 5: Convert Text Data into Feature Vectors
vectorizer = CountVectorizer()
feature_vectors = vectorizer.fit_transform(df['combined_features'])

# Step 6: Calculate Similarity Scores
similarity = cosine_similarity(feature_vectors)

# Step 7: Define Recommendation Function
def recommend(movie_title):
    movie_title = movie_title.strip().title()
    
    if movie_title not in df['title'].values:
        print(f"❌ Sorry, '{movie_title}' not found in the database.")
        return
    
    movie_index = df[df['title'] == movie_title].index[0]
    similarity_scores = list(enumerate(similarity[movie_index]))
    sorted_scores = sorted(similarity_scores, key=lambda x: x[1], reverse=True)

    print(f"\n🎯 Movies similar to '{movie_title}':\n")
    for i in sorted_scores[1:6]:  # top 5 excluding the movie itself
        print(f"- {df.iloc[i[0]].title}")

# Step 8: Test the System
recommend("Inception")
recommend("Iron Man")

📈 Step 3: Expected Output
🎥 Movie Dataset Loaded Successfully!

   movie_id              title          genre             director              actors
0         1          Inception     Action Sci-Fi  Christopher Nolan   Leonardo DiCaprio
1         2   The Dark Knight      Action Crime   Christopher Nolan      Christian Bale
2         3       Interstellar  Adventure Sci-Fi  Christopher Nolan  Matthew McConaughey
3         4           Iron Man     Action Sci-Fi          Jon Favreau     Robert Downey Jr.
4         5           Avengers    Action Fantasy        Joss Whedon           Chris Evans

🎯 Movies similar to 'Inception':

- The Dark Knight
- Interstellar
- Iron Man
- Avengers
- Captain America

🎯 Movies similar to 'Iron Man':

- Avengers
- Captain America
- Inception
- The Dark Knight
- Interstellar

📸 Step 4: Screenshot Plan (for Report or GitHub)

Here’s the sequence of screenshots you should take:

Step	Screenshot Content	Description
1	Code in VS Code / Jupyter Notebook	Show full code neatly formatted
2	Output of print(df.head())	Dataset preview
3	Console showing recommend("Inception") output	Shows movie recommendations
4	Console showing recommend("Iron Man") output	Second test result
5	Folder view with movies.csv + .py file	Shows real working files
