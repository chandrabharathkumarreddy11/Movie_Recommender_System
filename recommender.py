import numpy as np
import pandas as pd

##
movies=pd.read_csv(r"C:\Users\mcbkr\Downloads\tmdb_5000_movies.csv\tmdb_5000_movies.csv")
credits=pd.read_csv(r"C:\Users\mcbkr\Downloads\tmdb_5000_credits.csv\tmdb_5000_credits.csv")

## Merge the two DataFrames on the 'title' column
movies=movies.merge(credits,on='title')
movies=movies[['movie_id','title','overview','genres','keywords','cast','crew']]
movies.isnull().sum()  ## checking null values
movies.dropna(inplace=True) ## droping null values
movies.duplicated().sum() ## checking for duplicates

## genre column in sahi format
movies.iloc[0].genres   ## format is in list of dictionaries we need to convert it into list of genres only
## we can create a helper function to convert the list of dictionaries into list of genres only , every time one dictionary is there we will extract the genere
## first we will import ast module to convert the string into list of dictionaries and then we will extract the genres from the list of dictionaries and return the list of genres only
import ast  ## to convert the string into list of dictionaries

def convert(obj):
    L=[]
    for i in ast.literal_eval(obj):
        L.append(i['name'])
    return L

movies['genres']=movies['genres'].apply(convert)  ## we can apply the convert function to the genres column to convert the string into list of genres only
movies['keywords']=movies['keywords'].apply(convert)

def convert3(obj):
    L=[]
    counter=0
    for i in ast.literal_eval(obj):
        if counter!=3:
            L.append(i['name'])
            counter+=1
        else:
            break
    return L

## same for the cast column here we need to extract only top 3 actors  
movies['cast'][0]  ## format is in list of dictionaries we need to convert it into list of cast only
movies['cast']=movies['cast'].apply(convert3)
def fetch_director(obj):
    L=[]
    for i in ast.literal_eval(obj):
        if i['job']=='Director':
            L.append(i['name'])
            break
    return L
movies['crew']=movies['crew'].apply(fetch_director)
movies['overview']=movies['overview'].apply(lambda x:x.split())  ## we can split the overview into list of words and we can use it for feature extraction as well


## for genres , keywords,cast,crew now we can apply transformation [ mean remove space ]
## 'sam worthington'  ---> 'samworthington'  ## we can do this for all the columns so that we can get better results while recommending movies 

movies['genres']=movies['genres'].apply(lambda x:[i.replace(" ","") for i in x])
movies['keywords']=movies['keywords'].apply(lambda x:[i.replace(" ","") for i in x])
movies['cast']=movies['cast'].apply(lambda x:[i.replace(" ","") for i in x])
movies['crew']=movies['crew'].apply(lambda x:[i.replace(" ","") for i in x])

movies['tags']=movies['overview']+movies['genres']+movies['keywords']+movies['cast']+movies['crew']

new_df=movies[['movie_id','title','tags']]
new_df['tags']=new_df['tags'].apply(lambda x:" ".join(x))  ## we can join the list of words into a single string and then we can use it for feature extraction as well 
new_df['tags']=new_df['tags'].apply(lambda x:x.lower())  ## we can convert all the words into lower case so that we can get better results while recommending movies 

from nltk.stem.porter import PorterStemmer
ps=PorterStemmer()
def stem(text):
    y=[]
    for i in text.split():
        y.append(ps.stem(i))
    return " ".join(y)

new_df['tags']=new_df['tags'].apply(stem)

from sklearn.feature_extraction.text import CountVectorizer
cv=CountVectorizer(max_features=5000,stop_words='english')  ## we can use count vectorizer to convert the text data into numerical data and we can use it for feature extraction as well
vectors=cv.fit_transform(new_df['tags']).toarray() ## we can fit and transform the tags column and then we can convert it into array as well

from sklearn.metrics.pairwise import cosine_similarity
similarity=cosine_similarity(vectors)
# def recommend(movie):
#     movie_index=new_df[new_df['title']==movie].index[0]
#     distances=similarity[movie_index]
#     movies_list=sorted(list(enumerate(distances)),reverse=True,key=lambda x:x[1])[1:6]
#     for i in movies_list:
#         print(new_df.iloc[i[0]].title)

# recommend('Avatar')
def recommend(movie):
    movie_index = new_df[new_df['title'] == movie].index[0]
    distances = similarity[movie_index]

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommendations = []
    for i in movies_list:
        recommendations.append(new_df.iloc[i[0]].title)

    return recommendations  
if __name__ == "__main__":
    print(recommend("Avatar"))

