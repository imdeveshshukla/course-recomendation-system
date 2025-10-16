#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd

# Load the dataset
df = pd.read_csv("coursera_courses.csv")

# Display first few rows


# In[8]:


import neattext.functions as nfx

# Clean course titles and skills
df['clean_title'] = df['course_title'].apply(nfx.remove_special_characters)
df['clean_title'] = df['clean_title'].apply(str.lower)

df['clean_skills'] = df['course_skills'].apply(lambda x: ', '.join(eval(x)) if isinstance(x, str) else "")


# In[9]:


from sklearn.feature_extraction.text import TfidfVectorizer

# Convert text to numerical vectors
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['clean_title'] + " " + df['clean_skills'])


# In[10]:


from sklearn.metrics.pairwise import cosine_similarity

# Compute similarity matrix
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)


# In[11]:


import re

def convert_to_days(time_str):
    """
    Convert various course time formats (e.g., "3 - 6 Months", "4 Weeks", "10 Days") into days.
    """
    if pd.isna(time_str):
        return None  # Handle missing values

    time_str = time_str.lower()

    # Extract numbers from the string
    numbers = list(map(int, re.findall(r'\d+', time_str)))

    if "day" in time_str:
        return numbers[0]  # Return as is (e.g., "10 Days" -> 10)

    elif "week" in time_str:
        return numbers[0] * 7  # Convert weeks to days (e.g., "4 Weeks" -> 4*7 = 28)

    elif "month" in time_str:
        if len(numbers) == 2:
            avg_months = sum(numbers) / 2  # Take the average for "3 - 6 Months"
        else:
            avg_months = numbers[0]
        return int(avg_months * 30)  # Convert months to days

    elif "year" in time_str:
        return numbers[0] * 365  # Convert years to days

    return None  # Default case

# Apply function to create a new column
df['course_days'] = df['course_time'].apply(convert_to_days)


# In[12]:


def recommend_courses_with_days(course_title, days, df, cosine_sim, top_n=50, day_tolerance=15):
    """
    Recommend courses similar to a given title and within a specified duration range.
    - `course_title`: Title keyword to search
    - `days`: Desired course duration in days
    - `day_tolerance`: Allowed deviation in days (default ±15 days)
    """
    # Find courses that match the title
    matches = df[df['course_title'].str.contains(course_title, case=False, na=False)]

    # If no match is found, return a message
    if matches.empty:
        return "No matching courses found. Please try a different keyword."

    # Use the first matched course index
    idx = matches.index[0]

    # Get similarity scores
    sim_scores = list(enumerate(cosine_sim[idx]))

    # Sort by similarity
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Get course indices
    course_indices = [i[0] for i in sim_scores]

    # Filter courses based on duration within tolerance range
    filtered_courses = df.iloc[course_indices]
    filtered_courses = filtered_courses[
        (filtered_courses['course_days'].notna()) & 
        (abs(filtered_courses['course_days'] - days) <= day_tolerance)
    ]

    # If no courses match duration criteria, return based on title only
    if filtered_courses.empty:
        return df.iloc[course_indices][['course_title', 'course_organization', 'course_time', 'course_url']].head(top_n)

    return filtered_courses[['course_title', 'course_organization', 'course_time', 'course_url']].head(top_n)

# Example Usage


# In[13]:


import re

def recommend_courses(course_title, df, cosine_sim, top_n=5):
    # Escape special characters in course_title
    course_title_escaped = re.escape(course_title)

    # Find courses that contain the entered title (case-insensitive)
    matches = df[df['course_title'].str.contains(course_title_escaped, case=False, na=False, regex=True)]

    # If no match is found, return a message
    if matches.empty:
        return "No matching courses found. Please try a different keyword."

    # Use the first matched course index
    idx = matches.index[0]

    # Get similarity scores
    sim_scores = list(enumerate(cosine_sim[idx]))

    # Sort courses based on similarity score
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_n+1]

    # Get course indices
    course_indices = [i[0] for i in sim_scores]

    # Return top N similar courses
    return df.iloc[course_indices][['course_title', 'course_organization', 'course_url']]

# Example Usage
# (recommend_courses("Software Engineering", df, cosine_sim))
# print("\n")
# (recommend_courses("(ISC)² Systems Security Certified Practitioner (SSCP)", df, cosine_sim))


# In[15]:


recommendation_for_ml = recommend_courses_with_days("Machine Learning",10,df,cosine_sim)


# In[16]:


recommendation_for_blockchain = recommend_courses_with_days("Blockchain",60,df,cosine_sim)


# In[17]:


recommendation_for_SoftEng = recommend_courses_with_days("Software Engineering", 30, df, cosine_sim)


# In[23]:


ground_truth = {
    "Machine Learning": [
        # AI Applications
        "AI Applications in Marketing and Finance",
        "AI Applications in People Management",
        "AI For Business",
        "AI For Everyone",
        "AI For Everyone （すべての人のためのAIリテラシー講座）",
        "AI Foundations for Everyone",
        "AI Fundamentals for Non-Data Scientists",
        "AI Product Management",
        "AI Strategy and Governance",

        # Advanced Machine Learning
        "Advanced Learning Algorithms",
        "Advanced Machine Learning on Google Cloud",

        # AI in Medicine
        "AI For Medicine",
        "AI for Medical Diagnosis",

        # Data Science & Analytics
        "Applied Data Science",
        "Applied Data Science with Python",
        "Advanced Data Science with IBM",
        "Business Analytics",
        "Analyze Datasets and Train ML Models using AutoML",

        # Machine Learning Basics
        "Machine Learning",
        "Introduction to Machine Learning",
        "Machine Learning with Python",
        "Machine Learning for All",

        # MLOps & Production ML
        "Machine Learning Engineering for Production (MLOps)",
        "MLOps | Machine Learning Operations",
        "Introduction to Machine Learning in Production",
        "Machine Learning Data Lifecycle in Production",
        "Machine Learning Modeling Pipelines in Production",

        # Mathematics for ML
        "Mathematics for Machine Learning",
        "Mathematics for Machine Learning and Data Science",
        "Mathematics for Machine Learning: Linear Algebra",
        "Linear Algebra for Machine Learning and Data Science",

        # ML in Finance & Trading
        "Machine Learning and Reinforcement Learning in Finance",
        "Machine Learning for Trading",
        "Machine Learning Foundations for Product Managers",
        "Machine Learning on Google Cloud",

        # Natural Language Processing (NLP)
        "Natural Language Processing",
        "Natural Language Processing in TensorFlow",
        "Natural Language Processing with Attention Models",
        "Natural Language Processing with Classification and Vector Spaces",
        "Natural Language Processing with Probabilistic Models",
        "Natural Language Processing with Sequence Models"
    ],

    "Blockchain": [
        # Introduction & Fundamentals
        "Blockchain",
        "Blockchain Revolution",
        "Blockchain Revolution in Financial Services",
        "Blockchain: Foundations and Use Cases",
        "Blockchain Basics",
        "Blockchain and Cryptocurrency Explained",
        "Introduction to Blockchain",
        "Bitcoin and Cryptocurrency Technologies",

        # Blockchain Development
        "Blockchain Applications",
        "Smart Contracts and Decentralized Applications (DApps)",
        "Developing Blockchain Applications",
        "Ethereum and Solidity: The Complete Developer's Guide",
        "Solidity Programming for Ethereum Smart Contracts",

        # Blockchain in Business & Finance
        "Blockchain for Business",
        "Blockchain and FinTech: Basics, Applications, and Limitations",
        "Decentralized Finance (DeFi) and the Future of Finance",

        # Cryptography & Security
        "Cryptography and Blockchain Security",
        "Advanced Cryptography for Blockchain Applications",
        "Blockchain Scalability and Security Challenges"
    ],

    "Software Engineering": [
        # Agile & Project Management
        "Agile Development",
        "Agile Leadership",
        "Agile Project Management",
        "Agile with Atlassian Jira",
        "Software Project Management",
        "Agile Project Management for Software Development",
        "Managing Software Teams",

        # Software Development & Engineering
        "Applied Software Engineering Fundamentals",
        "Software Engineering",
        "Introduction to Software Engineering",
        "Software Development Lifecycle (SDLC)",
        "Agile Software Development",
        "Software Design and Architecture",

        # Application Development
        "Android App Development",
        "Full-Stack Web Development",
        "Software Development with Python",
        "Software Development with Java",
        "Object-Oriented Software Development",

        # DevOps & Deployment
        "DevOps and Software Engineering",
        "Continuous Integration and Continuous Deployment (CI/CD)",
        "Software Testing and Quality Assurance",
        "Cloud-Native Software Development",

        # System Architecture & Infrastructure
        "Architecting with Google Compute Engine",
        "Architecting with Google Kubernetes Engine",
        "Advanced Embedded Linux Development"
    ]
}


# In[24]:


print(recommendation_for_ml)
print(recommendation_for_blockchain)
print(recommendation_for_SoftEng)


# In[25]:


import numpy as np


# In[26]:


def evaluate_recommendations(ground_truth, recommendations, k=5):
    precision_scores = []
    recall_scores = []

    for topic in ground_truth:
        actual_relevant = set(ground_truth[topic])
        recommended_courses = set(recommendations.get(topic, [])[:k])

        precision = len(actual_relevant & recommended_courses) / k
        recall = len(actual_relevant & recommended_courses) / len(actual_relevant) if actual_relevant else 0

        precision_scores.append(precision)
        recall_scores.append(recall)

    avg_precision = np.mean(precision_scores)
    avg_recall = np.mean(recall_scores)

    return avg_precision, avg_recall


# In[27]:


recommendations_dict = {
    "Machine Learning": recommendation_for_ml['course_title'].tolist(),
    "Blockchain": recommendation_for_blockchain['course_title'].tolist(),
    "Software Engineering": recommendation_for_SoftEng['course_title'].tolist()
}


# In[29]:


# Create binary labels for evaluation
all_courses = set(course for topic in ground_truth for course in ground_truth[topic])  # Unique courses

# Convert ground truth and recommendations into binary lists
y_true = []
y_pred = []

for topic, relevant_courses in ground_truth.items():
    rec_courses = recommendations_dict.get(topic, [])  # Model recommendations

    for course in all_courses:
        y_true.append(1 if course in relevant_courses else 0)
        y_pred.append(1 if course in rec_courses else 0)


# In[30]:


print(y_true)


# In[31]:


print(y_pred)


# In[32]:


from sklearn.metrics import confusion_matrix,classification_report


# In[33]:


print(classification_report(y_true,y_pred))


# In[34]:


cm = confusion_matrix(y_true,y_pred)
print(cm)


# In[35]:


cm = confusion_matrix(y_true,y_pred)
print(cm)


# In[36]:


import seaborn as sns
import matplotlib.pyplot as plt


# In[37]:


plt.figure(figsize=(3,3)) #RdPu,Blues,PuBuGn
sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=range(0,2),yticklabels=range(0,2))


plt.xlabel("Predicted_Labels")
plt.ylabel("Truth_Labels")
plt.title("confusion_matrix_for_recommendation_systems(course_recommendations)")

plt.show()


# In[ ]:




