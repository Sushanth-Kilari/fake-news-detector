import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

url_fake = "https://raw.githubusercontent.com/KaiDMML/FakeNewsNet/master/dataset/politifact_fake.csv"
url_real = "https://raw.githubusercontent.com/KaiDMML/FakeNewsNet/master/dataset/politifact_real.csv"

fake = pd.read_csv(url_fake)
real = pd.read_csv(url_real)

fake['label'] = 0
real['label'] = 1

df = pd.concat([fake, real], ignore_index=True)
df = df[['title', 'label']].dropna()

print(f"Dataset loaded! Total headlines: {df.shape[0]}")
print(f"Fake News: {len(df[df['label'] == 0])}")
print(f"Real News: {len(df[df['label'] == 1])}")

X = df['title']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

predictions = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, predictions)

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
print(classification_report(y_test, predictions, target_names=['Fake', 'Real']))

def predict_news(headline):
    headline_tfidf = vectorizer.transform([headline])
    prediction = model.predict(headline_tfidf)
    probability = model.predict_proba(headline_tfidf)
    print(f"\nHeadline: '{headline}'")
    if prediction[0] == 0:
        print(f"Result  : 🔴 FAKE NEWS! (Confidence: {probability[0][0]*100:.1f}%)")
    else:
        print(f"Result  : 🟢 REAL NEWS! (Confidence: {probability[0][1]*100:.1f}%)")

predict_news("NASA discovers water on Mars surface")
predict_news("Aliens secretly control the government says insider")
predict_news("India wins cricket world cup final against Australia")
predict_news("Scientists discover cure for cancer using banana peels")

print("\nFAKE NEWS DETECTOR - Test Your Own Headlines!")
print("Type 'quit' to exit\n")

while True:
    headline = input("Enter a news headline: ")
    if headline.lower() == 'quit':
        print("Goodbye!")
        break
    predict_news(headline)
