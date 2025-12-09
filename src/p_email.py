import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report


data ={
    'email':[
        "Congratulations! You've won a $1,000 Walmart gift card. Click here to claim your prize.",
        "Dear friend, I am a prince from Nigeria and I need your help to transfer $10 million.",
        "Meeting at 10 AM tomorrow to discuss the project updates.",
        "Don't forget to submit your timesheet by the end of the day.",
        "Limited time offer! Get 50% off on all products. Shop now!",
        "Can we reschedule our lunch meeting to next week?",
        "Your account has been compromised. Please reset your password immediately.",
        "Looking forward to our vacation next month!",
        "Earn money from home with this simple trick. Click to learn more.",
        "Please find attached the report for last quarter's sales."
    ],
    'label':[
        'spam',
        'spam',
        'ham',
        'ham',
        'spam',
        'ham',
        'spam',
        'ham',
        'spam',
        'ham'
    ]
}

df = pd.DataFrame(data)
print("Dataset: ")
print(df)

X = df['email']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)


model = MultinomialNB()
model.fit(X_train_vec, y_train)
y_pred = model.predict(X_test_vec)
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, zero_division=1)

print(f"Accuracy: {accuracy:.2f}")
print("Classification Report:")
print(report)