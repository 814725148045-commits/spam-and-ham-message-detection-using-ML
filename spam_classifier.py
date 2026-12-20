from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


X = ["win your new phone","how are you ?", "call this number for unlimited money","winner","claim your reward",
"free entry for ipl","urgent please help","please donate", "please send otp","call this numberimmediately","reply back to join","Hows your day going",
"heading home soon", "can you come with me","call him " ," i will call you later","lol","buddy see you tomorrow","I reached the station where are you",
"congratulation you just win a lottery kindly click to get them","are you ok buddy","hi hello","bro is it alright","To protect you account kindly click this link",
"Kindly fill this form ","only few seats were available register fast","to win money click this link",
"Buddy dont click any links from your mobile as well as pc"]

Y= ["spam","ham","spam","spam","spam","spam","spam","spam","spam","spam","spam","ham","ham","ham","ham","ham","ham","ham","ham","spam",
"ham","ham","ham","ham","spam","spam","spam","ham"]

X_train, X_test , Y_train, Y_test = train_test_split(X, Y,test_size=0.2 , random_state=42)
model = make_pipeline(CountVectorizer(),LogisticRegression())
model.fit(X_train,Y_train)
predictions = model.predict(X_test)
score = accuracy_score(Y_test, predictions)
print(f"Accuracy: {score * 100:.2f}%\n")

print(model.predict(["Hi when can i call you"]))
print(model.predict(["Congratulation you become father"]))
print(model.predict(["Congratulation you just won a reward"]))
print(model.predict(["How are you bro"]))
print(model.predict(["I reached the station"]))
print(model.predict(["are you ok"]))
print(model.predict(["Your otp for your bank account is 1324 , do not share"]))
print(model.predict(["Free lunch for every one"]))
print(model.predict(["Hello are u ok"]))
print(model.predict(["click this link"]))
print(model.predict(["click this registration form"]))
print(model.predict(["offer close now"]))
print(model.predict(["Enter the opt in this form"]))
print(model.predict(["hello bro whats up"]))
print(model.predict(["Offer closes now bro fast register "]))
print(model.predict(["I will call you right back"]))
print(model.predict(["click this link within feww hours"]))
print(model.predict(["hey when do you call me"]))












