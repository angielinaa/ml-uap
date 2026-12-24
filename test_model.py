from phishing import PhishingPredictor

p = PhishingPredictor("artifacts")
p.load_bert("username/phishing-distilbert")  # ganti dengan repo-mu

emails = [
    "Urgent! Your account is suspended. Verify your password at http://secure-login.example.com",
    "Hi team, the meeting moved to Thursday at 10. Please bring the draft report.",
    "You won $1,000,000! Send your bank details to claim the prize.",
    "Hi Mom, I will arrive home around 7 tonight.",
]
for model in p.models:
    print(model, p.predict(emails, model).round(3))