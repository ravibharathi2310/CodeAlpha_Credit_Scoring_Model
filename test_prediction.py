from src.predict import predict_customer


customer = {
    "Cbal": "0 <= Rs. < 2000",
    "Cdur": 12,
    "Chist": "all settled till now",
    "Cpur": "electronics",
    "Camt": 15000,
    "Sbal": "Rs. < 1000",
    "Edur": "1 to 4 years",
    "InRate": 2,
    "MSG": "single male",
    "Oparties": "no one",
    "Rdur": "1 to 2 years",
    "Prop": "real estate",
    "age": 30,
    "inPlans": "none",
    "Htype": "own",
    "NumCred": 1,
    "JobType": "employee with official position",
    "Ndepend": 1,
    "telephone": "yes",
    "foreign": "no"
}


label, prob = predict_customer(customer)

print("\nPrediction:", label)
print("Probability [BAD, GOOD]:", prob)