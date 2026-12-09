
customers = [
    {"name": "Rahul", "days_overdue": 0},
    {"name": "Arjun", "days_overdue": 15},
    {"name": "Priya", "days_overdue": 45},
    {"name": "Ananya", "days_overdue": 5},
]

for customer in customers:

    print("\nCustomer:", customer["name"])

    if customer["days_overdue"] == 0:
        print("Status: Payment up to date")

    elif customer["days_overdue"] <= 30:
        print("Status: Early reminder may be appropriate")

    else:
        print("Status: Further review may be needed")
