def greet_customer(name):
    print("Hello,", name)
    print("Welcome to CAUSAL-BANK!")


greet_customer("Rahul")
greet_customer("Priya")
greet_customer("Arjun")


def calculate_total(balance1, balance2):
    total = balance1 + balance2
    return total


result = calculate_total(50000, 30000)

print("Combined balance:", result)


def calculate_average(days):
    total = sum(days)
    average = total / len(days)
    return average


customer_days = [5, 10, 15, 20, 0]

result = calculate_average(customer_days)

print("Average days overdue:", result)
