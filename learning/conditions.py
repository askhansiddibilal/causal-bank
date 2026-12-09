
customer_name = "Arjun"
days_overdue = 5

print("CUSTOMER:", customer_name)

if days_overdue > 0:
    print("Payment overdue!")
else:
    print("Payment up to date.")

print("Program finished.")

days_overdue = 15

if days_overdue == 0:
    print("Payment up to date.")

elif days_overdue <= 30:
    print("Early reminder may be appropriate.")

else:
    print("Further review may be needed.")
