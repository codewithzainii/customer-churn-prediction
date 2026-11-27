# ============================================================
#  STEP 3 — Console Client (Frontend)
#  Sends customer data to Flask API → Shows prediction result
# ============================================================

import requests
import os

# ── FLASK SERVER URL ──────────────────────────────────────────
API_URL = "http://127.0.0.1:5000/predict"

# ── HELPER FUNCTIONS ──────────────────────────────────────────
def clear():
    os.system("cls" if os.name == "nt" else "clear")

def print_banner():
    print("=" * 55)
    print("      CUSTOMER CHURN PREDICTION SYSTEM")
    print("        Console Client  |  Flask API")
    print("=" * 55)

def get_int(prompt, min_val, max_val):
    while True:
        try:
            val = int(input(f"  {prompt}: "))
            if min_val <= val <= max_val:
                return val
            print(f"    ⚠  Please enter a number between {min_val} and {max_val}")
        except ValueError:
            print("    ⚠  Please enter a valid number")

def get_choice(prompt, options):
    print(f"  {prompt}:")
    for i, opt in enumerate(options, 1):
        print(f"    [{i}] {opt}")
    while True:
        try:
            choice = int(input("  Enter number: "))
            if 1 <= choice <= len(options):
                return options[choice - 1]
            print(f"    ⚠  Enter a number between 1 and {len(options)}")
        except ValueError:
            print("    ⚠  Please enter a valid number")

# ── MAIN PREDICTION FLOW ──────────────────────────────────────
def run():
    while True:
        clear()
        print_banner()
        print("\n  Enter Customer Details:\n")

        # Collect all inputs
        age               = get_int("Age (18-65)", 18, 65)
        gender            = get_choice("Gender", ["Male", "Female"])
        tenure            = get_int("Tenure in months (1-60)", 1, 60)
        usage_freq        = get_int("Usage Frequency (1-30)", 1, 30)
        support_calls     = get_int("Support Calls (0-10)", 0, 10)
        payment_delay     = get_int("Payment Delay in days (0-30)", 0, 30)
        subscription_type = get_choice("Subscription Type", ["Basic", "Standard", "Premium"])
        contract_length   = get_choice("Contract Length", ["Monthly", "Quarterly", "Annual"])
        total_spend       = get_int("Total Spend in $ (0-2000)", 0, 2000)
        last_interaction  = get_int("Last Interaction in days (1-30)", 1, 30)

        # Build payload
        payload = {
            "Age"              : age,
            "Gender"           : gender,
            "Tenure"           : tenure,
            "Usage Frequency"  : usage_freq,
            "Support Calls"    : support_calls,
            "Payment Delay"    : payment_delay,
            "Subscription Type": subscription_type,
            "Contract Length"  : contract_length,
            "Total Spend"      : total_spend,
            "Last Interaction" : last_interaction
        }

        # Send to Flask API
        print("\n  Sending to Flask API...")
        try:
            response = requests.post(API_URL, json=payload, timeout=5)
            data = response.json()

            if response.status_code == 200:
                print("\n" + "=" * 55)
                print("                  PREDICTION RESULT")
                print("=" * 55)
                print(f"\n  Result      :  {data['result']}")
                print(f"  Churn Risk  :  {data['churn_probability']}")
                print(f"  Safe chance :  {data['safe_probability']}")
                print("\n" + "=" * 55)
            else:
                print(f"\n  ❌ API Error: {data.get('error', 'Unknown error')}")

        except requests.exceptions.ConnectionError:
            print("\n  ❌ Cannot connect to Flask server!")
            print("     Make sure app2.py is running in another terminal.")

        except Exception as e:
            print(f"\n  ❌ Error: {str(e)}")

        # Ask to predict again
        print()
        again = input("  Predict another customer? (y/n): ").strip().lower()
        if again != "y":
            print("\n  Goodbye! 👋\n")
            break

# ── ENTRY POINT ───────────────────────────────────────────────
if __name__ == "__main__":
    run()