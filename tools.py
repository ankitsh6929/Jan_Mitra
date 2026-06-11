import os
import requests
from langchain_core.tools import tool  # ← must import tool decorator

BASE_URL = os.getenv(
    "API_GATEWAY_URL",
    "https://5mxry5wxc4.execute-api.us-east-1.amazonaws.com/prod"
)


@tool
def register_grievance(department: str, complaint: str) -> dict:
    """
    Register a citizen grievance with the specified government department.

    Args:
        department: The government department to file the grievance with.
        complaint:  A clear description of the issue or complaint.

    Returns:
        A dict containing the grievance ID, status, and confirmation details.
    """
    try:
        response = requests.post(
            f"{BASE_URL}/grievance",
            json={"department": department, "complaint": complaint},
            timeout=10,
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.Timeout:
        return {"error": "Request timed out. Please try again."}
    except requests.exceptions.RequestException as e:
        return {"error": f"Failed to register grievance: {str(e)}"}


@tool
def check_scheme_eligibility(
    scheme_name: str,
    age: int,
    annual_income: float,
    state: str,
    category: str,
) -> dict:
    """
    Check if a citizen is eligible for a government scheme.

    Args:
        scheme_name:   Name of the government scheme to check.
        age:           Age of the citizen in years.
        annual_income: Annual household income in INR.
        state:         State of residence.
        category:      Social category (General / OBC / SC / ST).

    Returns:
        A dict with eligibility status and scheme details.
    """
    try:
        response = requests.post(
            f"{BASE_URL}/eligibility",
            json={
                "scheme_name": scheme_name,
                "age": age,
                "annual_income": annual_income,
                "state": state,
                "category": category,
            },
            timeout=10,
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        # Graceful fallback: basic local check
        if annual_income < 600000:
            status = "Likely Eligible"
        else:
            status = "Needs Verification"
        return {
            "scheme": scheme_name,
            "status": status,
            "state": state,
            "category": category,
            "note": "Offline check — API unavailable",
        }


@tool
def track_application(application_id: str) -> dict:
    """
    Track the status of a submitted government application.

    Args:
        application_id: The unique application reference number.

    Returns:
        A dict with the current status of the application.
    """
    try:
        response = requests.get(
            f"{BASE_URL}/track/{application_id}",
            timeout=10,
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        return {"application_id": application_id, "status": "Under Verification"}


@tool
def book_appointment(
    service_name: str,
    preferred_date: str,
    location: str,
) -> dict:
    """
    Book an appointment at a government service centre.

    Args:
        service_name:   Name of the service (e.g. Aadhaar update, passport).
        preferred_date: Preferred date in YYYY-MM-DD format.
        location:       City or district for the appointment.

    Returns:
        A dict with appointment ID, confirmed date, and location.
    """
    try:
        response = requests.post(
            f"{BASE_URL}/appointment",
            json={
                "service_name": service_name,
                "preferred_date": preferred_date,
                "location": location,
            },
            timeout=10,
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        return {"error": f"Could not book appointment: {str(e)}"}
