#!/usr/bin/env python3
import requests
import json

BASE_URL = "https://api-gateway.inpi.fr/services/apidiffusion"

ACCESS_TOKEN = "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9.eyJ1c2VyX25hbWUiOiJheW91Yi5yZXphbGFAb3V0bG9vay5jb20iLCJzY29wZSI6WyJvcGVuaWQiXSwiZXhwIjoxNzY1MTQ2ODI3LCJpYXQiOjE3NjUxNDY1MjcsImF1dGhvcml0aWVzIjpbIlJPTEVfQVBJX01PREVMRVMiLCJST0xFX0FQSV9NQVJRVUVTIiwiUk9MRV9BUElfQlJFVkVUUyIsIlJPTEVfVVNFUiJdLCJqdGkiOiJYU0E0VlRfLVBVVGYzU0JRZEJzQjhCYVBoazgiLCJjbGllbnRfaWQiOiJ3ZWJfYXBwIn0.LmUq-k4A-RZLj_ydZ_aobLpuc1EAylRl5om7cP34Tn2xQOtpAcgrz7gH8f_z0UPXD4In-FcLyJKXo-G1YZ_fk_RgV1Hrb8GdEEVWY3wE40qmJmO5oENztcQgNbNaSPEKdpt3Uh_mR9t0zyiXFTWbHf11nRIvE-MFJBMoAQ4s_LVszfZ8OVEkrfl5JeV8NjKe6DRifdCI3uUkOZdN3zp1DagVxmFKb3gQNPWaeSDtINwdOZ-TR-wNtuiL1yNOYm9l7KUXyyYTF8qXvukhpaJ_A3k6-pmsTN-1Gpgcq3zSENtOCwoPHNu6lgjK7gX4VHPs6UFO25WWJL1ObMt07AC43A"

payload = {
    "collections": ["FR", "EU", "WO"],
    "fields": [
        "ApplicationNumber",
        "ApplicationDate",
        "ExpiryDate",
        "MarkCurrentStatusCode",
        "MarkFeature",
        "Mark",
        "NGram_Mark",
        "Mark_Compact",
        "ClassNumber",
        "DEPOSANT",
        "PublicationDate",
        "HistoStatut",
        "BopiPublication",
        "ukey",
        "INSERT",
        "v"
    ],
    "position": 0,
    "query": "[Mark=*]",
    "size": 200,
    "sortList": ["APPLICATION_DATE DESC"],
    "withCTMRevendication": False,
    "withFacets": False,
}

XSRF_TOKEN = "849d0d4e-67f7-448d-9013-99917f317d59"

response = requests.post(
    f"{BASE_URL}/api/marques/search",
    json=payload,
    headers={
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {ACCESS_TOKEN}",
        "X-XSRF-TOKEN": XSRF_TOKEN,
    },
    cookies={"XSRF-TOKEN": XSRF_TOKEN},
)

print(f"Status: {response.status_code}")
print(f"Headers: {dict(response.headers)}")

response_data = response.json()
if "metadata" in response_data and "size" in response_data["metadata"]:
    print(f"Response size: {response_data['metadata']['size']}")

print(json.dumps(response_data, indent=2, ensure_ascii=False))
