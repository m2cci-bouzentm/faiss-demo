import requests
import json
from inpi_auth import get_auth

BASE_URL = "https://api-gateway.inpi.fr/services/apidiffusion"

headers, cookies = get_auth()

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

response = requests.post(
    f"{BASE_URL}/api/marques/search",
    json=payload,
    headers=headers,
    cookies=cookies,
    verify=False
)

print(f"Status: {response.status_code}")

response_data = response.json()
if "metadata" in response_data:
    print(f"Total: {response_data['metadata']['count']}")
    print(f"Returned: {response_data['metadata']['size']}")

print(json.dumps(response_data, indent=2, ensure_ascii=False))
