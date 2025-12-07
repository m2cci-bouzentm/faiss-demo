import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

BASE_URL = "https://api-gateway.inpi.fr"
USERNAME = "ayoub.rezala@outlook.com"
PASSWORD = "Csforever11!"

def get_tokens():
    session = requests.Session()
    
    session.get(f"{BASE_URL}/services/uaa/api/authenticate", verify=False)
    xsrf = session.cookies.get("XSRF-TOKEN")
    
    resp = session.post(
        f"{BASE_URL}/auth/login",
        json={"username": USERNAME, "password": PASSWORD, "rememberMe": True},
        headers={"X-XSRF-TOKEN": xsrf, "Content-Type": "application/json"},
        cookies={"XSRF-TOKEN": xsrf},
        verify=False
    )
    
    data = resp.json()
    print(data)
    xsrf = session.cookies.get("XSRF-TOKEN", xsrf)
    
    return data["access_token"], xsrf

def get_auth():
    access_token, xsrf = get_tokens()
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {access_token}",
        "X-XSRF-TOKEN": xsrf,
    }
    cookies = {"XSRF-TOKEN": xsrf}
    return headers, cookies

