"""
Script de preuve : l'API repond bien en HTTP.
Prerequis : l'API doit deja tourner (uvicorn app:app --reload) dans un autre terminal.

Lancer avec :  python test_api.py
"""

import httpx
import time

BASE_URL = "http://127.0.0.1:8000"


def test_root():
    print("== GET / ==")
    r = httpx.get(f"{BASE_URL}/")
    print(r.status_code, r.json())
    assert r.status_code == 200
    print()


def test_predict_valid():
    print("== POST /predict — requete valide ==")
    examples = [
        "I am still waiting on my card?",
        "My card got declined at the store, what happened?",
        "How do I top up my card with a bank transfer?",
    ]
    for text in examples:
        r = httpx.post(f"{BASE_URL}/predict", json={"text": text})
        print(f"'{text}'")
        print(" ->", r.status_code, r.json())
        assert r.status_code == 200
    print()
    
    
def test_response_time():
    print("== Temps de réponse ==")
    examples = [
        "I am still waiting on my card?",
        "My card got declined at the store, what happened?",
        "How do I top up my card with a bank transfer?",
    ]
    for text in examples:
        start = time.time()
        r = httpx.post(f"{BASE_URL}/predict", json={"text": text})
        elapsed = time.time() - start
        print(f"'{text}' -> {elapsed:.3f}s")
        assert r.status_code == 200


def test_predict_invalid():
    print("== POST /predict — requete INVALIDE (champ manquant) ==")
    # 'text' est requis par le schema Pydantic : cette requete doit etre
    # rejetee en 422 AVANT d'atteindre le modele — cf. J4 slide 11.
    r = httpx.post(f"{BASE_URL}/predict", json={"champ_qui_n_existe_pas": "??"})
    print(r.status_code, r.json())
    assert r.status_code == 422, "La requete malformee devrait etre rejetee en 422"
    print("-> 422 confirme : le contrat Pydantic protege le modele.\n")


def test_predict_wrong_type():
    print("== POST /predict — mauvais type (text en nombre) ==")
    r = httpx.post(f"{BASE_URL}/predict", json={"text": 12345})
    print(r.status_code, r.json())
    assert r.status_code == 422
    print("-> 422 confirme.\n")


if __name__ == "__main__":
    test_root()
    test_predict_valid()
    test_response_time()
    test_predict_invalid()
    test_predict_wrong_type()
    print("Tous les tests sont passes.")
