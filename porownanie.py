import time
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

from naive_bayes import NaiveBayes

def main():
    #kategorie = ["sci.space", "rec.sport.baseball", "sci.med", "comp.graphics"]

    print("Pobieranie zbioru danych 20 Newsgroups...")
    train = fetch_20newsgroups(subset="train")
    test = fetch_20newsgroups(subset="test")

    dane_treningowe = list(zip(train.data, train.target))

    moj_model = NaiveBayes()

    start = time.perf_counter()
    moj_model.trenuj(dane_treningowe)
    moj_czas_treningu = time.perf_counter() - start

    start = time.perf_counter()
    moje_predykcje = [moj_model.predykcja(tekst) for tekst in test.data]
    moj_czas_predykcji = time.perf_counter() - start

    moja_dokladnosc = accuracy_score(test.target, moje_predykcje)



    wektoryzator = CountVectorizer()
    sk_model = MultinomialNB()

    start = time.perf_counter()
    X_train = wektoryzator.fit_transform(train.data)
    sk_model.fit(X_train, train.target)
    sk_czas_treningu = time.perf_counter() - start

    start = time.perf_counter()
    X_test = wektoryzator.transform(test.data)
    sk_predykcje = sk_model.predict(X_test)
    sk_czas_predykcji = time.perf_counter() - start

    sk_dokladnosc = accuracy_score(test.target, sk_predykcje)

    print("\n=== PORÓWNANIE MODELI (20 Newsgroups) ===")
    print(f"Liczba dokumentów: trening={len(train.data)}, test={len(test.data)}\n")
    print(f"{'Model':<18} | {'Dokładność':<12} | {'Trening':<10} | {'Predykcja':<10}")
    print("-" * 60)
    print(
        f"{'Mój NaiveBayes':<18} | {moja_dokladnosc*100:>10.2f}% | "
        f"{moj_czas_treningu:>8.3f}s | {moj_czas_predykcji:>8.3f}s"
    )
    print(
        f"{'scikit-learn':<18} | {sk_dokladnosc*100:>10.2f}% | "
        f"{sk_czas_treningu:>8.3f}s | {sk_czas_predykcji:>8.3f}s"
    )

if __name__ == "__main__":
    main()