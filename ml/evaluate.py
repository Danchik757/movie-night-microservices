import csv
from collections import defaultdict
from pathlib import Path

from ml.recommender import build_model, recommend


DATA_DIR = Path(__file__).resolve().parents[1] / "collector" / "data"


def split_by_user(ratings: list[dict], min_positive: int = 5) -> tuple[list[dict], list[dict], int]:
    by_user = defaultdict(list)
    for row in ratings:
        normalized = {
            "userId": int(row["userId"]),
            "movieId": int(row["movieId"]),
            "rating": float(row["rating"]),
            "timestamp": int(row["timestamp"]),
        }
        by_user[normalized["userId"]].append(normalized)

    training = []
    cases = []
    eligible_users = 0
    for user_id, user_ratings in by_user.items():
        positives = [row for row in user_ratings if row["rating"] >= 3.5]
        if len(positives) < min_positive:
            training.extend(user_ratings)
            continue

        eligible_users += 1
        target = max(positives, key=lambda row: (row["timestamp"], row["movieId"]))
        cutoff = target["timestamp"]
        user_training = [row for row in user_ratings if row["timestamp"] < cutoff]
        training.extend(user_training)

        context = sorted(
            (row for row in user_training if row["rating"] >= 3.5),
            key=lambda row: (row["timestamp"], row["movieId"]),
            reverse=True,
        )[:5]
        if not context:
            continue
        assert all(row["movieId"] != target["movieId"] for row in user_training)
        cases.append({"userId": user_id, "target": target["movieId"], "choices": context})

    return training, cases, eligible_users


def hit_rate_at_k(recommendations: list[list[int]], targets: list[int], k: int = 10) -> float:
    if not targets:
        return 0.0
    return sum(target in items[:k] for items, target in zip(recommendations, targets)) / len(targets)


def evaluate(movies: list[dict], ratings: list[dict]) -> dict:
    training, cases, eligible_users = split_by_user(ratings)
    model_ratings = [{key: row[key] for key in ("userId", "movieId", "rating")} for row in training]
    model = build_model(movies, model_ratings)

    recommendations = []
    targets = []
    for case in cases:
        items = recommend(model, case["choices"], limit=10)
        recommendations.append([item["movieId"] for item in items])
        targets.append(case["target"])

    hits = sum(target in items[:10] for items, target in zip(recommendations, targets))
    return {
        "eligible_users": eligible_users,
        "evaluated_users": len(cases),
        "training_ratings": len(training),
        "hits": hits,
        "hit_rate_at_10": hit_rate_at_k(recommendations, targets, k=10),
        "recommendation_coverage": sum(bool(items) for items in recommendations) / len(cases) if cases else 0.0,
    }


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def main() -> None:
    movies = read_csv(DATA_DIR / "movies.csv")
    ratings = read_csv(DATA_DIR / "ratings.csv")
    result = evaluate(movies, ratings)
    print("Оценка на MovieLens Small (локально, без загрузки данных из сети)")
    print(f"Пользователи минимум с пятью оценками >= 3.5: {result['eligible_users']}")
    print(f"Оцениваемые пользователи с историей для запроса: {result['evaluated_users']}")
    print("Разделение: последняя положительная оценка по timestamp; при равенстве выбирается больший movieId.")
    print("В обучение попадают только оценки пользователя до timestamp отложенного фильма; запрос использует до пяти последних положительных оценок.")
    print(f"Обучающих оценок: {result['training_ratings']}")
    print(f"Hit rate@10: {result['hit_rate_at_10']:.4f} ({result['hits']}/{result['evaluated_users']})")
    print(f"Доля запросов хотя бы с одной рекомендацией: {result['recommendation_coverage']:.4f}")
    print("Команда запуска: python3 -m ml.evaluate")


if __name__ == "__main__":
    main()
