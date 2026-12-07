import math
from collections import defaultdict


def empty_model(method: str) -> dict:
    return {
        "status": "created",
        "method": method,
        "movies": {},
        "neighbors": {},
        "popular": [],
        "ratings_count": 0,
    }


def build_model(movies: list[dict], ratings: list[dict], method: str = "item-neighbors") -> dict:
    if method != "item-neighbors":
        raise ValueError(f"Неизвестный метод модели: {method}")
    if not movies or not ratings:
        raise ValueError("Для обучения нужны фильмы и оценки")

    by_user = defaultdict(dict)
    counts = defaultdict(int)
    sums = defaultdict(float)
    for row in ratings:
        user, movie, rating = int(row["userId"]), int(row["movieId"]), float(row["rating"])
        by_user[user][movie] = rating
        counts[movie] += 1
        sums[movie] += rating

    pairs = defaultdict(lambda: [0.0, 0])
    for user_ratings in by_user.values():
        liked = sorted((movie, rating) for movie, rating in user_ratings.items() if rating >= 3.5)
        for i, (left, lr) in enumerate(liked):
            for right, rr in liked[i + 1:]:
                pair = pairs[(left, right)]
                pair[0] += (lr - 2.5) * (rr - 2.5)
                pair[1] += 1

    neighbors = defaultdict(list)
    for (left, right), (weight, shared) in pairs.items():
        if shared < 2:
            continue
        score = weight / math.sqrt(counts[left] * counts[right])
        neighbors[left].append((right, score))
        neighbors[right].append((left, score))

    return {
        "status": "trained",
        "method": method,
        "movies": {
            str(item["movieId"]): {
                "title": item["title"],
                "genres": [genre for genre in item["genres"].split("|") if genre and genre != "(no genres listed)"],
            }
            for item in movies
        },
        "neighbors": {
            str(movie_id): sorted(values, key=lambda item: (-item[1], item[0]))[:100]
            for movie_id, values in neighbors.items()
        },
        "popular": sorted(
            ((movie_id, sums[movie_id] / counts[movie_id], counts[movie_id]) for movie_id in counts if counts[movie_id] >= 5),
            key=lambda item: (-item[1] * math.log1p(item[2]), item[0]),
        )[:500],
        "ratings_count": len(ratings),
    }


def recommend(model: dict, choices: list[dict], limit: int = 10) -> list[dict]:
    selected = {str(item["movieId"]) for item in choices}
    scores = defaultdict(float)
    liked_genres = set()
    movies = model["movies"]

    for choice in choices:
        movie_id = str(choice["movieId"])
        if movie_id not in movies:
            raise KeyError(choice["movieId"])
        rating = float(choice["rating"])
        if rating < 3.5:
            continue
        liked_genres.update(movies[movie_id]["genres"])
        for neighbor_id, similarity in model["neighbors"].get(movie_id, []):
            scores[str(neighbor_id)] += similarity * (rating - 2.5)

    for movie_id, average, count in model["popular"]:
        item = movies.get(str(movie_id))
        if item:
            overlap = len(liked_genres.intersection(item["genres"]))
            scores[str(movie_id)] += 0.08 * overlap + 0.001 * average * math.log1p(count)

    result = []
    for movie_id in sorted(scores, key=lambda item: (-scores[item], int(item))):
        if movie_id not in selected and movie_id in movies:
            result.append({"movieId": int(movie_id), **movies[movie_id], "score": round(scores[movie_id], 3)})
        if len(result) >= limit:
            break
    return result
