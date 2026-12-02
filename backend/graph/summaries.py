"""Descriptive community statistics from the current projection and training facts."""
import re
from collections import Counter
from datetime import date


def summarize_communities(kg, graph, communities):
    scope_genres = Counter(g for mid in graph for g in set(kg['movies'][str(mid)]['genres']))
    membership = {mid: i for i, community in enumerate(communities) for mid in community['movies']}
    counts, high, totals = Counter(), Counter(), Counter()
    users = [set() for _ in communities]
    rated_movies = [set() for _ in communities]
    # One pass over training ratings per algorithm, rather than one pass per community.
    for user, movie, rating, _ in kg['ratings']:
        index = membership.get(int(movie))
        if index is not None:
            counts[index] += 1
            high[index] += rating >= 4
            totals[index] += rating
            users[index].add(int(user))
            rated_movies[index].add(int(movie))
    current_year = date.today().year
    for index, community in enumerate(communities):
        movies = [kg['movies'][str(mid)] for mid in community['movies']]
        size = len(movies)
        genres = Counter(g for movie in movies for g in set(movie['genres']))
        genre_rows = [{'genre': genre, 'movie_count': count, 'share': count / size,
                       'scope_share': scope_genres[genre] / len(graph),
                       'share_difference': count / size - scope_genres[genre] / len(graph)}
                      for genre, count in sorted(genres.items(), key=lambda row: (-row[1], row[0]))]
        years = []
        for movie in movies:
            match = re.search(r'\((\d{4})\)\s*$', movie['title'])
            if match and 1888 <= int(match[1]) <= current_year:
                years.append(int(match[1]))
        decades = Counter(year // 10 * 10 for year in years)
        decade_rows = [{'decade': decade, 'movie_count': count, 'share': count / len(years)}
                       for decade, count in sorted(decades.items(), key=lambda row: (-row[1], row[0]))]
        rating_count = counts[index]
        ratings = {'rating_count': rating_count, 'unique_user_count': len(users[index]),
                   'rated_movie_count': len(rated_movies[index]),
                   'mean_rating': totals[index] / rating_count if rating_count else None,
                   'high_rating_count': high[index],
                   'high_rating_share': high[index] / rating_count if rating_count else None,
                   'mean_ratings_per_movie': rating_count / size if size else 0}
        community['statistics'] = {
            'genres': genre_rows,
            'years': {'known_count': len(years), 'unknown_count': size - len(years),
                      'earliest': min(years) if years else None, 'latest': max(years) if years else None,
                      'decades': decade_rows},
            'ratings': ratings}
        text = [f'本社区共 {size} 部电影。']
        if genre_rows:
            text.append('主要类型为' + '、'.join(f"{r['genre']}（{r['share']:.1%}）" for r in genre_rows[:3]) + '。')
            distinctive = max(genre_rows, key=lambda row: (row['share_difference'], row['genre']))
            if round(distinctive['share_difference'] * 100, 1) > 0:
                text.append(f"{distinctive['genre']} 占比比本次整体分析范围高 {distinctive['share_difference'] * 100:.1f} 个百分点。")
        if decade_rows:
            text.append(f"在可识别年份的 {len(years)} 部电影中，{decade_rows[0]['decade']} 年代占比最高（{decade_rows[0]['share']:.1%}）。")
        if rating_count:
            text.append(f"训练期共 {rating_count} 条评分，来自 {len(users[index])} 名用户；平均评分 {ratings['mean_rating']:.2f}/5，高分（≥4）占 {ratings['high_rating_share']:.1%}。")
        else:
            text.append('暂无训练期评分。')
        community['summary'] = ''.join(text)
    return {'version': 'community-summary-v1', 'rating_split': 'train', 'high_rating_threshold': 4,
            'scope_movie_count': len(graph),
            'genre_share_denominator': '社区电影数；电影类型可多选，各类型占比之和可能超过100%',
            'genre_baseline': '本次图投影的全部电影，包含孤立节点',
            'year_share_denominator': '社区中可识别有效年份的电影数；异常或缺失年份直接跳过',
            'valid_year_range': [1888, current_year],
            'rating_mean_method': '按训练期评分记录加权，不是先求每部电影均分再平均',
            'interpretation': '类型与年代为分组后的描述统计，不是分组原因；评分仅反映样本评价，不代表客观质量。'}
