r"""复现迭代三设计方案 1.3 节的实测事实。

用法（工作目录为仓库根，建议先设 $env:PYTHONUTF8=1 以正确显示中文）：
    .\.venv\Scripts\python.exe scripts\profile_dataset_facts.py
    .\.venv\Scripts\python.exe scripts\profile_dataset_facts.py --ratings data\artifacts\<task>\ratings-cleaned.dat

只做统计，不写任何文件，不修改输入。
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MovieLens 图谱构建前的数据事实统计")
    parser.add_argument("--ratings", default=None, help="评分文件；默认取最新成功的清洗产物")
    parser.add_argument("--movies", default=str(ROOT / "data" / "ml-1m" / "movies.dat"))
    parser.add_argument("--users", default=str(ROOT / "data" / "ml-1m" / "users.dat"))
    return parser.parse_args()


def latest_clean_ratings() -> Path:
    candidates = sorted(
        (ROOT / "data" / "artifacts").glob("*/ratings-cleaned.dat"),
        key=lambda path: path.stat().st_size,
        reverse=True,
    )
    if not candidates:
        raise SystemExit("找不到 ratings-cleaned.dat，请用 --ratings 指定")
    return candidates[0]


def load_ratings(path: Path) -> np.ndarray:
    rows, bad = [], 0
    with path.open(encoding="iso-8859-1") as stream:
        for line in stream:
            parts = line.rstrip("\n").split("::")
            if len(parts) != 4:
                bad += 1
                continue
            try:
                rows.append((int(parts[0]), int(parts[1]), float(parts[2]), int(parts[3])))
            except ValueError:
                bad += 1
    data = np.asarray(rows, dtype=np.int64)
    data = data[(data[:, 0] > 0) & (data[:, 1] > 0) & (data[:, 2] >= 1) & (data[:, 2] <= 5) & (data[:, 3] > 0)]
    print(f"评分文件 {path}")
    print(f"  无法解析行 {bad}；有效评分 {len(data)}；用户 {len(np.unique(data[:, 0]))}；电影 {len(np.unique(data[:, 1]))}")
    return data


def split_facts(data: np.ndarray) -> None:
    stamps = data[:, 3]
    t1, t2 = int(np.quantile(stamps, .6)), int(np.quantile(stamps, .8))
    train = data[stamps < t1]
    validation = data[(stamps >= t1) & (stamps < t2)]
    test = data[stamps >= t2]
    high = train[train[:, 2] >= 4]
    _, per_user = np.unique(high[:, 0], return_counts=True)
    pairs = int((per_user * (per_user - 1) // 2).sum())
    ordered = np.sort(per_user)[::-1]
    top_share = (ordered[: max(1, len(ordered) // 100)] * (ordered[: max(1, len(ordered) // 100)] - 1) // 2).sum() / max(1, pairs)
    _, per_movie = np.unique(high[:, 1], return_counts=True)
    print(f"  T1={t1} T2={t2}（60/80 分位点）")
    print(f"  训练 {len(train)}；验证 {len(validation)}；测试 {len(test)}")
    print(f"  训练期用户 {len(np.unique(train[:, 0]))}；训练期电影 {len(np.unique(train[:, 1]))}")
    print(f"  训练期高分(>=4) {len(high)}；高分用户 {len(per_user)}；高分电影 {len(per_movie)}")
    print(f"  共同高分候选对 ΣC(h_u,2) = {pairs}；最活跃 1% 用户占比 {top_share:.3f}")
    print(f"  H>=5 电影 {int((per_movie >= 5).sum())}；H>=10 电影 {int((per_movie >= 10).sum())}")


def catalog_facts(movies: Path, users: Path, data: np.ndarray) -> None:
    lines = movies.read_text(encoding="iso-8859-1").splitlines()
    columns = Counter(len(line.split("::")) for line in lines)
    ids = [line.split("::")[0] for line in lines if len(line.split("::")) >= 3]
    duplicated = {key: value for key, value in Counter(ids).items() if value > 1}
    genre_tokens = Counter()
    for line in lines:
        parts = line.split("::")
        if len(parts) >= 3:
            genre_tokens.update(parts[-1].split("|"))
    print(f"电影目录 {movies}")
    print(f"  行数 {len(lines)}；列数分布 {dict(columns)}")
    print(f"  唯一 MovieID {len(set(ids))}；重复 ID {len(duplicated)}（多出 {sum(duplicated.values()) - len(duplicated)} 行）")
    print(f"  标题含 Conflicting title {sum(1 for line in lines if 'Conflicting title for' in line)} 行")
    print(f"  类型词 {len(genre_tokens)} 种；UnknownGenre {genre_tokens.get('UnknownGenre', 0)}；EXTRA_FIELD {genre_tokens.get('EXTRA_FIELD', 0)}")

    user_lines = users.read_text(encoding="iso-8859-1").splitlines()
    user_columns = Counter(len(line.split("::")) for line in user_lines)
    user_ids = [line.split("::")[0] for line in user_lines if len(line.split("::")) == 5]
    user_dup = {key: value for key, value in Counter(user_ids).items() if value > 1}
    print(f"用户目录 {users}")
    print(f"  行数 {len(user_lines)}；列数分布 {dict(user_columns)}")
    print(f"  唯一 UserID {len(set(user_ids))}；重复 ID {len(user_dup)}")

    known_movies = {int(key) for key in ids}
    known_users = {int(key) for key in user_ids}
    rated_movies = set(np.unique(data[:, 1]).tolist())
    rated_users = set(np.unique(data[:, 0]).tolist())
    missing_movies = rated_movies - known_movies
    missing_users = rated_users - known_users
    print(f"  评分侧目录外电影 {len(missing_movies)}；目录外用户 {len(missing_users)}")
    covered = np.isin(data[:, 1], list(known_movies)).mean()
    print(f"  有完整电影元数据的评分占比 {covered:.4f}")


def main() -> None:
    args = parse_args()
    ratings = Path(args.ratings) if args.ratings else latest_clean_ratings()
    data = load_ratings(ratings)
    split_facts(data)
    catalog_facts(Path(args.movies), Path(args.users), data)


if __name__ == "__main__":
    main()
