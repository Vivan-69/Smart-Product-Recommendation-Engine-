"""Multimodal fashion product recommendations, deduplication, and text search."""

from __future__ import annotations

import argparse
import logging
import zipfile
from collections.abc import Callable
from pathlib import Path

import clip
import matplotlib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.cluster import AgglomerativeClustering
from tqdm import tqdm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOGGER = logging.getLogger("smart_product_recommendation")

COMPLEMENTARY_MAP = {
    "Apparel": ["Footwear", "Accessories"],
    "Footwear": ["Apparel", "Accessories"],
    "Accessories": ["Apparel", "Footwear"],
    "Personal Care": ["Apparel", "Accessories"],
    "Free Items": ["Apparel", "Accessories"],
    "Sporting Goods": ["Footwear", "Accessories"],
    "Home": ["Personal Care"],
}

ARTICLE_COMPLEMENT_MAP = {
    "Tshirts": ["Jeans", "Casual Shoes", "Watches", "Sunglasses"],
    "Shirts": ["Trousers", "Formal Shoes", "Belts", "Watches"],
    "Jeans": ["Tshirts", "Casual Shoes", "Belts"],
    "Casual Shoes": ["Jeans", "Tshirts", "Socks"],
    "Formal Shoes": ["Shirts", "Trousers", "Belts"],
    "Sports Shoes": ["Track Pants", "Socks", "Sports Accessories"],
    "Watches": ["Shirts", "Tshirts", "Formal Shoes"],
    "Sunglasses": ["Tshirts", "Casual Shoes"],
    "Kurtas": ["Churidar", "Flats", "Dupatta"],
    "Sarees": ["Heels", "Clutches", "Earrings"],
    "Dresses": ["Heels", "Sandals", "Clutches", "Earrings"],
    "Tops": ["Jeans", "Skirts", "Flats", "Sandals"],
    "Heels": ["Dresses", "Tops", "Skirts"],
    "Flats": ["Kurtas", "Tops", "Jeans"],
    "Bags": ["Tops", "Dresses", "Casual Shoes"],
    "Backpacks": ["Tshirts", "Casual Shoes", "Jeans"],
    "Belts": ["Jeans", "Trousers", "Shirts"],
    "Socks": ["Sports Shoes", "Casual Shoes"],
    "Track Pants": ["Sports Shoes", "Socks"],
    "Jackets": ["Tshirts", "Jeans", "Casual Shoes"],
    "Sweatshirts": ["Track Pants", "Sports Shoes"],
}

DEMO_QUERIES = [
    "blue casual shirt",
    "black running shoes",
    "red floral dress",
    "leather watch men",
    "white sports socks",
]


def load_catalog(data_dir: Path) -> pd.DataFrame:
    """Load product metadata and keep only products with an image on disk."""
    images_dir = data_dir / "images"
    styles_path = data_dir / "styles.csv"
    if not styles_path.is_file() or not images_dir.is_dir():
        raise FileNotFoundError(
            f"Expected styles.csv and images/ in {data_dir}. "
            "Download and extract the Kaggle dataset as described in README.md."
        )

    styles = pd.read_csv(styles_path, on_bad_lines="skip")
    required = {"id", "masterCategory", "articleType", "productDisplayName"}
    missing = required.difference(styles.columns)
    if missing:
        raise ValueError(f"{styles_path} is missing required columns: {sorted(missing)}")

    def image_path(product_id: object) -> Path:
        filename = str(product_id)
        if filename.endswith(".0"):
            filename = filename[:-2]
        return images_dir / f"{filename}.jpg"

    styles["img_path"] = styles["id"].map(image_path)
    styles = styles[styles["img_path"].map(Path.is_file)].reset_index(drop=True)
    if styles.empty:
        raise ValueError(f"No product images found under {images_dir}")
    return styles


def select_sample(styles: pd.DataFrame, sample_size: int, seed: int) -> pd.DataFrame:
    """Select a reproducible, approximately category-stratified product sample."""
    if sample_size < 2:
        raise ValueError("--samples must be at least 2 for clustering")
    if sample_size >= len(styles):
        return styles.reset_index(drop=True)

    portions = []
    for _, group in styles.groupby("masterCategory"):
        count = min(
            len(group),
            max(1, int(sample_size * len(group) / len(styles))),
        )
        portions.append(group.sample(n=count, random_state=seed))
    stratified = pd.concat(portions)
    return stratified.sample(
        n=min(sample_size, len(stratified)), random_state=seed
    ).reset_index(drop=True)


def get_image_embeddings(
    products: pd.DataFrame,
    model: torch.nn.Module,
    preprocess: Callable[[Image.Image], torch.Tensor],
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    """Encode product images as normalized CLIP image embeddings."""
    all_embeddings = []
    for start in tqdm(range(0, len(products), batch_size), desc="Embedding images"):
        rows = products.iloc[start : start + batch_size]
        images = []
        for path in rows["img_path"]:
            try:
                with Image.open(path) as image:
                    images.append(preprocess(image.convert("RGB")))
            except (OSError, ValueError) as exc:
                LOGGER.warning("Could not read image %s (%s); using a placeholder.", path, exc)
                images.append(preprocess(Image.new("RGB", (224, 224), color=(200, 200, 200))))

        batch = torch.stack(images).to(device)
        with torch.no_grad():
            features = model.encode_image(batch).float()
        features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        all_embeddings.append(features.cpu().numpy())

    if not all_embeddings:
        raise ValueError("Cannot create embeddings for an empty product catalog")
    return np.vstack(all_embeddings)


def show_product_image(axis: plt.Axes, path: Path) -> None:
    try:
        with Image.open(path) as image:
            axis.imshow(image.convert("RGB"))
    except (OSError, ValueError) as exc:
        LOGGER.warning("Could not display image %s (%s)", path, exc)
        axis.imshow(Image.new("RGB", (224, 224), color=(200, 200, 200)))


def get_complementary_recommendations(
    query_idx: int,
    products: pd.DataFrame,
    embeddings: np.ndarray,
    top_k: int = 3,
) -> tuple[pd.Series, list[dict]]:
    """Find the most visually similar products from compatible categories."""
    if not 0 <= query_idx < len(products):
        raise IndexError(f"Product index {query_idx} is outside the catalog")
    if top_k < 1:
        raise ValueError("top_k must be a positive integer")

    query = products.iloc[query_idx]
    article_type = query.get("articleType", "")
    target_articles = ARTICLE_COMPLEMENT_MAP.get(article_type)
    if target_articles:
        candidate_mask = products["articleType"].isin(target_articles)
    else:
        target_categories = COMPLEMENTARY_MAP.get(query.get("masterCategory", ""), [])
        candidate_mask = products["masterCategory"].isin(target_categories)
    candidate_mask = candidate_mask.copy()
    candidate_mask.iloc[query_idx] = False
    candidate_indices = np.flatnonzero(candidate_mask.to_numpy())

    if not len(candidate_indices):
        candidate_indices = np.array(
            [
                idx
                for idx in range(len(products))
                if idx != query_idx and products.iloc[idx]["articleType"] != article_type
            ]
        )
    if not len(candidate_indices):
        return query, []

    scores = embeddings[candidate_indices] @ embeddings[query_idx]
    best = np.argsort(scores)[-top_k:][::-1]
    results = []
    for local_idx in best:
        product_idx = int(candidate_indices[local_idx])
        result = products.iloc[product_idx].to_dict()
        result.update(score=float(scores[local_idx]), idx=product_idx)
        results.append(result)
    return query, results


def save_recommendation_plot(
    query_idx: int,
    products: pd.DataFrame,
    embeddings: np.ndarray,
    output_dir: Path,
    top_k: int = 4,
) -> None:
    query, recommendations = get_complementary_recommendations(
        query_idx, products, embeddings, top_k
    )
    if not recommendations:
        LOGGER.info("No complementary products found for %s", query.get("productDisplayName"))
        return

    fig, axes = plt.subplots(1, len(recommendations) + 1, figsize=(4 * (len(recommendations) + 1), 5))
    axes = np.atleast_1d(axes)
    show_product_image(axes[0], query["img_path"])
    axes[0].set_title(f"Query\n{query.get('productDisplayName', '')[:28]}")
    axes[0].axis("off")
    for axis, product in zip(axes[1:], recommendations):
        show_product_image(axis, product["img_path"])
        axis.set_title(
            f"{product.get('productDisplayName', '')[:25]}\n"
            f"{product.get('articleType', '')} | score {product['score']:.3f}"
        )
        axis.axis("off")
    fig.tight_layout()
    category = str(query.get("masterCategory", "product")).lower().replace(" ", "_")
    fig.savefig(output_dir / f"task1_recommendations_{category}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def cluster_catalog(
    products: pd.DataFrame, embeddings: np.ndarray
) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    """Cluster products by cosine distance and return canonical representatives."""
    similarities = np.clip(embeddings @ embeddings.T, -1.0, 1.0)
    distances = 1.0 - similarities
    model = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=0.15,
        metric="precomputed",
        linkage="average",
    )
    labels = model.fit_predict(distances)
    cluster_sizes = pd.Series(labels).value_counts()
    representatives = []
    for cluster_id in range(len(cluster_sizes)):
        member_indices = np.flatnonzero(labels == cluster_id)
        centroid = embeddings[member_indices].mean(axis=0)
        centroid /= max(np.linalg.norm(centroid), 1e-12)
        representative = member_indices[
            np.linalg.norm(embeddings[member_indices] - centroid, axis=1).argmin()
        ]
        representatives.append(representative)

    unique_catalog = products.iloc[representatives].copy().reset_index(drop=True)
    unique_catalog["cluster_id"] = range(len(representatives))
    unique_catalog["cluster_size"] = [
        int(np.count_nonzero(labels == cluster_id)) for cluster_id in range(len(representatives))
    ]
    return labels, unique_catalog, similarities


def save_clustering_reports(
    products: pd.DataFrame,
    labels: np.ndarray,
    unique_catalog: pd.DataFrame,
    similarities: np.ndarray,
    output_dir: Path,
) -> None:
    upper = similarities[np.triu_indices_from(similarities, k=1)]
    fig, axis = plt.subplots(figsize=(9, 4))
    axis.hist(upper, bins=80, color="#7B1FA2", alpha=0.75, edgecolor="white")
    axis.axvline(0.85, color="#E53935", linestyle="--", linewidth=2, label="Threshold (0.85)")
    axis.set(xlabel="Cosine similarity", ylabel="Pair count", title="Pairwise cosine similarity")
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "task2_similarity_dist.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    cluster_sizes = pd.Series(labels).value_counts()
    size_counts = cluster_sizes.value_counts().sort_index()
    before = products["masterCategory"].value_counts()
    after = unique_catalog["masterCategory"].value_counts()
    categories = before.index
    x = np.arange(len(categories))
    width = 0.35
    fig, (axis1, axis2) = plt.subplots(1, 2, figsize=(12, 4))
    axis1.bar(size_counts.index.astype(str), size_counts.values, color="#7B1FA2")
    axis1.set(xlabel="Cluster size", ylabel="Number of clusters", title="Cluster size distribution")
    axis2.bar(x - width / 2, before[categories].values, width, label="Before")
    axis2.bar(
        x + width / 2,
        after.reindex(categories, fill_value=0).values,
        width,
        label="After deduplication",
    )
    axis2.set_xticks(x, categories, rotation=30, ha="right")
    axis2.set_ylabel("Product count")
    axis2.set_title("Catalog by category")
    axis2.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "task2_dedup_stats.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    export_columns = [
        column
        for column in (
            "id",
            "productDisplayName",
            "masterCategory",
            "subCategory",
            "articleType",
            "cluster_id",
            "cluster_size",
        )
        if column in unique_catalog.columns
    ]
    unique_catalog[export_columns].to_csv(output_dir / "unique_catalog.csv", index=False)
    LOGGER.info(
        "Deduplicated %d products into %d clusters (%.1f%% reduction)",
        len(products),
        len(unique_catalog),
        (1 - len(unique_catalog) / len(products)) * 100,
    )


def encode_text_query(
    text: str, model: torch.nn.Module, device: torch.device
) -> np.ndarray:
    """Encode a natural-language query as a normalized CLIP embedding."""
    tokens = clip.tokenize([text]).to(device)
    with torch.no_grad():
        text_embedding = model.encode_text(tokens).float()
    text_embedding /= text_embedding.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return text_embedding.cpu().numpy().squeeze()


def text_search(
    query: str,
    products: pd.DataFrame,
    embeddings: np.ndarray,
    model: torch.nn.Module,
    device: torch.device,
    top_k: int = 5,
) -> list[dict]:
    """Rank products by CLIP text-to-image cosine similarity."""
    if not query.strip():
        raise ValueError("Search query cannot be empty")
    if top_k < 1:
        raise ValueError("top_k must be a positive integer")
    query_embedding = encode_text_query(query, model, device)
    scores = embeddings @ query_embedding
    indices = np.argsort(scores)[-min(top_k, len(scores)) :][::-1]
    results = []
    for rank, idx in enumerate(indices, start=1):
        result = products.iloc[idx].to_dict()
        result.update(score=float(scores[idx]), rank=rank, idx=int(idx))
        results.append(result)
    return results


def save_search_plot(
    query: str,
    products: pd.DataFrame,
    embeddings: np.ndarray,
    model: torch.nn.Module,
    device: torch.device,
    output_dir: Path,
    top_k: int,
) -> None:
    results = text_search(query, products, embeddings, model, device, top_k)
    if not results:
        return
    fig, axes = plt.subplots(1, len(results), figsize=(3.5 * len(results), 5.5))
    axes = np.atleast_1d(axes)
    for axis, result in zip(axes, results):
        show_product_image(axis, result["img_path"])
        axis.set_title(
            f"#{result['rank']} {result.get('productDisplayName', '')[:24]}\n"
            f"{result.get('articleType', '')}\nscore {result['score']:.4f}",
            fontsize=8,
        )
        axis.axis("off")
    fig.suptitle(f'"{query}" — top {len(results)} matches')
    fig.tight_layout()
    safe_name = "".join(char if char.isalnum() or char in "-_" else "_" for char in query)[:30]
    fig.savefig(output_dir / f"task3_search_{safe_name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info('Top results for "%s":', query)
    for result in results:
        LOGGER.info(
            "  %d. %s | %s | score=%.4f",
            result["rank"],
            result.get("productDisplayName", ""),
            result.get("articleType", ""),
            result["score"],
        )


def save_alignment_plot(
    products: pd.DataFrame,
    embeddings: np.ndarray,
    model: torch.nn.Module,
    device: torch.device,
    output_dir: Path,
) -> None:
    queries = ["shirt", "shoes", "watch", "bag", "dress", "jacket"]
    categories = products["masterCategory"].dropna().unique()[:6]
    category_embeddings = []
    category_names = []
    for category in categories:
        mask = products["masterCategory"].eq(category).to_numpy()
        if mask.any():
            average = embeddings[mask].mean(axis=0)
            category_embeddings.append(average / max(np.linalg.norm(average), 1e-12))
            category_names.append(category)
    if not category_embeddings:
        return

    query_embeddings = np.array([encode_text_query(query, model, device) for query in queries])
    similarities = query_embeddings @ np.array(category_embeddings).T
    fig, axis = plt.subplots(figsize=(10, 5))
    image = axis.imshow(similarities, cmap="Purples", aspect="auto", vmin=0)
    axis.set_xticks(range(len(category_names)), category_names, rotation=30, ha="right")
    axis.set_yticks(range(len(queries)), queries)
    for row in range(len(queries)):
        for column in range(len(category_names)):
            value = similarities[row, column]
            axis.text(
                column,
                row,
                f"{value:.3f}",
                ha="center",
                va="center",
                color="white" if value > 0.25 else "black",
                fontsize=8,
            )
    fig.colorbar(image, ax=axis, label="Cosine similarity")
    axis.set_title("Text query ↔ product category alignment (CLIP)")
    fig.tight_layout()
    fig.savefig(output_dir / "task3_alignment_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("fashion_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--samples", type=int, default=1000, help="Products to process")
    parser.add_argument("--seed", type=int, default=42, help="Sampling random seed")
    parser.add_argument("--query", help="Run one custom text-to-product search query")
    parser.add_argument("--top-k", type=int, default=5, help="Results per recommendation/search")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    if args.top_k < 1:
        raise ValueError("--top-k must be a positive integer")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOGGER.info("Using device: %s", device)
    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()

    styles = load_catalog(args.data_dir)
    products = select_sample(styles, args.samples, args.seed)
    LOGGER.info("Computing embeddings for %d products", len(products))
    embeddings = get_image_embeddings(products, model, preprocess, device)

    for category in ("Footwear", "Apparel", "Accessories"):
        indices = np.flatnonzero(products["masterCategory"].eq(category).to_numpy())
        if len(indices):
            save_recommendation_plot(
                int(indices[0]), products, embeddings, args.output_dir, args.top_k
            )

    labels, unique_catalog, similarities = cluster_catalog(products, embeddings)
    save_clustering_reports(
        products, labels, unique_catalog, similarities, args.output_dir
    )

    queries = [args.query] if args.query else DEMO_QUERIES
    for query in queries:
        save_search_plot(
            query, products, embeddings, model, device, args.output_dir, args.top_k
        )
    save_alignment_plot(products, embeddings, model, device, args.output_dir)

    output_files = sorted(
        path
        for path in args.output_dir.iterdir()
        if path.suffix.lower() in {".png", ".csv"}
    )
    archive_path = args.output_dir / "all_outputs.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in output_files:
            archive.write(path, arcname=path.name)
    LOGGER.info("Saved %d report files and %s", len(output_files), archive_path)


if __name__ == "__main__":
    main()
