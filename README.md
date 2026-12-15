# AI Product Intelligence

An end-to-end multimodal product intelligence pipeline built in Python for e-commerce catalog management, discovery, and recommendation.

## Core Modules & Results

1. **Task 1 — Complementary Product Recommendations**
   - Generates cross-category outfit and accessory pairings (e.g., matching handbags with footwear) ranked by similarity score.

2. **Task 2 — Catalog Deduplication & Clustering**
   - Uses pairwise cosine similarity (threshold `0.85`) to identify and group near-duplicate SKUs into canonical product clusters across Apparel, Footwear, Accessories, and Personal Care.
   - Reduced a raw catalog of **999 items down to 164 unique canonical products** (an **83.6% reduction**) and exported the deduplicated catalog (`unique_catalog.csv`).

3. **Task 3 — Multimodal Text-to-Product Search (CLIP)**
   - Aligns natural-language queries (e.g., *"white sports socks"*, *"red floral dress"*, *"leather watch men"*) with product catalog items using CLIP embeddings, evaluated        with cross-category similarity heatmaps and top-5 retrieval rankings.
