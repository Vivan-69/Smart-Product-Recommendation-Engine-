# AI Product Intelligence

An end-to-end multimodal product intelligence pipeline for fashion catalogs. It generates complementary product recommendations, clusters near-duplicate products into a unique catalog, and retrieves products from natural-language queries using OpenAI CLIP (`ViT-B/32`).

## Core Modules & Results

1. **Complementary product recommendations**
   - Generates cross-category outfit and accessory pairings ranked by image similarity.
2. **Catalog deduplication and clustering**
   - Uses cosine similarity with a `0.85` similarity threshold to group near-duplicate products.
   - The original experiment reduced 999 catalog items to 164 canonical products (an 83.6% reduction).
3. **Multimodal text-to-product search**
   - Embeds natural-language queries and product images in CLIP's shared embedding space.

The Python pipeline also saves recommendation, clustering, search, and cross-modal alignment plots.

## Requirements

- Python 3.10–3.12
- Kaggle account and API token to download the dataset
- Internet access on first run to download CLIP weights
- Optional CUDA-compatible GPU for faster embedding generation (CPU is supported)

## Installation

1. Clone the repository and enter its directory:

   ```bash
   git clone https://github.com/Vivan-69/Smart-Product-Recommendation-Engine-.git
   cd Smart-Product-Recommendation-Engine-
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

   On Windows PowerShell, activate it with:

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

3. Install the Python dependencies:

   ```bash
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

   PyTorch's default pip package supports CPU execution. For CUDA, install the PyTorch build that matches your system from the [official PyTorch selector](https://pytorch.org/get-started/locally/) before installing the remaining requirements.

4. Configure Kaggle access:

   - In Kaggle, open **Settings → API → Create New Token** to download `kaggle.json`.
   - Place the file at `~/.kaggle/kaggle.json` (or `%USERPROFILE%\.kaggle\kaggle.json` on Windows).
   - On macOS/Linux, restrict access to the token:

     ```bash
     chmod 600 ~/.kaggle/kaggle.json
     ```

   Do not commit this API token to the repository.

5. Download and extract the Fashion Product Images Small dataset:

   ```bash
   mkdir -p fashion_data
   kaggle datasets download -d paramaggarwal/fashion-product-images-small --path fashion_data --unzip
   ```

   The data directory should contain `styles.csv` and an `images/` directory.

## Run

Run all three tasks on a reproducible 1,000-product sample:

```bash
python smart_product_recommendation.py --data-dir fashion_data --output-dir outputs
```

Use a different sample size or add a custom text query:

```bash
python smart_product_recommendation.py \
  --data-dir fashion_data \
  --output-dir outputs \
  --samples 1500 \
  --query "red floral dress" \
  --top-k 5
```

The first run downloads the CLIP `ViT-B/32` weights. The script chooses CUDA when available and otherwise runs on CPU. Increase `--samples` to process more products; pairwise catalog clustering uses quadratic memory and compute, so large samples require substantially more resources.

Generated plots, `unique_catalog.csv`, and `all_outputs.zip` are saved in the selected output directory. The CSV contains each representative product, its cluster ID, and the number of products in that cluster.

## Source notebook

The original experiment is available in [Google Colab](https://colab.research.google.com/drive/1saGqpqacGpEr-RmbGM0nF9zpnGuhV9nM?usp=sharing). Its workflow has been adapted into a regular Python command-line script; Colab upload widgets and notebook-only output handling are not required.
