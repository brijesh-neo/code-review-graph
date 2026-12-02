# Prebuilt crg_fast wheels

`crg_fast-0.1.0-cp310-abi3-macosx_10_12_universal2.whl`: macOS universal2 (Apple Silicon and Intel), Python 3.10+,
built locally from staging 3a6d57f.

Install it into the same environment as code-review-graph, then set `CRG_FAST_ENGINE=1`:

    pip install fast_engine/wheels/crg_fast-0.1.0-cp310-abi3-macosx_10_12_universal2.whl

For a uv tool install:

    uv tool install --force "git+https://github.com/brijesh-neo/code-review-graph@staging" \
      --with "https://github.com/brijesh-neo/code-review-graph/raw/staging/fast_engine/wheels/crg_fast-0.1.0-cp310-abi3-macosx_10_12_universal2.whl"
